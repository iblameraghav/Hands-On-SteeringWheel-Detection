"""
safety_monitor.py - "Decisions over time" safety state machine.

Takes the per-frame detections from the camera and turns them into a stable
GREEN / AMBER / RED driver state:

    GREEN  hands on the wheel (or off for less than AMBER_AFTER seconds)
    AMBER  hands off the wheel for AMBER_AFTER .. RED_AFTER seconds (warning)
    RED    hands off the wheel for more than RED_AFTER seconds (takeover alert)

A 15-frame rolling window smooths out single-frame flicker from the detector:
the hands count as "on" when at least ON_RATIO of the last 15 frames had a
hand_on_wheel detection. The hands-off timer starts at the first frame of the
run of "off" frames that flipped the window, so the smoothing lag is not
subtracted from the measured time.

Hands on / off from two classes
-------------------------------
The detector only needs two classes, "hand" and "steering wheel" (any spelling;
names are matched loosely). Each hand box is called ON the wheel when at least
MIN_OVERLAP of its area lies inside the (slightly padded) wheel box, otherwise
OFF. A frame counts as hands-on when at least MIN_HANDS_ON hands are ON
(1 by default, 2 with --require-both). If the wheel is missed for a frame, the
last wheel box is reused for WHEEL_MEMORY seconds (the camera is fixed).
Models trained with explicit hand_on_wheel / hand_off_wheel classes still work:
those labels are taken as they are.

Classification models (one label per image, e.g. hands_on / hands_off /
mixed_bg) use update_classification() instead: the frame is hands-on when the
top label is "hands_on" with enough confidence. The timing rules are the same.

Every state change is written to driver_safety_events.csv, and entering RED
also writes a TAKEOVER_ALERT row and calls the optional on_alert callback.
"""

# =============================================================================
# THE BIG IDEA (how to explain this file)
# -----------------------------------------------------------------------------
# The AI model only answers "what is in THIS one frame?". It sometimes makes
# mistakes for a single frame (a hand blurred by motion, the wheel missed).
# If we alerted on every single frame the screen would flicker between states.
#
# So this file makes decisions OVER TIME, in three layers:
#   1. Per frame:  is at least one hand box overlapping the wheel box by >= 30%?
#                  -> frame is "on" (True) or "off" (False)
#   2. Smoothing:  look at the last 15 frames. If >= 50% of them were "on",
#                  the driver counts as hands ON. This hides one-off glitches.
#   3. Timing:     once hands are OFF, measure for how many seconds:
#                    < 1.0 s   -> GREEN  (brief, e.g. changing gear)
#                    1.0-2.5 s -> AMBER  (warning)
#                    > 2.5 s   -> RED    (takeover alert + logged + buzzer)
# =============================================================================

from __future__ import annotations

import csv
import os
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Deque, List, Optional, Sequence, Tuple

# the three driver states, stored as plain strings so they read well in the CSV log
GREEN, AMBER, RED = "GREEN", "AMBER", "RED"

# canonical labels used inside the runtime
HAND_OFF, HAND_ON, WHEEL, HAND = "hand_off_wheel", "hand_on_wheel", "steering_wheel", "hand"
CLASS_NAMES = ["hand", "steering_wheel"]  # fallback when no labels.txt is found


# Dataset class names can be spelled many ways ("Steering Wheel", "steering-wheel",
# "Hands"...). We squash each name to lowercase letters/digits only and look it
# up here, so every spelling maps onto one of the four internal labels above.
_ALIASES = {
    "hand": HAND, "hands": HAND,
    "steeringwheel": WHEEL, "wheel": WHEEL, "steering": WHEEL,
    "handonwheel": HAND_ON, "handsonwheel": HAND_ON, "handon": HAND_ON, "handson": HAND_ON,
    "handoffwheel": HAND_OFF, "handsoffwheel": HAND_OFF, "handoff": HAND_OFF, "handsoff": HAND_OFF,
}


def canonical_label(name: str) -> Optional[str]:
    """Map a dataset class name onto the runtime labels, ignoring case, spaces,
    '-' and '_' ("Hand", "Steering Wheel", "steering_wheel" ...).

    Any other class returns None and is ignored - e.g. the placeholder class
    Roboflow creates from the project name ("Hands-On-Wheel-Detection").
    """
    # "Steering Wheel" -> "steeringwheel"
    key = "".join(ch for ch in str(name).lower() if ch.isalnum())
    return _ALIASES.get(key)   # None if the name is not one we know


def overlap_fraction(hand_box, wheel_box, pad: float = 0.05) -> float:
    """Fraction of the hand box area that lies inside the padded wheel box (x, y, w, h).

    THIS IS THE 30% OVERLAP RULE. Example: if 40% of the hand box is inside
    the wheel box, this returns 0.40, which is >= 0.30, so the hand is ON.

    Note it is "share of the HAND that is inside the wheel", not the usual IoU
    (intersection over union). The wheel box is much bigger than a hand, so IoU
    would always be tiny even when the hand is clearly gripping the wheel.
    """
    hx, hy, hw, hh = hand_box     # x, y = top-left corner; w, h = width, height
    wx, wy, ww, wh = wheel_box
    # grow the wheel box by 5% on every side: a hand gripping the rim often
    # sticks slightly outside the detected wheel box, and should still count
    wx, wy, ww, wh = wx - ww * pad, wy - wh * pad, ww * (1 + 2 * pad), wh * (1 + 2 * pad)
    # width and height of the rectangle where the two boxes overlap
    # (0 if they do not overlap at all in that direction)
    ix = max(0.0, min(hx + hw, wx + ww) - max(hx, wx))
    iy = max(0.0, min(hy + hh, wy + wh) - max(hy, wy))
    area = hw * hh                # area of the hand box
    return (ix * iy) / area if area > 0 else 0.0   # overlap area / hand area


@dataclass
class Detection:
    """One detection in frame pixel coordinates."""
    cls_id: int                     # class number from the model
    label: str                      # class name (later replaced by hand_on_wheel / hand_off_wheel)
    score: float                    # model confidence 0..1
    box: Tuple[int, int, int, int]  # x, y, w, h in pixels of the displayed frame
    overlap: Optional[float] = None  # hand only: fraction of the box inside the wheel box


@dataclass
class SafetyStatus:
    """Everything the HUD needs to know about the current frame's decision."""
    state: str
    hands_on: bool              # smoothed (window) decision
    frame_hands_on: bool        # raw decision for this frame
    off_seconds: float          # how long the hands have been off (0 when on)
    on_ratio: float             # fraction of the window with hands on
    window: List[bool] = field(default_factory=list)   # the last 15 on/off results (HUD squares)
    wheel_visible: bool = True
    n_hands: int = 0
    changed: bool = False       # state changed on this update
    alert_started: bool = False  # entered RED on this update
    detections: List[Detection] = field(default_factory=list)  # hands tagged ON/OFF + wheel
    wheel_from_memory: bool = False   # True when the wheel box is the remembered one
    # classification mode only
    top_label: Optional[str] = None
    top_score: float = 0.0
    probs: dict = field(default_factory=dict)


class SafetyMonitor:
    """The state machine. Call update() (or update_classification()) once per
    frame; it returns a SafetyStatus with the GREEN / AMBER / RED state."""

    def __init__(
        self,
        window: int = 15,              # rolling window length in frames
        on_ratio: float = 0.5,         # share of the window that must be "on"
        amber_after: float = 1.0,      # seconds hands-off before AMBER
        red_after: float = 2.5,        # seconds hands-off before RED
        log_path: Optional[str] = "driver_safety_events.csv",
        on_alert: Optional[Callable[[SafetyStatus], None]] = None,   # optional function called on RED
        on_ratio_hysteresis: float = 0.0,   # extra margin to stop flip-flopping (0 = off)
        min_overlap: float = 0.3,      # the 30% overlap rule
        min_hands_on: int = 1,         # 1 hand is enough, 2 with --require-both
        wheel_memory: float = 2.0,     # seconds to remember the last wheel box
        wheel_pad: float = 0.05,       # grow wheel box 5% each side
    ) -> None:
        # sanity-check the settings so a typo cannot create a broken monitor
        if not 0 < on_ratio <= 1:
            raise ValueError("on_ratio must be in (0, 1]")
        if amber_after >= red_after:
            raise ValueError("amber_after must be smaller than red_after")
        self.window_size = window
        self.on_ratio = on_ratio
        self.hyst = on_ratio_hysteresis
        self.amber_after = amber_after
        self.red_after = red_after
        self.on_alert = on_alert
        self.log_path = log_path
        self.min_overlap = min_overlap
        self.min_hands_on = min_hands_on
        self.wheel_memory = wheel_memory
        self.wheel_pad = wheel_pad
        self._last_wheel: Optional[Detection] = None   # last wheel box we saw
        self._last_wheel_t = -1e9                      # when we saw it (far past = never)

        # the 15-frame window: a deque with maxlen drops the oldest entry
        # automatically when a new one is added. Each entry = (time, on?).
        self._frames: Deque[Tuple[float, bool]] = deque(maxlen=window)
        self._smoothed_on: Optional[bool] = None   # current smoothed decision (None = no frames yet)
        self._off_start: Optional[float] = None    # time the hands went off (None = hands on)
        self._state = GREEN
        self._red_start: Optional[float] = None    # time RED began (to log how long it lasted)
        self.alert_count = 0

        # open the CSV event log in append mode so earlier sessions are kept
        if log_path:
            new_file = not os.path.exists(log_path) or os.path.getsize(log_path) == 0
            self._log_f = open(log_path, "a", newline="")
            self._log = csv.writer(self._log_f)
            if new_file:
                # write the column headers only once, for a brand-new file
                self._log.writerow(
                    ["timestamp", "event", "from_state", "to_state", "hands_off_seconds", "note"]
                )
            self._write("SESSION_START", "", GREEN, 0.0, "monitor started")
        else:
            self._log_f = None
            self._log = None

    # ------------------------------------------------------------------ API
    @property
    def state(self) -> str:
        return self._state

    def update(self, detections: Sequence[Detection], now: Optional[float] = None) -> SafetyStatus:
        """Feed one frame of detections. `now` is a monotonic time in seconds."""
        # monotonic clock = never jumps backwards (unlike wall-clock time)
        now = time.monotonic() if now is None else now

        # LAYER 1 (per frame): tag each hand ON/OFF using the overlap rule
        tagged, wheel_visible, from_memory = self.tag_hands(detections, now)
        n_on = sum(d.label == HAND_ON for d in tagged)          # how many hands are ON
        frame_on = n_on >= self.min_hands_on                    # this frame's raw verdict
        n_hands = sum(d.label in (HAND_ON, HAND_OFF) for d in tagged)
        # LAYERS 2 + 3 (smoothing + timing) happen in _step
        return self._step(frame_on, now, detections=tagged, wheel_visible=wheel_visible,
                          wheel_from_memory=from_memory, n_hands=n_hands)

    def update_classification(self, label: str, score: float, probs=None,
                              on_labels=("hands_on",), min_score: float = 0.5,
                              now: Optional[float] = None) -> SafetyStatus:
        """Feed one frame from a classification model (whole image -> one label).

        The frame counts as hands-on when the top label is one of `on_labels`
        and its score is at least `min_score`; every other label (hands_off,
        mixed_bg, ...) counts as hands-off.
        """
        now = time.monotonic() if now is None else now
        norm = lambda x: "".join(ch for ch in str(x).lower() if ch.isalnum())   # loose name match
        frame_on = norm(label) in {norm(l) for l in on_labels} and score >= min_score
        return self._step(frame_on, now, top_label=label, top_score=score, probs=probs or {})

    def _step(self, frame_on: bool, now: float, **extra) -> SafetyStatus:
        """Shared core for both model types: smoothing window + timers + logging."""
        # ---- LAYER 2: 15-frame rolling window
        self._frames.append((now, frame_on))

        # fraction of the window that was "on", e.g. 9 of 15 frames -> 0.6
        ratio = sum(on for _, on in self._frames) / len(self._frames)
        prev_on = self._smoothed_on
        # Optional hysteresis: once ON, it takes a slightly LOWER ratio to stay
        # ON; once OFF, a slightly HIGHER ratio to turn ON again. It is 0 by
        # default, so all three branches reduce to "ratio >= on_ratio".
        if prev_on is None:
            smoothed_on = ratio >= self.on_ratio
        elif prev_on:
            smoothed_on = ratio >= self.on_ratio - self.hyst
        else:
            smoothed_on = ratio >= self.on_ratio + self.hyst if self.hyst else ratio >= self.on_ratio
        self._smoothed_on = smoothed_on

        # ---- LAYER 3: hands-off timer
        if smoothed_on:
            self._off_start = None      # hands on: reset the timer
        elif self._off_start is None:
            # Hands have JUST become off. The window only flipped after about
            # half of it was "off", so the hands really left several frames ago.
            # Start the timer from the first frame of that run of "off" frames,
            # not from now, so the smoothing delay is not hidden from the timer.
            self._off_start = self._start_of_trailing_off_run(now)

        off_seconds = 0.0 if self._off_start is None else max(0.0, now - self._off_start)

        # turn the hands-off time into a colour (defaults: 1.0 s and 2.5 s)
        if smoothed_on or off_seconds < self.amber_after:
            new_state = GREEN
        elif off_seconds <= self.red_after:
            new_state = AMBER
        else:
            new_state = RED

        changed = new_state != self._state
        alert_started = changed and new_state == RED      # only the FIRST frame of RED
        old_state = self._state
        self._state = new_state

        status = SafetyStatus(
            state=new_state,
            hands_on=smoothed_on,
            frame_hands_on=frame_on,
            off_seconds=off_seconds,
            on_ratio=ratio,
            window=[on for _, on in self._frames],
            changed=changed,
            alert_started=alert_started,
            **extra,
        )

        # ---- logging: one CSV row per state change, plus one per takeover alert
        if changed:
            note = ""
            if old_state == RED:
                # leaving RED: record how long the alert lasted
                note = f"red lasted {now - (self._red_start or now):.2f}s"
                self._red_start = None
            self._write("STATE_CHANGE", old_state, new_state, off_seconds, note)
        if alert_started:
            self._red_start = now
            self.alert_count += 1
            self._write("TAKEOVER_ALERT", old_state, RED, off_seconds,
                        f"hands off > {self.red_after:.1f}s (alert #{self.alert_count})")
            if self.on_alert:
                try:
                    self.on_alert(status)
                except Exception as exc:  # an alert sink must never stop the monitor
                    print(f"[safety_monitor] on_alert failed: {exc}")
        return status

    def close(self) -> None:
        """Write a SESSION_END row and close the CSV file."""
        if self._log_f:
            self._write("SESSION_END", self._state, "", 0.0, f"{self.alert_count} takeover alerts")
            self._log_f.close()
            self._log_f = None

    def tag_hands(self, detections: Sequence[Detection], now: float):
        """Label every hand ON or OFF by its overlap with the wheel box.

        Returns (detections with hands relabelled, wheel seen this frame?, wheel from memory?).
        """
        # make fresh copies with the standard label names; drop unknown classes
        dets = [Detection(d.cls_id, canonical_label(d.label), d.score, d.box) for d in detections
                if canonical_label(d.label) is not None]
        wheels = [d for d in dets if d.label == WHEEL]
        from_memory = False
        if wheels:
            # wheel found: use the most confident one and remember it
            wheel = max(wheels, key=lambda d: d.score)
            self._last_wheel, self._last_wheel_t = wheel, now
        elif self._last_wheel is not None and now - self._last_wheel_t <= self.wheel_memory:
            # wheel missed this frame (e.g. hidden by hands): the camera is fixed,
            # so the wheel has not moved; reuse the last box for up to 2 seconds
            wheel, from_memory = self._last_wheel, True
        else:
            wheel = None    # no wheel at all: every hand will count as OFF

        out: List[Detection] = []
        for d in dets:
            if d.label == HAND:
                # the 30% rule: ON if enough of the hand box is inside the wheel box
                ov = overlap_fraction(d.box, wheel.box, self.wheel_pad) if wheel else 0.0
                d.label = HAND_ON if ov >= self.min_overlap else HAND_OFF
                d.overlap = ov      # kept so the HUD can show e.g. "hand ON (45%)"
            if d.label != WHEEL:
                out.append(d)       # extra wheels are dropped; the chosen one is added below
        if wheel is not None:
            out.insert(0, wheel)    # wheel first in the list
        return out, bool(wheels), from_memory

    # ------------------------------------------------------------ internals
    def _start_of_trailing_off_run(self, now: float) -> float:
        """Timestamp of the first frame in the trailing run of 'off' frames."""
        # walk backwards from the newest frame until we hit an "on" frame;
        # the last "off" frame we passed is when the hands actually left
        start = now
        for ts, on in reversed(self._frames):
            if on:
                break
            start = ts
        return start

    def _write(self, event: str, frm: str, to: str, off_s: float, note: str) -> None:
        """Append one row to the CSV log (does nothing when logging is off)."""
        if not self._log:
            return
        self._log.writerow([datetime.now().isoformat(timespec="milliseconds"),
                            event, frm, to, f"{off_s:.2f}", note])
        self._log_f.flush()     # write to disk now, so nothing is lost if the Pi loses power

    # these two let you write `with SafetyMonitor(...) as m:` so the log is always closed
    def __enter__(self) -> "SafetyMonitor":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
