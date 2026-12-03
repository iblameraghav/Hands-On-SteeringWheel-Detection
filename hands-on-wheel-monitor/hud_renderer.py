"""
hud_renderer.py - OpenCV heads-up display for the hands-on-wheel monitor.


"""

# =============================================================================
# WHAT THIS FILE DRAWS on every frame (HUD = heads-up display):
#   * coloured boxes: wheel (blue), hand ON (green), hand OFF (red) + confidence
#   * a status banner at the top: GREEN / AMBER / RED (flashes on RED)
#   * a red border around the whole image while RED
#   * the hands-off timer with a bar that fills up towards the RED threshold
#   * the 15-frame window as a row of small green/red squares
#   * camera FPS and NPU (on-camera AI chip) FPS
# It only DRAWS; all the decisions are made in safety_monitor.py.
# =============================================================================

from __future__ import annotations

import time
from typing import Optional, Sequence

import cv2
import numpy as np

from safety_monitor import AMBER, GREEN, HAND_OFF, HAND_ON, RED, WHEEL, Detection, SafetyStatus

# BGR colours (OpenCV stores colours as Blue, Green, Red - not RGB)
C_GREEN = (60, 200, 60)
C_AMBER = (0, 170, 255)
C_RED = (40, 40, 230)
C_WHEEL = (230, 160, 40)    # blue-ish, for the steering wheel box
C_WHITE = (255, 255, 255)
C_BLACK = (0, 0, 0)
C_GREY = (90, 90, 90)

STATE_COLOUR = {GREEN: C_GREEN, AMBER: C_AMBER, RED: C_RED}
STATE_TEXT = {
    GREEN: "SAFE - HANDS ON WHEEL",
    AMBER: "WARNING - PUT HANDS ON WHEEL",
    RED: "TAKE OVER NOW!",
}
CLASS_COLOUR = {HAND_ON: C_GREEN, HAND_OFF: C_RED, WHEEL: C_WHEEL}

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text(img, txt, org, scale=0.6, colour=C_WHITE, thick=1, bg: Optional[tuple] = None):
    """Draw text at `org` (bottom-left of the text), optionally on a filled
    background box so it stays readable over any camera image."""
    (w, h), base = cv2.getTextSize(txt, FONT, scale, thick)   # size of the text in pixels
    x, y = org
    if bg is not None:
        cv2.rectangle(img, (x - 3, y - h - 4), (x + w + 3, y + base + 2), bg, -1)   # -1 = filled
    cv2.putText(img, txt, (x, y), FONT, scale, colour, thick, cv2.LINE_AA)       # LINE_AA = smooth edges
    return w, h


class HudRenderer:
    def __init__(self, amber_after: float = 1.0, red_after: float = 2.5) -> None:
        # the same AMBER / RED thresholds as SafetyMonitor, used to draw the timer bar
        self.amber_after = amber_after
        self.red_after = red_after

    def draw(
        self,
        frame: np.ndarray,
        detections: Sequence[Detection],
        status: SafetyStatus,
        fps: float = 0.0,
        infer_fps: Optional[float] = None,
        extra: str = "",
    ) -> np.ndarray:
        """Draw the whole HUD directly onto `frame` (modified in place) and return it."""
        h, w = frame.shape[:2]
        s = max(0.5, w / 960)  # scale UI with frame size

        # boxes first, so the banner and text are drawn on top of them
        self._draw_boxes(frame, status.detections or detections, s)

        # ---- status banner
        colour = STATE_COLOUR[status.state]
        # flashing: time * 4 changes every 0.25 s, so in RED the banner swaps
        # between red and black about twice per second to grab attention
        flash_off = status.state == RED and int(time.monotonic() * 4) % 2 == 0
        banner_h = int(56 * s)
        # draw the banner on a copy, then blend 75% banner + 25% camera image,
        # which makes the banner slightly see-through
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_h), C_BLACK if flash_off else colour, -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        title = f"{status.state}  |  {STATE_TEXT[status.state]}"
        tw, th = cv2.getTextSize(title, FONT, 0.9 * s, 2)[0]
        # centre the title in the banner
        cv2.putText(frame, title, ((w - tw) // 2, (banner_h + th) // 2), FONT, 0.9 * s,
                    C_RED if flash_off else C_WHITE, max(2, int(2 * s)), cv2.LINE_AA)

        # ---- RED border
        if status.state == RED and not flash_off:
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), C_RED, int(10 * s))

        # ---- FPS (top-right, under banner)
        fps_txt = f"FPS {fps:4.1f}"
        if infer_fps is not None:
            fps_txt += f" | NPU {infer_fps:4.1f}"   # only on the Pi: AI results per second
        fw = cv2.getTextSize(fps_txt, FONT, 0.6 * s, 1)[0][0]
        _text(frame, fps_txt, (w - fw - int(10 * s), banner_h + int(26 * s)), 0.6 * s, bg=C_BLACK)

        # ---- hands-off timer + bar (bottom-left)
        y0 = h - int(60 * s)
        timer_txt = (f"Hands off: {status.off_seconds:4.1f} s" if not status.hands_on
                     else "Hands on wheel")
        _text(frame, timer_txt, (int(12 * s), y0), 0.7 * s, colour, max(1, int(2 * s)), bg=C_BLACK)

        bar_x, bar_y = int(12 * s), y0 + int(12 * s)
        bar_w, bar_h = int(260 * s), int(14 * s)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), C_GREY, -1)   # empty bar
        # how full the bar is: 0 = just let go, 1 = reached the RED threshold (capped at full)
        frac = min(1.0, status.off_seconds / self.red_after)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + int(bar_w * frac), bar_y + bar_h), colour, -1)
        # small amber tick mark showing where AMBER starts (1.0 / 2.5 = 40% along)
        ax = bar_x + int(bar_w * self.amber_after / self.red_after)
        cv2.line(frame, (ax, bar_y - 3), (ax, bar_y + bar_h + 3), C_AMBER, 2)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), C_WHITE, 1)   # outline

        # ---- 15-frame window squares (bottom-right)
        # one square per frame in the smoothing window, oldest on the left:
        # green = hands on in that frame, red = hands off
        n = len(status.window)
        sq, gap = int(12 * s), int(4 * s)
        total = max(n, 15) * (sq + gap)     # reserve room for 15 squares even at start-up
        wx, wy = w - total - int(10 * s), h - int(30 * s)
        _text(frame, f"window {sum(status.window)}/{n} on", (wx, wy - int(8 * s)), 0.45 * s, bg=C_BLACK)
        for i, on in enumerate(status.window):
            x = wx + i * (sq + gap)
            cv2.rectangle(frame, (x, wy), (x + sq, wy + sq), C_GREEN if on else C_RED, -1)

        # ---- classification mode: class probability bars
        if status.top_label is not None:
            self._draw_probs(frame, status, banner_h, s)
            if extra:
                _text(frame, extra, (int(12 * s), h - int(90 * s)), 0.5 * s, bg=C_BLACK)
            return frame

        # ---- extra info line (detection mode)
        info = f"hands seen: {status.n_hands}"
        if not status.wheel_visible:
            # say whether we are using the remembered wheel box or have no wheel at all
            info += "  |  wheel: last known box" if status.wheel_from_memory else "  |  WHEEL NOT DETECTED"
        if extra:
            info += f"  |  {extra}"
        _text(frame, info, (int(12 * s), banner_h + int(26 * s)), 0.55 * s,
              C_WHITE if status.wheel_visible else C_AMBER, bg=C_BLACK)
        return frame

    @staticmethod
    def _draw_probs(frame, status, banner_h, s):
        """Classification mode: one horizontal bar per class showing its probability."""
        probs = status.probs or {status.top_label: status.top_score}
        x0, y = int(12 * s), banner_h + int(26 * s)
        bw, bh = int(180 * s), int(16 * s)
        for name, p in sorted(probs.items(), key=lambda kv: -kv[1]):   # most likely class first
            n = "".join(ch for ch in name.lower() if ch.isalnum())
            # green for hands_on, red for hands_off, blue for anything else (e.g. mixed_bg)
            c = C_GREEN if n == "handson" else (C_RED if n == "handsoff" else C_WHEEL)
            tw, _ = _text(frame, f"{name:10s}", (x0, y + bh - 3), 0.5 * s, bg=C_BLACK)
            bx = x0 + int(110 * s)
            cv2.rectangle(frame, (bx, y), (bx + bw, y + bh), C_GREY, -1)
            cv2.rectangle(frame, (bx, y), (bx + int(bw * float(p)), y + bh), c, -1)
            _text(frame, f"{float(p):.0%}", (bx + bw + int(6 * s), y + bh - 3), 0.5 * s, bg=C_BLACK)
            y += bh + int(8 * s)

    @staticmethod
    def _draw_boxes(frame, detections, s):
        """Draw a coloured rectangle and a label like "hand ON (45%) 0.87" for each detection."""
        # wheel first so hand boxes sit on top
        # (sort key is False for the wheel, True for hands, and False sorts first)
        for d in sorted(detections, key=lambda d: d.label != WHEEL):
            x, y, bw, bh = (int(v) for v in d.box)
            c = CLASS_COLOUR.get(d.label, C_WHITE)
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), c, max(2, int(2 * s)))
            name = {HAND_ON: "hand ON", HAND_OFF: "hand OFF", WHEEL: "wheel"}.get(d.label, d.label)
            if d.overlap is not None:
                name += f" ({d.overlap:.0%})"       # the overlap % used for the 30% rule
            # label sits just above the box (but never off the top of the image)
            _text(frame, f"{name} {d.score:.2f}", (x + 2, max(12, y - 6)), 0.5 * s, C_BLACK, 1, bg=c)
