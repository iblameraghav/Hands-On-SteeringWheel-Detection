#!/usr/bin/env python3
"""
run_monitor.py - entry point for the Hands-on-Wheel Driver Monitoring System.

Modes
-----
imx500  (Raspberry Pi 5 + Sony IMX500 AI camera)
        The YOLO11n network runs on the camera's NPU from network.rpk; this
        script only parses the output tensors, runs the safety state machine
        and draws the HUD.

            python3 run_monitor.py --mode imx500 --rpk best_imx_model/network.rpk

Works with both model types (auto-detected):
  detect    classes "hand" + "steering wheel"; ON = hand box overlaps wheel box
  classify  classes "hands_on" / "hands_off" / "mixed_bg"; ON = top class is hands_on

pc      (laptop / desktop testbed with Ultralytics + best.pt)
        Same state machine and HUD, inference on the CPU/GPU.

            python run_monitor.py --mode pc --weights best.pt --source 0            # webcam
            python run_monitor.py --mode pc --weights best.pt --source drive.mp4    # video
            python run_monitor.py --mode pc --weights best.pt --source dataset/images/test

Keys: q / Esc quit, f toggle fullscreen, s save a screenshot.
"""

# =============================================================================
# HOW THIS FILE FITS IN (overview for explaining the project)
# -----------------------------------------------------------------------------
# The system is split into three files:
#   run_monitor.py    (this file)  camera -> model output -> detections -> loop
#   safety_monitor.py              detections -> GREEN / AMBER / RED decision
#   hud_renderer.py                draws the boxes, banner, timer, etc. on screen
#
# Every frame goes through the same pipeline:
#   1. grab a camera frame (Pi camera, webcam, video or image folder)
#   2. get the model's output for that frame
#        - on the Pi, the AI model runs ON THE CAMERA CHIP ITSELF (the IMX500
#          has its own small neural-network processor, the "NPU"), so the Pi's
#          CPU only has to read the results
#        - on a PC, Ultralytics runs the model on the CPU/GPU
#   3. turn the raw output into a clean list of Detection objects
#   4. SafetyMonitor decides if hands are on the wheel and what state we are in
#   5. Alerter beeps when the state is RED
#   6. HudRenderer draws everything and Display shows it in a window
# =============================================================================

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from datetime import datetime
from typing import List, Optional

import cv2           # OpenCV: drawing, windows, video/image reading and writing
import numpy as np   # fast array maths on the model's output tensors

from hud_renderer import HudRenderer
from safety_monitor import CLASS_NAMES, RED, WHEEL, Detection, SafetyMonitor, canonical_label

HERE = os.path.dirname(os.path.abspath(__file__))       # folder this script lives in
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")    # file types accepted in image-folder mode


# ---------------------------------------------------------------- helpers
def load_labels(path: Optional[str]) -> List[str]:
    """Read the class names (one per line) from labels.txt.

    The model only outputs class NUMBERS (0, 1, ...). labels.txt tells us which
    name each number means, e.g. line 0 = "hand", line 1 = "steering wheel".
    If the file is missing or empty we fall back to the default CLASS_NAMES.
    """
    if path and os.path.exists(path):
        with open(path) as f:
            labels = [ln.strip() for ln in f if ln.strip()]   # skip blank lines
        if labels:
            return labels
    return list(CLASS_NAMES)


class FpsMeter:
    """Measures frames per second, smoothed so the number on screen does not jump.

    Uses an exponential moving average: each new reading only moves the shown
    value by `alpha` (10%), so one slow frame does not make the FPS flicker.
    """

    def __init__(self, alpha: float = 0.1):
        self.alpha, self.fps, self._last = alpha, 0.0, None

    def tick(self) -> float:
        """Call once per frame; returns the current smoothed FPS."""
        now = time.perf_counter()               # high-precision clock
        if self._last is not None:
            dt = now - self._last               # seconds since the previous frame
            if dt > 0:
                inst = 1.0 / dt                 # instantaneous FPS for this one frame
                # first reading: take it as is; afterwards blend 90% old + 10% new
                self.fps = inst if self.fps == 0 else (1 - self.alpha) * self.fps + self.alpha * inst
        self._last = now
        return self.fps


class Alerter:
    """Terminal bell + optional GPIO buzzer while the state is RED."""

    def __init__(self, buzzer_pin: Optional[int]):
        self.buzzer = None
        if buzzer_pin is not None:
            try:
                # gpiozero only exists on the Pi, so import it only when a buzzer is asked for
                from gpiozero import Buzzer
                self.buzzer = Buzzer(buzzer_pin)
            except Exception as exc:
                # no buzzer is not fatal: the on-screen alert still works
                print(f"[alert] buzzer on GPIO{buzzer_pin} unavailable: {exc}")
        self._on = False   # are we currently alerting? (so we only react to CHANGES)

    def set(self, red: bool) -> None:
        """Called every frame with True when the state is RED."""
        if red and not self._on:
            # just ENTERED red: "\a" rings the terminal bell, then start beeping
            print("\a[ALERT] TAKEOVER REQUIRED - hands off wheel too long", flush=True)
            if self.buzzer:
                # beep() keeps beeping in the background until off() is called
                self.buzzer.beep(on_time=0.15, off_time=0.15)
        elif not red and self._on and self.buzzer:
            # just LEFT red: silence the buzzer
            self.buzzer.off()
        self._on = red

    def close(self) -> None:
        """Make sure the buzzer is silent and the GPIO pin is released on exit."""
        if self.buzzer:
            self.buzzer.off()
            self.buzzer.close()


class Display:
    """Shows the HUD frame in a window, optionally records it to an .mp4,
    and handles the keyboard shortcuts (q/Esc, f, s)."""

    def __init__(self, headless: bool, record: Optional[str], name: str = "Hands-on-Wheel Monitor"):
        self.headless, self.name, self.record = headless, name, record
        self.writer = None          # the video writer is created lazily on the first frame
        self.fullscreen = False
        if not headless:
            cv2.namedWindow(name, cv2.WINDOW_NORMAL)   # WINDOW_NORMAL = resizable window

    def show(self, frame: np.ndarray, fps: float) -> bool:
        """Returns False when the user asked to quit."""
        if self.record:
            if self.writer is None:
                # we only know the frame size once the first frame arrives
                h, w = frame.shape[:2]
                # recording frame rate = measured FPS, kept between 5 and 30 (15 if unknown)
                self.writer = cv2.VideoWriter(self.record, cv2.VideoWriter_fourcc(*"mp4v"),
                                              max(5.0, min(30.0, fps or 15.0)), (w, h))
            self.writer.write(frame)
        if self.headless:
            return True             # no window (e.g. running over SSH): nothing to show
        cv2.imshow(self.name, frame)
        key = cv2.waitKey(1) & 0xFF     # wait 1 ms for a key press; & 0xFF keeps the ASCII code
        if key in (ord("q"), 27):       # 27 = Esc
            return False
        if key == ord("f"):
            self.fullscreen = not self.fullscreen
            cv2.setWindowProperty(self.name, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)
        if key == ord("s"):
            # save the current HUD frame with a timestamp in the file name
            fn = f"screenshot_{datetime.now():%Y%m%d_%H%M%S}.jpg"
            cv2.imwrite(fn, frame)
            print(f"saved {fn}")
        return True

    def close(self) -> None:
        if self.writer:
            self.writer.release()       # finish writing the .mp4 so it is playable
        if not self.headless:
            cv2.destroyAllWindows()


def keep_best_per_class(dets: List[Detection], max_hands: int = 2) -> List[Detection]:
    """At most one wheel and `max_hands` hands (highest score first).

    A car has one steering wheel and a driver has two hands, so any extra boxes
    are almost certainly false detections; we keep only the most confident ones.
    """
    # drop unknown classes, then sort from most to least confident
    dets = sorted((d for d in dets if canonical_label(d.label) is not None), key=lambda d: -d.score)
    wheel = [d for d in dets if canonical_label(d.label) == WHEEL][:1]          # best 1 wheel
    hands = [d for d in dets if canonical_label(d.label) != WHEEL][:max_hands]  # best 2 hands
    return wheel + hands


# ------------------------------------------------------------ IMX500 mode
def run_imx500(args, monitor: SafetyMonitor, hud: HudRenderer, display: Display, alerter: Alerter):
    """Main loop on the Raspberry Pi 5 with the Sony IMX500 AI camera.

    The model (network.rpk) is uploaded INTO the camera, which runs it on every
    frame. Each captured frame comes with "metadata" that contains the model's
    output tensors, so this loop just reads them, parses them and draws the HUD.
    """
    # Pi-only libraries, imported here so PC mode still works without them
    from picamera2 import Picamera2
    from picamera2.devices import IMX500

    # labels.txt is looked for next to the .rpk file unless --labels is given
    labels = load_labels(args.labels or os.path.join(os.path.dirname(args.rpk), "labels.txt"))
    print(f"[imx500] labels: {labels}")

    # IMX500 must be created before Picamera2 so the network firmware is loaded
    imx500 = IMX500(args.rpk)
    picam2 = Picamera2(imx500.camera_num)
    config = picam2.create_preview_configuration(
        main={"size": tuple(args.size), "format": "RGB888"},  # RGB888 == BGR byte order for OpenCV
        controls={"FrameRate": args.fps},
        buffer_count=12,   # extra frame buffers so capture never stalls while we process
    )
    print("[imx500] uploading network to the camera (first run takes ~1 min) ...")
    imx500.show_network_fw_progress_bar()
    picam2.start(config, show_preview=False)   # no built-in preview: we draw our own window
    if args.preserve_aspect:
        # crop the camera image so it has the same shape as the network input
        imx500.set_auto_aspect_ratio()
    # size of the image the network actually sees (e.g. 320x320), which is
    # smaller than the displayed stream (e.g. 640x480)
    in_w, in_h = imx500.get_input_size()
    print(f"[imx500] network input {in_w}x{in_h}, stream {args.size[0]}x{args.size[1]} @ {args.fps} fps")

    # two FPS meters: camera frames per second vs. NPU results per second
    # (the NPU can be slower than the camera, so they are shown separately)
    fps_cam, fps_npu = FpsMeter(), FpsMeter()
    last_dets: List[Detection] = []
    last_cls = None          # (label, score, probs) in classification mode
    task = args.task         # "auto" is resolved from the first output
    try:
        while True:
            # capture one frame + its metadata (which holds the NPU output)
            request = picam2.capture_request()
            try:
                metadata = request.get_metadata()
                # .copy() because the buffer goes back to the camera on release()
                frame = request.make_array("main").copy()
            finally:
                request.release()   # always hand the buffer back, or the camera runs out

            # the model's output tensors for this frame (None if the NPU had no new result)
            outputs = imx500.get_outputs(metadata, add_batch=True)
            if outputs is not None:
                fps_npu.tick()
                if task == "auto":
                    # a classifier gives ONE tensor (class scores); the detector
                    # gives several (boxes, scores, classes, count)
                    task = "classify" if len(outputs) == 1 else "detect"
                    print(f"[imx500] model type: {task}")
                if task == "classify":
                    last_cls = parse_classification(outputs[0], labels)
                else:
                    last_dets = parse_imx500_outputs(outputs, metadata, imx500, picam2, labels,
                                                     args, in_w, in_h)
            # when the NPU did not deliver a new result for this frame we keep the last one

            # feed the (new or reused) result to the safety state machine
            if task == "classify":
                lbl, sc, probs = last_cls or ("none", 0.0, {})   # nothing yet -> counts as hands off
                status = monitor.update_classification(lbl, sc, probs, args.on_labels, args.cls_threshold)
            else:
                status = monitor.update(last_dets)
            alerter.set(status.state == RED)        # beep while RED
            hud.draw(frame, status.detections, status, fps_cam.tick(), fps_npu.fps)
            if not display.show(frame, fps_cam.fps):
                break                               # user pressed q / Esc
    finally:
        picam2.stop()


def parse_imx500_outputs(outputs, metadata, imx500, picam2, labels, args, in_w, in_h) -> List[Detection]:
    """
    Ultralytics' IMX export embeds NMS, so the camera returns:
        outputs[0] boxes   (1, N, 4)  x0, y0, x1, y1 in network-input pixels
        outputs[1] scores  (1, N)
        outputs[2] classes (1, N)
        outputs[3] number of valid detections (newer exports)

    (NMS = non-maximum suppression: merging overlapping duplicate boxes. It is
    already done on the camera, so we get a short clean list of boxes.)
    """
    # [0] removes the batch dimension (we always process 1 image at a time)
    boxes, scores, classes = outputs[0][0], outputs[1][0], outputs[2][0]
    boxes = np.asarray(boxes, dtype=np.float32)
    if len(outputs) > 3:
        # the tensors have a fixed size N; only the first n_valid rows are real
        # detections, the rest is padding that must be ignored
        try:
            n_valid = int(np.asarray(outputs[3]).reshape(-1)[0])
            boxes, scores, classes = boxes[:n_valid], scores[:n_valid], classes[:n_valid]
        except (ValueError, IndexError):
            pass
    # --- coordinate conversion, step 1: make the box format match Picamera2 ---
    if args.bbox_order == "xy":                      # -> y0, x0, y1, x1 (what Picamera2 expects)
        boxes = boxes[:, [1, 0, 3, 2]]               # swap x and y columns
    if args.bbox_normalization:                      # -> 0..1
        # divide by the network input size so coordinates become fractions (0..1)
        boxes = boxes / np.array([in_h, in_w, in_h, in_w], dtype=np.float32)

    dets: List[Detection] = []
    for box, score, cls in zip(boxes, scores, classes):
        score = float(score)
        cls = int(cls)
        if cls < 0 or cls >= len(labels):          # class number not in labels.txt
            continue
        label = labels[cls]
        if canonical_label(label) is None:          # unused/extra class, e.g. Roboflow project name
            continue
        # the wheel gets its own (lower) confidence threshold because it is big,
        # often partly cut off by the frame edge, and easier to under-score
        thr = args.wheel_threshold if canonical_label(label) == WHEEL else args.threshold
        if score < thr:
            continue
        # --- coordinate conversion, step 2: network coords -> displayed frame pixels ---
        # The network saw a small (e.g. 320x320), possibly cropped image; the
        # screen shows the full 640x480 stream. Picamera2 handles the scaling
        # and cropping and returns x, y, width, height in frame pixels.
        x, y, w, h = imx500.convert_inference_coords(tuple(box), metadata, picam2)
        dets.append(Detection(cls, label, score, (int(x), int(y), int(w), int(h))))
    return keep_best_per_class(dets)


def parse_classification(output, labels):
    """Class scores (1, nc) -> (top label, top score, {label: prob})."""
    p = np.asarray(output, dtype=np.float32).reshape(-1)   # flatten to a 1-D list of scores
    n = min(len(p), len(labels))                           # guard against a size mismatch
    p, names = p[:n], labels[:n]
    # Some exports give raw scores ("logits") instead of probabilities. Real
    # probabilities are >= 0 and add up to 1; if not, apply softmax to convert.
    if p.min() < 0 or abs(float(p.sum()) - 1.0) > 0.05:   # logits -> probabilities
        e = np.exp(p - p.max())          # subtracting the max avoids overflow in exp()
        p = e / e.sum()
    i = int(np.argmax(p))                # index of the most likely class
    return names[i], float(p[i]), {nm: float(v) for nm, v in zip(names, p)}


# ---------------------------------------------------------------- PC mode
def run_pc(args, monitor: SafetyMonitor, hud: HudRenderer, display: Display, alerter: Alerter):
    """Main loop for testing on a laptop/desktop with the Ultralytics .pt model.

    Same SafetyMonitor and HUD as on the Pi; only where the frames come from
    and where the model runs is different.
    """
    from ultralytics import YOLO

    model = YOLO(args.weights)
    labels = [model.names[i] for i in sorted(model.names)]   # class names stored inside the .pt
    print(f"[pc] labels: {labels}")

    # --source can be a webcam number ("0"), a video file, or a folder of images
    src = args.source
    images: List[str] = []
    cap = None
    if os.path.isdir(src):
        images = sorted(p for p in glob.glob(os.path.join(src, "*")) if p.lower().endswith(IMG_EXT))
        if not images:
            sys.exit(f"no images in {src}")
    else:
        cap = cv2.VideoCapture(int(src) if src.isdigit() else src)   # digit -> webcam index
        if not cap.isOpened():
            sys.exit(f"cannot open source {src}")

    fps = FpsMeter()
    sim_t = 0.0  # simulated clock for still images (each image = 1/sim_fps seconds)
    idx = 0
    while True:
        if cap is not None:
            ok, frame = cap.read()
            if not ok:
                break               # end of video / camera unplugged
            now = None              # None -> SafetyMonitor uses the real clock
        else:
            if idx >= len(images):
                break               # all images shown
            frame = cv2.imread(images[idx])
            idx += 1
            # still images have no real timing, so pretend each one is 1/sim_fps
            # seconds after the previous one; this lets the AMBER/RED timers work
            sim_t += 1.0 / args.sim_fps
            now = sim_t

        extra = os.path.basename(images[idx - 1]) if images else ""   # file name shown on the HUD
        if model.task == "classify":
            # classification model: one label for the whole image
            res = model.predict(frame, imgsz=args.imgsz, verbose=False)[0]
            lbl, sc, probs = parse_classification(res.probs.data.cpu().numpy(), labels)
            status = monitor.update_classification(lbl, sc, probs, args.on_labels,
                                                   args.cls_threshold, now)
            alerter.set(status.state == RED)
            hud.draw(frame, [], status, fps.tick(), None, extra)   # no boxes to draw
            if not display.show(frame, fps.fps):
                break
            # --step: wait for any key before the next image (q / Esc quits)
            if images and args.step and (cv2.waitKey(0) & 0xFF) in (ord("q"), 27):
                break
            continue

        # detection model: ask for boxes above the LOWER of the two thresholds,
        # then apply the correct per-class threshold below
        res = model.predict(frame, imgsz=args.imgsz, conf=min(args.threshold, args.wheel_threshold),
                            verbose=False)[0]
        dets: List[Detection] = []
        for (x0, y0, x1, y1), sc, c in zip(res.boxes.xyxy.cpu().numpy(),
                                           res.boxes.conf.cpu().numpy(),
                                           res.boxes.cls.cpu().numpy()):
            label = labels[int(c)]
            if canonical_label(label) is None:
                continue
            thr = args.wheel_threshold if canonical_label(label) == WHEEL else args.threshold
            if sc >= thr:
                # convert corner format (x0, y0, x1, y1) to (x, y, width, height)
                dets.append(Detection(int(c), label, float(sc),
                                      (int(x0), int(y0), int(x1 - x0), int(y1 - y0))))
        dets = keep_best_per_class(dets)

        status = monitor.update(dets, now)
        alerter.set(status.state == RED)
        hud.draw(frame, status.detections, status, fps.tick(), None, extra)
        if not display.show(frame, fps.fps):
            break
        if images and args.step:
            if (cv2.waitKey(0) & 0xFF) in (ord("q"), 27):
                break
    if cap is not None:
        cap.release()


# ------------------------------------------------------------------- main
def main():
    """Read the command-line options, build the pieces, and start the right loop."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["imx500", "pc"], default="imx500")
    ap.add_argument("--task", choices=["auto", "detect", "classify"], default="auto",
                    help="model type (auto-detected from the model output)")
    ap.add_argument("--on-labels", type=lambda s: [x.strip() for x in s.split(",")],
                    default=["hands_on"],
                    help="classification: labels that count as hands ON (comma list)")
    ap.add_argument("--cls-threshold", type=float, default=0.5,
                    help="classification: min probability of the ON label")
    # imx500
    ap.add_argument("--rpk", default=os.path.join(HERE, "best_imx_model", "network.rpk"))
    ap.add_argument("--labels", default=None, help="labels.txt (default: next to the .rpk)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--size", type=int, nargs=2, default=[640, 480], metavar=("W", "H"))
    ap.add_argument("--bbox-order", choices=["xy", "yx"], default="xy",
                    help="Ultralytics IMX export = xy (x0,y0,x1,y1)")
    ap.add_argument("--no-bbox-normalization", dest="bbox_normalization", action="store_false",
                    help="use if the model already outputs 0..1 boxes")
    ap.add_argument("--preserve-aspect", action="store_true",
                    help="crop the camera image to the network aspect ratio")
    # pc
    ap.add_argument("--weights", default="best.pt")
    ap.add_argument("--source", default="0", help="webcam index, video file or image folder")
    ap.add_argument("--imgsz", type=int, default=None, help="default: 224 classify, 320 detect")
    ap.add_argument("--sim-fps", type=float, default=10.0, help="clock rate for image folders")
    ap.add_argument("--step", action="store_true", help="image folders: wait for a key per image")
    # common (these are the "safety rule" settings shared by both modes)
    ap.add_argument("--threshold", type=float, default=0.45, help="min score for hand classes")
    ap.add_argument("--wheel-threshold", type=float, default=0.35, help="min score for the wheel")
    ap.add_argument("--window", type=int, default=15)          # rolling window length in frames
    ap.add_argument("--on-ratio", type=float, default=0.5,
                    help="fraction of the window that must be hands-on to count as ON")
    ap.add_argument("--amber-after", type=float, default=1.0)  # seconds hands-off before AMBER
    ap.add_argument("--red-after", type=float, default=2.5)    # seconds hands-off before RED
    ap.add_argument("--min-overlap", type=float, default=0.3,
                    help="fraction of a hand box inside the wheel box to count as ON the wheel")
    ap.add_argument("--require-both", action="store_true",
                    help="GREEN only when both hands are on the wheel (default: one is enough)")
    ap.add_argument("--wheel-memory", type=float, default=2.0,
                    help="seconds to reuse the last wheel box when the wheel is not detected")
    ap.add_argument("--log", default="driver_safety_events.csv")
    ap.add_argument("--buzzer-pin", type=int, default=None, help="GPIO pin of an active buzzer")
    ap.add_argument("--headless", action="store_true", help="no window (e.g. over SSH)")
    ap.add_argument("--record", default=None, help="save the HUD video to this .mp4")
    args = ap.parse_args()

    # pick a default input size: 320 for detection, 224 for a classifier
    # (only PC mode can check the model type up front by loading the .pt)
    if args.imgsz is None:
        args.imgsz = 320
        if args.mode == "pc" and args.task != "detect":
            try:
                from ultralytics import YOLO
                if YOLO(args.weights).task == "classify":
                    args.imgsz = 224
            except Exception:
                pass
    # fail early with a helpful hint if the packaged camera model is missing
    if args.mode == "imx500" and not os.path.exists(args.rpk):
        sys.exit(f"network file not found: {args.rpk}\n"
                 "Run: imx500-package -i best_imx_model/packerOut.zip -o best_imx_model/")

    # build the four parts of the system from the command-line settings
    monitor = SafetyMonitor(window=args.window, on_ratio=args.on_ratio,
                            amber_after=args.amber_after, red_after=args.red_after,
                            log_path=args.log, min_overlap=args.min_overlap,
                            min_hands_on=2 if args.require_both else 1,
                            wheel_memory=args.wheel_memory)
    hud = HudRenderer(args.amber_after, args.red_after)
    display = Display(args.headless, args.record)
    alerter = Alerter(args.buzzer_pin)
    try:
        if args.mode == "imx500":
            run_imx500(args, monitor, hud, display, alerter)
        else:
            run_pc(args, monitor, hud, display, alerter)
    except KeyboardInterrupt:
        pass                    # Ctrl+C is a normal way to stop
    finally:
        # always clean up: silence buzzer, close window/video, finish the CSV log
        alerter.close()
        display.close()
        monitor.close()
        print(f"events written to {os.path.abspath(args.log)} ({monitor.alert_count} takeover alerts)")


if __name__ == "__main__":
    main()
