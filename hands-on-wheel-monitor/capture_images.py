#!/usr/bin/env python3
"""
capture_images.py - collect more training photos on the Pi with the IMX500 camera.

    python3 capture_images.py --out ~/dataset

Keys in the preview window:
    1 = save to "hands on"     2 = save to "hands off"     3 = save to "mixed bg"
    b = burst mode toggle (saves every 0.5 s to the last chosen folder)
    q = quit

The folder names match what auto_label.py expects.
"""

import argparse
import os
import time
from datetime import datetime

import cv2
from picamera2 import Picamera2

FOLDERS = {ord("1"): "hands on", ord("2"): "hands off", ord("3"): "mixed bg"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/dataset"))
    ap.add_argument("--size", type=int, nargs=2, default=[1280, 960])
    args = ap.parse_args()
    for f in FOLDERS.values():
        os.makedirs(os.path.join(args.out, f), exist_ok=True)

    picam2 = Picamera2()
    picam2.configure(picam2.create_preview_configuration(
        main={"size": tuple(args.size), "format": "RGB888"}))
    picam2.start()
    time.sleep(1)

    current, burst, last = None, False, 0.0
    counts = {f: len(os.listdir(os.path.join(args.out, f))) for f in FOLDERS.values()}
    while True:
        frame = picam2.capture_array("main")
        key = cv2.waitKey(1) & 0xFF
        save = False
        if key in FOLDERS:
            current, save = FOLDERS[key], True
        elif key == ord("b"):
            burst = not burst
        elif key == ord("q"):
            break
        if burst and current and time.time() - last > 0.5:
            save = True
        if save and current:
            fn = os.path.join(args.out, current, f"{datetime.now():%Y%m%d_%H%M%S_%f}.jpg")
            cv2.imwrite(fn, frame)
            counts[current] += 1
            last = time.time()

        view = cv2.resize(frame, (640, 480))
        txt = "  ".join(f"{k}:{v}" for k, v in counts.items())
        cv2.putText(view, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.putText(view, f"burst {'ON' if burst else 'off'} -> {current}", (8, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
        cv2.imshow("capture (1=on 2=off 3=mixed b=burst q=quit)", view)
    picam2.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
