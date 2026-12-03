# Hands-on-Wheel Driver Monitor

Real-time hands-on-wheel detection on a Raspberry Pi 5 with the Sony IMX500 AI camera. A YOLO11n detector runs on the camera's own NPU, and the Pi decides whether the driver's hands are on the steering wheel and escalates GREEN → AMBER → RED.

**Demo video:** https://youtu.be/vH3o623kQUw

[![Demo video](https://img.youtube.com/vi/vH3o623kQUw/hqdefault.jpg)](https://youtu.be/vH3o623kQUw)

## How it works

1. **On the camera (IMX500 NPU):** YOLO11n, trained at 320×320 and quantized to INT8, detects two classes: `Hand` and `Steering Wheel`. The Pi CPU never runs the network.
2. **On the Pi (CPU):** each hand box is marked **ON** when at least **30 %** of its area lies inside the wheel box (the wheel box is padded by 5 %). A frame counts as hands-on when at least one hand is ON (`--require-both` needs both). A frame with no hand visible counts as hands-off.
3. **Smoothing:** a rolling **15-frame window**. Hands count as on when at least **50 %** (`on_ratio = 0.5`) of those frames were hands-on.
4. **States:**
   - 🟢 **GREEN**: hands on, or off for less than 1.0 s
   - 🟠 **AMBER**: hands off for 1.0 to 2.5 s
   - 🔴 **RED**: hands off for more than 2.5 s. Flashing "TAKE OVER NOW!" banner, terminal alert, optional GPIO buzzer
5. **Logging:** every state change is written to `driver_safety_events.csv` as a `STATE_CHANGE` row, and entering RED also writes a `TAKEOVER_ALERT` row with its timestamp.

The hands-off timer starts from the first hands-off frame, so the smoothing delay is not lost. If the wheel is missed for a moment, its last box is reused for 2 s (the camera is fixed, so the wheel does not move).

**Limitation:** the overlap test is 2D, so a hand hovering just in front of the rim can still count as ON. Mount the camera to look at the wheel from the side or from above.

## Hardware

- Raspberry Pi 5 running Raspberry Pi OS Bookworm (64-bit)
- Raspberry Pi AI Camera (Sony IMX500)
- Display for the HUD (or run `--headless` over SSH)
- Optional: active buzzer on a GPIO pin

## Quick start on the Pi

The trained model is already in this repo (`best_imx_model/`), so you can skip training.

```bash
git clone <this-repo-url> ~/hands_on_wheel
cd ~/hands_on_wheel
bash setup_pi.sh        # installs imx500-all, Picamera2, OpenCV; builds best_imx_model/network.rpk
sudo reboot             # first time only, after imx500-all is installed
cd ~/hands_on_wheel
python3 run_monitor.py --mode imx500 --rpk best_imx_model/network.rpk
```

The first start uploads the network to the camera, which takes about a minute. Later starts are fast.

Keys: `q` / `Esc` quit, `f` toggles fullscreen, `s` saves a screenshot.

Useful options:

```bash
python3 run_monitor.py --mode imx500 --rpk best_imx_model/network.rpk --require-both     # both hands must be on
python3 run_monitor.py --mode imx500 --rpk best_imx_model/network.rpk --buzzer-pin 17    # active buzzer on GPIO17
python3 run_monitor.py --mode imx500 --rpk best_imx_model/network.rpk --record demo.mp4  # save the HUD video
python3 run_monitor.py --mode imx500 --rpk best_imx_model/network.rpk --headless         # no window
```

Tuning flags (defaults): `--min-overlap 0.3`, `--window 15`, `--on-ratio 0.5`, `--amber-after 1.0`, `--red-after 2.5`, `--threshold 0.45` (hands), `--wheel-threshold 0.35`, `--wheel-memory 2.0`.

### Test on a PC (optional)

```bash
pip install ultralytics opencv-python
python run_monitor.py --mode pc --weights best.pt --source 0                  # webcam
python run_monitor.py --mode pc --weights best.pt --source path/to/images --step
```

## Training and export

Notebook: [`training/train_colab.ipynb`](training/train_colab.ipynb) (Google Colab, T4 GPU).

- **Data:** photos of the wheel in three situations (hands on, hands off, mixed background), labeled in Roboflow as an **Object Detection** project with only two classes, `Hand` and `Steering Wheel`, exported in YOLOv11 format. "On" or "off" is never labeled; it is decided at runtime by the overlap rule.
- **Training:** YOLO11n from `yolo11n.pt`, `imgsz=320`, 60 epochs, patience 20, with brightness, rotation, scale and flip augmentation.
- **Export:** `best.export(format="imx", data=data.yaml, imgsz=320)`. Ultralytics uses Sony's Model Compression Toolkit for post-training INT8 quantization, calibrated on the training images. Export at **imgsz=320**, the same size the model was trained at. The result is `best_imx_model/packerOut.zip`; `setup_pi.sh` turns it into `network.rpk` on the Pi with `imx500-package`.
- **Export tips:** if the export fails with a matplotlib backend error in a headless environment, set `MPLBACKEND=Agg` before running it. If it fails on Python or dependency versions, run only the export on Linux/WSL with Python 3.10 or 3.11 (`yolo export model=best.pt format=imx data=data.yaml imgsz=320`).

Training curves and the confusion matrix are in [`docs/`](docs/).

The raw datasets (original photos and the auto-labeled set) are not included in this repo because of their size.

### Alternative approach

[`training/alternative_classification/`](training/alternative_classification/) holds a backup notebook that trains an image **classifier** (hands_on / hands_off / mixed_bg) with no boxes. It was not used for the final demo. `run_monitor.py` detects classification models automatically (`--task auto`) if you want to try it.

## Repository layout

```
.
├── run_monitor.py          # entry point: IMX500 camera (--mode imx500) or PC test (--mode pc)
├── safety_monitor.py       # overlap rule, 15-frame window, GREEN/AMBER/RED timers, CSV log
├── hud_renderer.py         # OpenCV HUD: boxes, status banner, hands-off timer bar, FPS
├── setup_pi.sh             # one-time Pi setup + builds network.rpk
├── capture_images.py       # optional: collect more training photos on the Pi (keys 1/2/3)
├── best.pt                 # trained YOLO11n weights (FP32, for --mode pc)
├── best_imx_model/         # INT8 IMX500 export (packerOut.zip, labels.txt, ...)
├── training/
│   ├── train_colab.ipynb   # the detection notebook used for the final model
│   └── alternative_classification/
│       └── train_colab_classification.ipynb
└── docs/                   # results.png, confusion_matrix_normalized.png
```

## Troubleshooting

- **No boxes on the Pi but `--mode pc` works:** try `--bbox-order yx` or `--no-bbox-normalization`.
- **Boxes shifted or stretched:** try `--preserve-aspect`.
- **Hands on the rim shown as OFF:** lower `--min-overlap` to 0.2. If hands near the wheel show as ON, raise it.
- **Flicker between states:** raise `--window`, or raise `--on-ratio` to about 0.6.
- **`imx500-package: command not found`:** `sudo apt install imx500-all`, then reboot.

## Credits

Group 10 project. Built with [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), Sony's IMX500 tools and [Picamera2](https://github.com/raspberrypi/picamera2).
