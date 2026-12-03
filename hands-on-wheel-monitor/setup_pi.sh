#!/usr/bin/env bash
# setup_pi.sh - one-time setup on the Raspberry Pi 5 (Raspberry Pi OS Bookworm, 64-bit).
#
#   cd ~/hands_on_wheel && bash setup_pi.sh
#
# Expects ~/hands_on_wheel/best_imx_model/packerOut.zip (from the Colab notebook).
set -euo pipefail
cd "$(dirname "$0")"

echo "==> Installing IMX500 firmware, tools, Picamera2 and OpenCV"
sudo apt-get update
sudo apt-get full-upgrade -y
sudo apt-get install -y imx500-all python3-picamera2 python3-opencv python3-numpy python3-gpiozero

if [ ! -f best_imx_model/packerOut.zip ]; then
  echo "!! best_imx_model/packerOut.zip not found - copy the folder from Colab first."
  exit 1
fi

echo "==> Packaging the INT8 model into camera firmware (network.rpk)"
imx500-package -i best_imx_model/packerOut.zip -o best_imx_model/
ls -lh best_imx_model/network.rpk

echo
echo "Done. If imx500-all was installed for the first time, reboot once:  sudo reboot"
echo "Then run:  python3 run_monitor.py --mode imx500 --rpk best_imx_model/network.rpk"
