The project went through six stages: capture photos, label them, train, quantize and export, package for the camera, then run the monitor.

1. Collecting the data
We set up a steering wheel and took about 662 photos, sorted into three folders:

Folder	Photos	What's in it
hands on	170	Hands gripping the wheel
hands off	122	Wheel with no hands on it
mixed bg	370	Varied backgrounds: other people, faces, bags, bottles, empty rooms, dark shots
The mixed-background photos teach the model what is not a hand on the wheel, which cuts false alarms. capture_images.py takes more photos on the Pi itself: keys 1, 2 and 3 save into the three folders, and b toggles burst mode.

2. Labeling: two classes instead of "on" and "off"
The original brief used three detector classes (hand_on_wheel, hand_off_wheel, steering_wheel), and our first Roboflow project was an image classifier. We switched to an Object Detection project with only two classes:

Hand: every visible hand, fingers and back of the hand included, also hands of people in the background.
Steering Wheel: one box around the round rim only, not the column.
Why: whether a hand is "on" is a relationship between the hand and the wheel, not something a hand looks like by itself. A hand near the rim and a hand on the rim look almost the same in the pixels, so the network struggles to separate them and labels become inconsistent. Finding where the hand and the wheel are is easy and consistent. The on/off decision then becomes simple geometry that we can explain on screen and tune without retraining.

Model-assisted labeling. Drawing about 1,800 boxes by hand would take many hours, so:

The 122 hands-off photos were boxed by hand in Roboflow, split among group members.
The other 540 (hands on + mixed bg) were auto-labeled. Pre-trained hand detectors plus MediaPipe Hands proposed hand boxes, and YOLOE (open-vocabulary YOLO) found the wheel.
A second pass on brightened and mirrored copies caught dark or blurry hands.
A small helper YOLO was trained on these drafts and run back over the images to fill in missed hands and wheels. The result was 1,232 Hand boxes and 535 Steering Wheel boxes.
A list of the 199 images most likely to be wrong (no wheel found, possible missed hand, low-confidence box, very dark) was reviewed by hand in Roboflow. Typical fixes were faces or bag corners boxed as hands, and wheel boxes that were too big.
The dataset version was split about 70 / 20 / 10 (train / valid / test) with no augmentation in Roboflow, and exported in YOLOv11 format.

3. Training (Google Colab, training/train_colab.ipynb)
We fine-tuned the COCO-pretrained YOLO11n (about 2.6 M parameters) on a T4 GPU:

model.train(data=DATA_YAML, epochs=60, imgsz=320, batch=32, patience=20,
            hsv_v=0.5, degrees=5, translate=0.1, scale=0.4, mosaic=1.0, fliplr=0.5,
            cos_lr=True, seed=0)
Setting	Why
YOLO11n	The smallest YOLO11; fits the IMX500's memory and has official IMX500 export in Ultralytics
imgsz=320	The input size the model runs at on the camera; train at the size you deploy
60 epochs, patience 20, cosine LR	Enough to converge on ~660 images; early stopping prevents overfitting
hsv_v=0.5	Many photos are dark, so brightness augmentation makes it robust to lighting
fliplr=0.5, mosaic, scale, translate	Left and right hands, and more variety from a small dataset
Results on the validation set: precision ≈ 0.98, recall ≈ 0.99, mAP50 ≈ 0.99, mAP50-95 ≈ 0.75. The confusion matrix shows 99 % of hands and 100 % of wheels found with the right class. These numbers come from the same set-up as the training photos, so accuracy in a new car, with new people or new lighting will be lower. Plots are in docs/.

4. INT8 quantization and IMX500 export
The IMX500's accelerator only runs 8-bit integer networks, so the model has to be quantized:

best.export(format="imx", data="data.yaml", imgsz=320)
Ultralytics uses Sony's Model Compression Toolkit (MCT) for post-training INT8 quantization, calibrated on real images to pick the value ranges. Then the IMX500 converter produces best_imx_model/packerOut.zip and labels.txt. Export at imgsz=320, the same size as training.

Problems we hit and how we fixed them:

The export failed in Colab: a required package (edge-mdt-tpc) was missing, and Colab's PyTorch was too new for the converter. We ran the export in a separate Python 3.11 environment with pinned versions: Ultralytics 8.4, PyTorch 2.11, edge-mdt-tpc, MCT, imx500-converter[pt] and pydantic<2.12.
In a headless environment, set MPLBACKEND=Agg so matplotlib doesn't try to open a window during export.
Calibrating on all 540 images ran out of memory (15 GB). About 120 representative images were plenty.
The final model uses 3.76 MB of the 8 MB on-chip memory (48 %).

5. Packaging for the camera (on the Pi)
setup_pi.sh installs imx500-all, Picamera2, OpenCV, NumPy and gpiozero, then runs:

imx500-package -i best_imx_model/packerOut.zip -o best_imx_model/
This builds network.rpk, the firmware file loaded onto the camera. The first run of the monitor uploads it to the sensor, which takes about a minute.

6. The runtime logic on the Pi
run_monitor.py loads the .rpk onto the IMX500, reads the output tensor every frame, converts the boxes to screen coordinates, and keeps the best wheel and up to two hands. safety_monitor.py then decides:

A. Overlap rule (per hand, per frame)

overlap = area(hand box ∩ wheel box padded by 5 %) / area(hand box)
hand is ON if overlap ≥ 0.30, otherwise OFF
We divide by the hand's area rather than using IoU because the wheel box is much bigger than a hand, so IoU would stay tiny even for a hand fully on the rim. The 5 % padding catches hands gripping the outside of the rim, and 30 % accepts a grip that partly sticks out of the box while rejecting a hand that only touches a corner. Confidence thresholds are 0.45 for hands and 0.35 for the wheel.

B. Smoothing. The last 15 frames are kept, and hands count as on when at least 50 % of them were hands-on, so one missed detection can't trigger an alarm. If the wheel is missed for a moment, its last box is reused for up to 2 s.

C. State machine. GREEN while hands are on or off for less than 1.0 s, AMBER from 1.0 to 2.5 s, RED after 2.5 s. The hands-off timer starts at the first hands-off frame, so smoothing doesn't delay the alarm. The amber stage exists because brief hand movements (gear change, mirror) are normal driving.

D. Output. hud_renderer.py draws the boxes ("hand ON 73 %"), the status banner, the hands-off timer bar, the frame window and FPS. RED shows a flashing "TAKE OVER NOW!" with a red border and can drive a buzzer. Every state change goes to driver_safety_events.csv.

Demo Video: https://youtu.be/vH3o623kQUw
