# Real-Time Theft Detection in Retail Store

A web console that watches shop cameras, spots suspicious behaviour with pose estimation, and emails an alert photo and a short video clip to the owner. It runs on a normal laptop with a webcam and can be scaled to CCTV (IP) cameras.

Made by Atharv Nile. Version 2.3.

## What it does

- Reads up to 4 cameras: a laptop webcam, a USB camera, an IP camera (`rtsp://...`) or a video file.
- Tracks each person with a YOLOv8 pose model and scores a set of movement cues over a 30-frame window (reaching, hand to waist or pocket, hand disappearing after a reach, and similar).
- Marks each person as Normal or Suspicious, with a confidence score and a skeleton overlay on the live view.
- On an alert it saves a photo and a clip, and sends an email with the camera name and location.
- Faces of everyone except the flagged person are blurred in photos and clips. No face recognition is used.
- Control panel: cameras, email, shop hours, detection limits, users, alert history, CSV export, backup.
- Owner and staff accounts. Staff can review alerts but cannot change settings.
- Optional daily summary email, offline-camera warning, automatic cleanup of old footage.

## Run it (Windows)

1. Install Python 3.11 or 3.12.
2. Double-click `run.bat`. The first start creates the environment and installs the libraries, which takes a few minutes and needs internet.
3. The browser opens at `http://127.0.0.1:5000`. On first use, create the owner account.
4. Open the Control panel and add your camera, then set up email.

To run by hand:

```
pip install -r requirements.txt
python app.py
```

## Email setup

Alerts are sent through Gmail. Create a 16-letter **app password** in your Google account (2-step verification must be on) and paste it in Control panel > Email, then press "Save and send test email".

The main alert address is set by `MAIL_ADDRESS` in `store.py`. Change it to your own address before using the app. The app password is saved in `settings.json`, which is ignored by Git. Never upload that file.

## Test the accuracy

1. Put short clips (10 to 30 seconds) in `test_clips/normal` and `test_clips/theft`. Aim for at least 15 of each.
2. Run `evaluate.bat`.
3. The `results` folder gets accuracy, precision, recall, F1-score and the best alert limit for your clips.

## Project files

| File | Purpose |
|---|---|
| `app.py` | Web console and API |
| `engine.py` | Cameras, clips, alerts |
| `detector.py` | Pose and item detection |
| `cues.py` | Movement cues and scoring |
| `privacy.py` | Face blur |
| `notify.py` | Email sending |
| `overlay.py` | Text and boxes drawn on photos and video |
| `store.py` | Settings, database, users |
| `evaluate.py` | Accuracy test |
| `static/` | Web pages |

## Privacy and law

An alert is not proof of theft. Always watch the clip before speaking to a customer. In India, follow the Digital Personal Data Protection Act, 2023: display a CCTV notice (the app can print one), keep footage only as long as needed, and let only trusted staff see it.

## Notes

- Model weights (`yolov8n-pose.pt`, `yolov8n.pt`) download automatically on first run.
- Photos, clips and the alert database are never stored in this repository.
