Optional files. The app works without any of them.

best.pt      - a YOLOv8 POSE weights file (17 body points). If present it is used instead of the standard pose model.
model.h5     - a single-image classifier (Keras, any input size, 1 sigmoid output; the one from the Shoplifting-Detection-System
               repository is 128x128 RGB). Turn on "Use model.h5 as a second check" in the Control panel. It can confirm or
               soften the pose result for a person who is already looking suspicious, but it can never raise an alert on its own.
               Needs: pip install tensorflow
lstm.h5      - pose LSTM. Input: 30 frames x 18 values (the first 18 numbers produced by cues.py). Last output = probability.
               Without this file the built-in rule-based scorer is used.
cnn_lstm.h5  - CNN-LSTM. Input: 30 frames x 64 x 64 x 3 (RGB person crops scaled 0-1). Last output = probability.

items.pt     - (optional) your own YOLOv8 detection model for shop items. If it is missing and the item check is
               turned on, the standard yolov8n.pt (COCO: bottle, cup, phone, book, fruit...) is downloaded once.
