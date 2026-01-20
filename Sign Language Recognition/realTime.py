import cv2
import mediapipe
import os
import time
from collections import deque
import torch
import pandas as pd
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from CNNModel import CNNModel

HAND_LANDMARK_NAMES = [
    "WRIST",
    "THUMB_CMC",
    "THUMB_MCP",
    "THUMB_IP",
    "THUMB_TIP",
    "INDEX_FINGER_MCP",
    "INDEX_FINGER_PIP",
    "INDEX_FINGER_DIP",
    "INDEX_FINGER_TIP",
    "MIDDLE_FINGER_MCP",
    "MIDDLE_FINGER_PIP",
    "MIDDLE_FINGER_DIP",
    "MIDDLE_FINGER_TIP",
    "RING_FINGER_MCP",
    "RING_FINGER_PIP",
    "RING_FINGER_DIP",
    "RING_FINGER_TIP",
    "PINKY_MCP",
    "PINKY_PIP",
    "PINKY_DIP",
    "PINKY_TIP",
]

# Load the model (numbers).
model = CNNModel(num_classes=9)
model_path = "CNN_model_number_custom.pth"
if not os.path.exists(model_path):
    model_path = "CNN_model_number_SIBI.pth"
model.load_state_dict(torch.load(model_path, map_location="cpu"))

# Set up video capture and MediaPipe Hands.
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: 카메라 접근 권한이 없거나 장치를 열 수 없습니다.")
    raise SystemExit(1)
base_options = python.BaseOptions(
    model_asset_path="hand_landmarker.task",
    delegate=python.BaseOptions.Delegate.CPU,
)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)
handDetector = vision.HandLandmarker.create_from_options(options)

cv2.namedWindow('digit', cv2.WINDOW_NORMAL)

# Save one frame per second.
output_dir = "captures_1hz"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
last_save_time = 0.0

# Define the classes (model trained on digits 1-9 mapped to 0-8).
classes = {str(i + 1): i for i in range(9)}
model.eval()

# Simple temporal smoothing to reduce flicker/misclassifications.
pred_history = deque(maxlen=7)
min_confidence = 0.6

while True:
    ret, frame = cap.read()
    if not ret:
        continue
    # Flip the frame horizontally for a mirrored view.
    height, width, _ = frame.shape
    # Convert the frame to RGB for MediaPipe processing.
    # ROI: 우측 상단 1/6 (가로 1/3, 세로 1/2)
    roi_w = width // 3
    roi_h = height // 2
    roi_x1 = max(0, width - roi_w)
    roi_y1 = 0
    roi = frame[roi_y1:roi_h, roi_x1:width]

    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    mp_image = mediapipe.Image(image_format=mediapipe.ImageFormat.SRGB, data=roi_rgb)
    imgMediapipe = handDetector.detect_for_video(mp_image, int(time.time() * 1000))
    display_text = "DIGIT: -"

    coordinates = []
    x_Coordinates = []
    y_Coordinates = []
    z_Coordinates = []

    if imgMediapipe.hand_landmarks:
        for handLandmarks in imgMediapipe.hand_landmarks:
            data = {}
            # Extract and normalize landmark coordinates.
            for i in range(len(handLandmarks)):
                lm = handLandmarks[i]
                x_Coordinates.append(lm.x)
                y_Coordinates.append(lm.y)
                z_Coordinates.append(lm.z)

            # Apply Min-Max normalization.
            for i in range(len(handLandmarks)):
                lm = handLandmarks[i]
                name = HAND_LANDMARK_NAMES[i] if i < len(HAND_LANDMARK_NAMES) else f"LM_{i}"
                data[f"{name}_x"] = lm.x - min(x_Coordinates)
                data[f"{name}_y"] = lm.y - min(y_Coordinates)
                data[f"{name}_z"] = lm.z - min(z_Coordinates)
            coordinates.append(data)

        predictions = []
        # Convert landmarks to model input.
        coordinates = pd.DataFrame(coordinates)
        coordinates = np.reshape(coordinates.values, (coordinates.shape[0], 63, 1))
        coordinates = torch.from_numpy(coordinates).float()

        # Predict the class.
        with torch.no_grad():
            outputs = model(coordinates)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
            pred = int(np.argmax(probs))
            conf = float(probs[pred])

        pred_history.append(pred if conf >= min_confidence else None)
        # Majority vote over recent confident predictions.
        valid_preds = [p for p in pred_history if p is not None]
        if valid_preds:
            pred = max(set(valid_preds), key=valid_preds.count)
            predicted_character = next((k for k, v in classes.items() if v == pred), None)
            display_text = f"DIGIT: {predicted_character}" if predicted_character else "DIGIT: ?"
        else:
            display_text = "DIGIT: -"

    # Save one frame per second.
    now = time.time()
    if now - last_save_time >= 1.0:
        ts = time.strftime("%Y%m%d_%H%M%S")
        fpath = os.path.join(output_dir, f"frame_{ts}.png")
        cv2.imwrite(fpath, frame)
        last_save_time = now

    # ROI 표시 + 텍스트 표시
    cv2.rectangle(frame, (roi_x1, roi_y1), (width - 1, roi_h - 1), (0, 255, 0), 2)
    cv2.putText(frame, display_text, (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 4)
    cv2.imshow('digit', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break  # Exit the loop if 'q' is pressed.
# Release resources.
cap.release()
cv2.destroyAllWindows()
