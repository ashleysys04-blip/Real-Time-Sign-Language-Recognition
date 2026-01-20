import os
import time
import cv2
import mediapipe
import numpy as np
import pandas as pd
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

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

LABELS = [str(i) for i in range(1, 10)]
SAMPLES_PER_LABEL = 200
OUTPUT_PATH = "../Data/numbers_data_custom.xlsx"


def build_landmark_row(hand_landmarks, label, label_index):
    x_coords, y_coords, z_coords = [], [], []
    for lm in hand_landmarks:
        x_coords.append(lm.x)
        y_coords.append(lm.y)
        z_coords.append(lm.z)

    row = {"CHARACTER": label, "GROUPVALUE": label_index}
    x_min, y_min, z_min = min(x_coords), min(y_coords), min(z_coords)
    for i, lm in enumerate(hand_landmarks):
        name = HAND_LANDMARK_NAMES[i] if i < len(HAND_LANDMARK_NAMES) else f"LM_{i}"
        row[f"{name}_x"] = lm.x - x_min
        row[f"{name}_y"] = lm.y - y_min
        row[f"{name}_z"] = lm.z - z_min
    return row


def main():
    cap = cv2.VideoCapture(0)
    base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )
    hand_detector = vision.HandLandmarker.create_from_options(options)

    all_rows = []
    print("Press 's' to start each label, 'q' to quit.")

    try:
        for label_index, label in enumerate(LABELS):
            collected = 0
            print(f"Ready for label {label}. Press 's' to start collecting.")
            while True:
                ret, frame = cap.read()
                if not ret:
                    continue
                height, width, _ = frame.shape
                cv2.putText(
                    frame,
                    f"Label {label} | Collected: {collected}/{SAMPLES_PER_LABEL}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (255, 255, 255),
                    2,
                )
                cv2.imshow("collect", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("s"):
                    break
                if key == ord("q"):
                    return

            while collected < SAMPLES_PER_LABEL:
                ret, frame = cap.read()
                if not ret:
                    continue
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mediapipe.Image(image_format=mediapipe.ImageFormat.SRGB, data=frame_rgb)
                result = hand_detector.detect_for_video(mp_image, int(time.time() * 1000))

                if result.hand_landmarks:
                    hand_landmarks = result.hand_landmarks[0]
                    row = build_landmark_row(hand_landmarks, label, label_index)
                    all_rows.append(row)
                    collected += 1

                cv2.putText(
                    frame,
                    f"Label {label} | Collected: {collected}/{SAMPLES_PER_LABEL}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (255, 255, 255),
                    2,
                )
                cv2.imshow("collect", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    return

    finally:
        cap.release()
        cv2.destroyAllWindows()

    df = pd.DataFrame(all_rows)
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df.to_excel(OUTPUT_PATH, index=False)
    print(f"Saved {len(all_rows)} samples to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
