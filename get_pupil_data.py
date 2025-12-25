# pupil_data_collection_opencv_english_alphabet.py
# Collects pupil crops using OpenCV Haar cascades + contour detection
# Labels are now standard English letters A-Z + space / backspace

import cv2
import numpy as np
import os
import time

# ────────────────────────────────────────────────
# Configuration
# ────────────────────────────────────────────────

DATA_ROOT = r"E:\Pupil-AI\pupil_dataset_english_alphabet"

# English alphabet + two commands
LABELS = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
    'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
    'U', 'V', 'W', 'X', 'Y', 'Z',
    'space', 'backspace'
]

SECONDS_PER_LABEL = 5.0
PAUSE_BETWEEN     = 1.5
CROP_SIZE         = (80, 80)

FACE_CASCADE  = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
EYE_CASCADE   = cv2.data.haarcascades + "haarcascade_eye.xml"

# ────────────────────────────────────────────────
# Create directories
# ────────────────────────────────────────────────

os.makedirs(DATA_ROOT, exist_ok=True)
for label in LABELS:
    os.makedirs(os.path.join(DATA_ROOT, label), exist_ok=True)

# ────────────────────────────────────────────────
# Load Haar classifiers
# ────────────────────────────────────────────────

face_cascade = cv2.CascadeClassifier(FACE_CASCADE)
eye_cascade  = cv2.CascadeClassifier(EYE_CASCADE)

if face_cascade.empty() or eye_cascade.empty():
    print("Error: Could not load Haar cascade files.")
    print("Please verify your OpenCV installation.")
    exit()

# ────────────────────────────────────────────────
# Simple text drawing function
# ────────────────────────────────────────────────

def draw_text(frame, text, position=(60, 100), scale=2.0, color=(0, 255, 120)):
    cv2.putText(frame, text, position,
                cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness=3)
    return frame

# ────────────────────────────────────────────────
# Extract pupil crop from eye region
# ────────────────────────────────────────────────

def extract_pupil(eye_region):
    if eye_region.size == 0:
        return None

    gray = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    # Invert threshold → dark pupil becomes white
    _, thresh = cv2.threshold(blur, 45, 255, cv2.THRESH_BINARY_INV)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    best_cnt = max(contours, key=cv2.contourArea)
    if cv2.contourArea(best_cnt) < 30:
        return None

    M = cv2.moments(best_cnt)
    if M["m00"] == 0:
        return None

    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])

    half = CROP_SIZE[0] // 2
    x1 = max(0, cx - half)
    y1 = max(0, cy - half)
    x2 = min(eye_region.shape[1], cx + half)
    y2 = min(eye_region.shape[0], cy + half)

    crop = eye_region[y1:y2, x1:x2]
    if crop.shape[0] < 20 or crop.shape[1] < 20:
        return None

    return cv2.resize(crop, CROP_SIZE)

# ────────────────────────────────────────────────
# Main collection loop
# ────────────────────────────────────────────────

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Cannot open camera. Try changing camera index to 1 or closing other applications using the camera.")
    exit()

print("Starting data collection... Press 'q' to quit\n")

global_index = 0
total_saved  = 0

for label in LABELS:
    display_text = f"Think of: {label}"
    print(f"→  {display_text}")

    start_time = time.time()
    saved_this_label = 0

    while time.time() - start_time < SECONDS_PER_LABEL:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        pupil_crop = None

        for (fx, fy, fw, fh) in faces:
            face_roi = frame[fy:fy+fh, fx:fx+fw]
            eyes = eye_cascade.detectMultiScale(
                cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY),
                scaleFactor=1.1,
                minNeighbors=3,
                minSize=(30, 30)
            )

            for (ex, ey, ew, eh) in eyes:
                eye_roi = face_roi[ey:ey+eh, ex:ex+ew]
                pupil_crop = extract_pupil(eye_roi)
                if pupil_crop is not None:
                    break
            if pupil_crop is not None:
                break

        # Display instructions
        display = frame.copy()
        display = draw_text(display, display_text, (60, 100), scale=2.0)
        remaining = max(0, int(SECONDS_PER_LABEL - (time.time() - start_time)))
        cv2.putText(display, f"Remaining: {remaining} s", (60, 220),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 220, 255), 3)

        cv2.imshow("Data Collection - press q to quit", display)

        # Save with verification
        if pupil_crop is not None:
            save_path = os.path.join(DATA_ROOT, label, f"{global_index:06d}.jpg")
            os.makedirs(os.path.dirname(save_path), exist_ok=True)

            success = cv2.imwrite(save_path, pupil_crop)

            if success:
                saved_this_label += 1
                global_index += 1
                total_saved += 1
                # print(f"Saved: {os.path.basename(save_path)}")   # uncomment for detailed logging
            else:
                print(f"Save FAILED → {save_path}")
                print(f"   Crop shape: {pupil_crop.shape}")

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    print(f"   → Saved {saved_this_label} images for '{label}'\n")
    time.sleep(PAUSE_BETWEEN)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("\n" + "═" * 60)
print("Collection finished")
print(f"Total images actually saved: {total_saved}")
print(f"Root folder: {DATA_ROOT}")
print("═" * 60)