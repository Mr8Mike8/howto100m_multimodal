"""
Извлечение 8 кадров для каждого клипа из отрезка [start, end] видео.
Результат: data/frames/clip_<row_index>.npy  (форма (8, 224, 224, 3))
"""

import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

IN_PATH = "data/subset_clips_clean.csv"
VIDEO_DIR = "data/videos"
FRAMES_DIR = "data/frames"
NUM_FRAMES = 8

os.makedirs(FRAMES_DIR, exist_ok=True)

df = pd.read_csv(IN_PATH)
print(f"Клипов для обработки: {len(df)}")

def extract_frames_from_segment(video_path, start_sec, end_sec, num_frames=NUM_FRAMES):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or total <= 0:
        cap.release()
        return None

    start_frame = int(max(0, start_sec * fps))
    end_frame = int(min(total - 1, end_sec * fps))

    # Если отрезок слишком короткий — берём всё видео
    if end_frame - start_frame < num_frames:
        start_frame, end_frame = 0, total - 1

    indices = np.linspace(start_frame, end_frame, num_frames, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.resize(frame, (224, 224))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()

    if len(frames) == num_frames:
        return np.stack(frames)
    return None


ok, fail = 0, 0
for idx, row in tqdm(df.iterrows(), total=len(df), desc="Кадры"):
    out_path = os.path.join(FRAMES_DIR, f"clip_{idx}.npy")
    if os.path.exists(out_path):
        ok += 1
        continue

    video_path = os.path.join(VIDEO_DIR, f"{row['video_id']}.mp4")
    if not os.path.exists(video_path):
        fail += 1
        continue

    frames = extract_frames_from_segment(
        video_path, float(row["start"]), float(row["end"])
    )
    if frames is not None:
        np.save(out_path, frames)
        ok += 1
    else:
        fail += 1

print(f"\nУспешно: {ok}, Не удалось: {fail}")