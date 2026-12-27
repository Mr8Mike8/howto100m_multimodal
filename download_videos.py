"""
Скачивание видео с YouTube для отобранных video_id + нормализация имён.
Результат: data/videos/<video_id>.mp4
"""

import os
import re
import subprocess
import pandas as pd
from tqdm import tqdm

IN_PATH = "data/subset_clips.csv"
VIDEO_DIR = "data/videos"

os.makedirs(VIDEO_DIR, exist_ok=True)

df = pd.read_csv(IN_PATH)
unique_videos = df["video_id"].unique()
print(f"Уникальных видео для скачивания: {len(unique_videos)}")


def normalize_video_names():
    """Удаляет .m4a и переименовывает <id>.fNNN.mp4 -> <id>.mp4."""
    changed = 0
    for fname in os.listdir(VIDEO_DIR):
        path = os.path.join(VIDEO_DIR, fname)

        if fname.endswith(".m4a"):
            os.remove(path)
            changed += 1
            continue

        if fname.endswith(".mp4"):
            m = re.match(r"^([A-Za-z0-9_-]{11})\.f\d+\.mp4$", fname)
            if m:
                vid = m.group(1)
                new_name = f"{vid}.mp4"
                new_path = os.path.join(VIDEO_DIR, new_name)
                if not os.path.exists(new_path):
                    os.rename(path, new_path)
                else:
                    os.remove(path)
                changed += 1
    print(f"Нормализовано файлов: {changed}")


# ВАЖНО: нормализуем до цикла, чтобы не перекачивать уже скачанное
normalize_video_names()

success = 0
fail = 0
failed_ids = []

for vid in tqdm(unique_videos, desc="Скачивание"):
    out_path = os.path.join(VIDEO_DIR, f"{vid}.mp4")

    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        success += 1
        continue

    cmd = [
        "yt-dlp",
        "--no-warnings",
        "--no-playlist",
        "--retries", "1",
        "--socket-timeout", "15",
        "-f", "bestvideo[height<=360][ext=mp4]+bestaudio[ext=m4a]/best[height<=360]",
        "--merge-output-format", "mp4",
        "-o", os.path.join(VIDEO_DIR, "%(id)s.%(ext)s"),
        f"https://www.youtube.com/watch?v={vid}",
    ]

    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=25)
        success += 1
    except Exception:
        fail += 1
        failed_ids.append(vid)

print(f"\nУспешно: {success}")
print(f"Не удалось: {fail}")
if failed_ids:
    print("Неудачные video_id (первые 10):", failed_ids[:10])
    pd.DataFrame({"video_id": failed_ids}).to_csv("data/failed_videos.csv", index=False)

# Повторная нормализация для новых файлов
normalize_video_names()