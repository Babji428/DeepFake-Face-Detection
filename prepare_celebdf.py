from pathlib import Path
import cv2

# Your actual folders
REAL_VID_DIRS = [Path("data/raw/Celeb-real"), Path("data/raw/YouTube-real")]
FAKE_VID_DIR = Path("data/raw/Celeb-synthesis")

OUT_TRAIN_REAL = Path("data/train/real")
OUT_TRAIN_FAKE = Path("data/train/fake")
OUT_VAL_REAL = Path("data/val/real")
OUT_VAL_FAKE = Path("data/val/fake")

for p in [OUT_TRAIN_REAL, OUT_TRAIN_FAKE, OUT_VAL_REAL, OUT_VAL_FAKE]:
    p.mkdir(parents=True, exist_ok=True)

def collect_videos(dirs, pattern="*.mp4"):
    vids = []
    for d in dirs:
        vids.extend(d.rglob(pattern))
    return vids

def extract_frames(video_list, out_dir, max_videos=50, frames_per_video=3):
    video_list = list(video_list)[:max_videos]
    print(f"Processing {len(video_list)} videos into {out_dir}...")
    for vid in video_list:
        cap = cv2.VideoCapture(str(vid))
        frame_id = 0
        while cap.isOpened() and frame_id < frames_per_video:
            ret, frame = cap.read()
            if not ret:
                break
            out_path = out_dir / f"{vid.stem}_f{frame_id}.jpg"
            cv2.imwrite(str(out_path), frame)
            frame_id += 1
        cap.release()

real_videos = sorted(collect_videos(REAL_VID_DIRS))
fake_videos = sorted(FAKE_VID_DIR.rglob("*.mp4"))

# Split: first 40 real/fake videos → train, next 10 → val
extract_frames(real_videos[:40], OUT_TRAIN_REAL)
extract_frames(real_videos[40:50], OUT_VAL_REAL)
extract_frames(fake_videos[:40], OUT_TRAIN_FAKE)
extract_frames(fake_videos[40:50], OUT_VAL_FAKE)

print("✅ Frame extraction done!")
