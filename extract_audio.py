
from pathlib import Path
import subprocess
import time

# Dataset location
video_dir = Path.home() / "Documents/visual"
audio_dir = Path("data/audio")

extensions = {".mp4", ".mov", ".avi", ".mkv"}

if not video_dir.is_dir():
    raise FileNotFoundError(video_dir)

# Find all video files
videos = sorted(
    p for p in video_dir.rglob("*")
    if p.is_file()
    and p.suffix.lower() in extensions
)

success = 0
failed = 0
skipped = 0

start_time = time.time()

print(f"Total videos found: {len(videos)}")

for number, video in enumerate(videos, 1):

    relative = video.relative_to(video_dir)
    output = audio_dir / relative.with_suffix(".wav")

    output.parent.mkdir(parents=True, exist_ok=True)

    if output.exists():
        skipped += 1
        continue

    print(f"[{number}/{len(videos)}] {video.name}")

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-n",
        "-i", str(video),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(output)
    ]

    try:
        subprocess.run(command, check=True)
        success += 1
        print("Success")

    except subprocess.CalledProcessError:
        failed += 1

        if output.exists():
            output.unlink()

        print(f"Failed: {video.name}")

elapsed = time.time() - start_time

print("\n===== EXTRACTION SUMMARY =====")
print(f"Total videos : {len(videos)}")
print(f"Successful   : {success}")
print(f"Skipped      : {skipped}")
print(f"Failed       : {failed}")
print(f"Total time   : {elapsed:.2f} seconds")
