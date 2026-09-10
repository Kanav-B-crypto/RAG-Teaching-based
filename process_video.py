# Converts the videos to mp3
import os
import re
import subprocess

NAME_RE = re.compile(r"^(\d+)\. (.*) \[([A-Za-z0-9_-]{11})\]\.mp4$")

for file in os.listdir("videos"):
    number, title, video_id = NAME_RE.match(file).groups()
    name = re.sub(r"[^a-z0-9]+", "-", title.split("｜")[0].lower()).strip("-")
    out = f"audios/{number.zfill(2)}-{name}__{video_id}.mp3"
    print(out)
    if not os.path.exists(out):
        subprocess.run(["ffmpeg", "-i", f"videos/{file}",
                        "-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k", out])
