import os, sys, time, json
from pathlib import Path

sp = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
dll_dirs = [str(sp / "cublas" / "bin"), str(sp / "cudnn" / "bin")]
dll_dirs = [d for d in dll_dirs if os.path.isdir(d)]
print("CUDA DLL dirs:", dll_dirs)
os.environ["PATH"] = os.pathsep.join(dll_dirs) + os.pathsep + os.environ["PATH"]
for d in dll_dirs:
    os.add_dll_directory(d)

from faster_whisper import WhisperModel, BatchedInferencePipeline

AUDIO_DIR = Path("audios")
OUT_DIR = Path("transcripts")
OUT_DIR.mkdir(exist_ok=True)

print("Loading model...")
model = WhisperModel("large-v2", device="cuda", compute_type="int8_float16")
batched = BatchedInferencePipeline(model=model)
print("Model loaded.\n")

for f in sorted(AUDIO_DIR.glob("*.mp3")):
    out = OUT_DIR / f"{f.stem}.json"
    if out.exists():
        print(f"SKIP  {f.name}")
        continue

    print(f"START {f.name}")
    t = time.time()
    segments, info = batched.transcribe(
        str(f), batch_size=4, language="en", vad_filter=True
    )

    number, rest = f.stem.split("-", 1)
    title, video_id = rest.rsplit("__", 1)

    segs = [{"start": round(s.start, 2),
             "end": round(s.end, 2),
             "text": s.text.strip()} for s in segments]

    data = {
        "number": int(number),
        "title": title.replace("-", " "),
        "video_id": video_id,
        "duration": info.duration,
        "segments": segs,
    }
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)

    print(f"DONE  {f.name} — {len(segs)} segments in {time.time()-t:.0f}s\n")

print("All files processed.")