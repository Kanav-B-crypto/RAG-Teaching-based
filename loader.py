"""
loader.py — Document loading stage.

Reads the transcript JSON files produced by stt.py and turns them into
LangChain Document objects (page_content + metadata).

One Document per Whisper segment. Merging segments into larger chunks
happens later, in create_chunks.py.

NOTE ON ORDERING
    `video_number` comes from the filename prefix and now matches course
    order. `day` is still the authoritative ordering field - sort and group
    by `day`, never by `video_number` or by filename. The two agreeing is a
    convenience, not something downstream code should rely on.

Import it:      from loader import load_documents
Inspect it:     python loader.py
"""

import json
import re
from pathlib import Path

from langchain_core.documents import Document

TRANSCRIPT_DIR = Path("transcripts")

# The course starts at day 23, so day = number + 22 throughout. The mapping is
# kept explicit anyway because the day for each video was established by
# evidence, not arithmetic: "Day NN" tags still present on five of the original
# mp4 filenames (numbers 1, 2, 5, 7, 12) plus the "in the last video we studied
# X" references in the transcripts themselves. Keep the justification comments
# glued to their video if the numbering ever moves again.
DAY_BY_NUMBER = {
    1: 23,   # What is Feature Engineering       (filename tag + "today is day 23")
    2: 24,   # Feature Scaling - Standardization (filename tag)
    3: 25,   # Feature Scaling - Normalization   ("last video we saw standardization")
    4: 26,   # Encoding Categorical Data         ("I'll divide this into two videos")
    5: 27,   # One Hot Encoding                  (filename tag)
    6: 28,   # Column Transformer                ("I told you in the last video")
    7: 29,   # Machine Learning Pipelines        (filename tag)
    8: 30,   # Function Transformer              (tail: "next video ... Power Transformer")
    9: 31,   # Power Transformer                 ("function transformer which we did yesterday")
    10: 32,  # Binning and Binarization          (only slot left between 31 and 33)
    11: 33,  # Handling Mixed Variables          ("next video ... dates and time")
    12: 34,  # Handling Date and Time            (filename tag)
    13: 35,  # Handling Missing Data - CCA       ("from today we start ... next 5 videos")
    14: 36,  # Numerical Data / Simple Imputer   ("last video ... complete case analysis")
    15: 37,  # Handling Missing Categorical      ("last video ... impute numerical data")
    16: 38,  # Missing Indicator                 ("we have read 3 videos so far")
    17: 39,  # KNN Imputer                       ("first multivariate technique")
    18: 40,  # MICE / Iterative Imputer          ("last video we started ... KNN imputer")
    19: 41,  # What are Outliers                 ("next 3-4 videos ... outliers")
    20: 42,  # Z-score Method                    ("last video ... Introduction to Outliers")
    21: 43,  # IQR Method                        ("today we will learn second technique")
    22: 44,  # Percentile / Winsorization        ("we will see the last technique")
}


def remove_repeats(text):
    """Whisper sometimes gets stuck and writes the same word again and again
    ("20-30, 20-30, 20-30, ..."). Keep one copy when a word repeats 5+ times."""
    return re.sub(r"(\S+)(?:\s+\1){4,}", r"\1", text)


def load_documents(folder=TRANSCRIPT_DIR):
    """Return a list of Documents, one per transcript segment.

    Documents come back sorted by (day, start) - i.e. course order.
    """
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"No such folder: {folder.resolve()}")

    docs = []
    seen_numbers = {}

    for f in sorted(folder.glob("*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        number = data["number"]

        # stt.py derives `number` from the filename prefix, so the two drift
        # apart if a transcript is renamed after it was written. That drift is
        # silent and mislabels days, so catch it here.
        prefix = int(f.stem.split("-", 1)[0])
        if number != prefix:
            raise ValueError(
                f"{f.name}: number field is {number} but filename prefix is "
                f"{prefix}. Re-run stt.py for this file, or fix the field."
            )

        if number not in DAY_BY_NUMBER:
            raise KeyError(
                f"{f.name}: video_number {number} has no entry in "
                f"DAY_BY_NUMBER"
            )
        if number in seen_numbers:
            raise ValueError(
                f"{f.name}: video_number {number} already used by "
                f"{seen_numbers[number]}"
            )
        seen_numbers[number] = f.name

        for i, seg in enumerate(data["segments"]):
            text = remove_repeats(seg["text"].strip())
            if not text:          # whisper sometimes emits empty segments
                continue

            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "video_number": number,
                        "day": DAY_BY_NUMBER[number],
                        "title": data["title"],
                        "video_id": data["video_id"],
                        "start": seg["start"],
                        "end": seg["end"],
                        "segment_index": i,
                    },
                )
            )

    missing = sorted(set(DAY_BY_NUMBER) - set(seen_numbers))
    if missing:
        raise ValueError(
            f"No transcript found for video_number(s): {missing}. "
            f"Read {len(seen_numbers)} of {len(DAY_BY_NUMBER)} files."
        )

    docs.sort(key=lambda d: (d.metadata["day"], d.metadata["start"]))
    return docs


def youtube_link(metadata):
    """Build a timestamped YouTube URL from a Document's metadata.

    Not stored in metadata itself — it is derivable, and every field you
    store is duplicated across every chunk in the vector database.
    """
    return (
        f"https://www.youtube.com/watch?v={metadata['video_id']}"
        f"&t={int(metadata['start'])}s"
    )


if __name__ == "__main__":
    docs = load_documents()

    n_files = len(list(TRANSCRIPT_DIR.glob("*.json")))
    word_counts = [len(d.page_content.split()) for d in docs]
    durations = [d.metadata["end"] - d.metadata["start"] for d in docs]

    print(f"Transcripts read : {n_files}")
    print(f"Documents created: {len(docs)}")
    print(f"Total words      : {sum(word_counts):,}")
    print()
    print("Per document:")
    print(f"  words     min {min(word_counts):>4}  "
          f"avg {sum(word_counts) // len(word_counts):>4}  "
          f"max {max(word_counts):>4}")
    print(f"  seconds   min {min(durations):>6.1f}  "
          f"avg {sum(durations) / len(durations):>6.1f}  "
          f"max {max(durations):>6.1f}")
    print()

    print("--- course order (day / number / title) ---")
    seen = set()
    for d in docs:
        m = d.metadata
        if m["video_id"] in seen:
            continue
        seen.add(m["video_id"])
        print(f"  day {m['day']:>2}   number {m['video_number']:>2}   "
              f"{m['title']}")
    print()

    d = docs[0]
    print("--- first document ---")
    print("page_content:", d.page_content, "...")
    print("metadata    :", d.metadata)
    print("link        :", youtube_link(d.metadata))