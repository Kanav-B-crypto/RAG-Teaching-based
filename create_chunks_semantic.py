"""
create_chunks_semantic.py — Chunking stage (topic-aware).

Merges Whisper segments into chunks that each stay on one sub-topic, while
keeping timestamps intact so every answer can cite the exact moment in the
video. Segments are never split, only grouped, and a chunk never spans two
videos.

Where a chunk ends is chosen by meaning, within size limits:

  1. Embed every segment of a video.
  2. For each gap between two segments, measure how similar the text
     before the gap is to the text after it (smoothed over WINDOW segments,
     because a single spoken segment is too noisy to judge on its own).
  3. A gap is a topic shift if it is among the least similar gaps in that
     video AND is the lowest point of its local dip.
  4. A chunk closes at a topic shift, but only once it has MIN_WORDS, and
     it is force-closed before it would pass MAX_WORDS.

The model is only used here to decide where to cut; those vectors are
thrown away. embed.py embeds the finished chunks separately.

Because chunks are built from whole segments, start/end timestamps carry
through exactly, and a topic-shift cut means the chunk's start time points
at where the new sub-topic actually begins.

Overlap is only added on forced (size) cuts. At a real topic shift,
carrying the previous segment over would put off-topic text into the new
chunk, which is the opposite of what we want.

Videos are processed in course order. `day` is the authoritative ordering
field (see loader.py); `video_number` comes from the filename prefix and is
carried through as an identifier.

(This replaced an earlier length-based version that grouped segments into
fixed ~300-word chunks. On the same transcripts the two disagreed on 256 of
296 chunks, and the length-based chunks ran up to 426 words, past what a
512-token embedding model can read.)

Input :  transcripts/*.json  (via loader.py)
Output:  chunks/chunks_semantic.json

Needs:  pip install sentence-transformers
Run:    python create_chunks_semantic.py
"""

import json
from pathlib import Path

import numpy as np
from langchain_core.documents import Document

from loader import load_documents

OUT_DIR = Path("chunks")
OUT_FILE = OUT_DIR / "chunks_semantic.json"

# The one place the model is named. embed.py and retrieve.py import it from
# here, so chunking, chunk embeddings and query embeddings always agree on
# what "similar" means.
MODEL_NAME = "BAAI/bge-small-en-v1.5"

MIN_WORDS = 150         # never close a chunk smaller than this
MAX_WORDS = 380         # never let a chunk grow past this (~500 tokens)
WINDOW = 2              # segments on each side of a gap used for similarity
BREAK_PERCENTILE = 25   # gaps in the lowest 25% similarity of a video count
                        # as topic shifts (relative, so no magic threshold)


def group_by_video(docs):
    """Split the flat document list into one list per video, in course order.

    Keyed on video_id (the only truly unique field) and ordered by day, the
    authoritative course-order field.

    Chunks must never span two videos - a chunk mixing Day 24 and Day 25
    would have a start time from one video and an end time from another,
    making its citation meaningless.
    """
    videos = {}
    for d in docs:
        videos.setdefault(d.metadata["video_id"], []).append(d)

    for vid in videos:
        videos[vid].sort(key=lambda d: d.metadata["start"])

    return sorted(videos.values(), key=lambda segs: segs[0].metadata["day"])


def build_chunk(segments):
    """Turn a group of segments into a single Document."""
    first, last = segments[0], segments[-1]

    return Document(
        page_content=" ".join(s.page_content for s in segments),
        metadata={
            "day": first.metadata["day"],                    # authoritative order
            "video_number": first.metadata["video_number"],  # filename prefix
            "title": first.metadata["title"],
            "video_id": first.metadata["video_id"],
            "start": first.metadata["start"],
            "end": last.metadata["end"],
            "n_segments": len(segments),
        },
    )


def save(chunks, path=OUT_FILE):
    path = Path(path)
    path.parent.mkdir(exist_ok=True)
    payload = [
        {"page_content": c.page_content, "metadata": c.metadata}
        for c in chunks
    ]
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_chunks(path=OUT_FILE):
    """Read chunks back as Documents - used by the embedding stage."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Document(**d) for d in data]


def n_words(seg):
    return len(seg.page_content.split())


def gap_similarities(segments, model, window=WINDOW):
    """sims[i] = similarity across the gap between segments i and i+1."""
    texts = [s.page_content for s in segments]
    emb = np.asarray(model.encode(texts, normalize_embeddings=True,
                                  batch_size=64))
    sims = []
    for i in range(len(segments) - 1):
        left = emb[max(0, i - window + 1): i + 1].mean(axis=0)
        right = emb[i + 1: i + 1 + window].mean(axis=0)
        sims.append(float(left @ right /
                          (np.linalg.norm(left) * np.linalg.norm(right))))
    return sims


def merge_semantic(segments, sims, min_words=MIN_WORDS, max_words=MAX_WORDS,
                   percentile=BREAK_PERCENTILE):
    """Group segments into topic-coherent chunks.

    Returns (groups, reasons): groups is a list of segment lists, reasons
    says why each group was closed ("topic", "size" or "end").
    """
    if len(segments) < 2:
        return [list(segments)], ["end"]

    threshold = np.percentile(sims, percentile)

    # Smoothing spreads one topic shift over neighbouring gaps (they all
    # dip), so only cut at the bottom of a dip, not on its slope.
    def is_shift(i):
        left = sims[i - 1] if i > 0 else np.inf
        right = sims[i + 1] if i + 1 < len(sims) else np.inf
        return sims[i] <= threshold and sims[i] <= left and sims[i] <= right

    groups, reasons = [], []
    buffer, words = [], 0

    for i, seg in enumerate(segments):
        w = n_words(seg)

        # size cut: adding this segment would overflow, so close first and
        # carry the last segment over (no topic boundary here, so overlap
        # helps an explanation that got cut mid-way)
        if buffer and words + w > max_words:
            groups.append(buffer)
            reasons.append("size")
            buffer = [buffer[-1]]
            words = n_words(buffer[0])

        buffer.append(seg)
        words += w

        is_last = i == len(segments) - 1
        if not is_last and words >= min_words and is_shift(i):
            groups.append(buffer)       # topic cut: no overlap
            reasons.append("topic")
            buffer, words = [], 0

    if buffer:
        tail = buffer
        # the tail may begin with the overlap segment of the previous group
        if groups and tail[0] is groups[-1][-1]:
            tail = tail[1:]
        tail_words = sum(n_words(s) for s in tail)
        prev_words = sum(n_words(s) for s in groups[-1]) if groups else 0

        if groups and tail_words < min_words and \
                prev_words + tail_words <= max_words:
            groups[-1] = groups[-1] + tail      # too small alone: fold in
        elif tail:
            groups.append(buffer)
            reasons.append("end")

    return groups, reasons


def chunk_all_semantic(model):
    chunks, all_reasons, cuts = [], [], []
    for video_segments in group_by_video(load_documents()):
        sims = gap_similarities(video_segments, model)
        groups, reasons = merge_semantic(video_segments, sims)
        for g, r in zip(groups, reasons):
            chunks.append(build_chunk(g))
            all_reasons.append(r)
        # remember topic cuts so they can be eyeballed
        for a, b, r in zip(groups, groups[1:], reasons):
            if r == "topic":
                cuts.append((a[-1], b[0]))
    return chunks, all_reasons, cuts


if __name__ == "__main__":
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME)
    chunks, reasons, cuts = chunk_all_semantic(model)
    save(chunks, OUT_FILE)

    words = [len(c.page_content.split()) for c in chunks]
    spans = [c.metadata["end"] - c.metadata["start"] for c in chunks]

    print(f"Chunks created : {len(chunks)}")
    print(f"Saved to       : {OUT_FILE}")
    print(f"Closed by      : topic {reasons.count('topic')}   "
          f"size {reasons.count('size')}   end {reasons.count('end')}")
    print()
    print("Per chunk:")
    print(f"  words     min {min(words):>4}  "
          f"avg {sum(words) // len(words):>4}  max {max(words):>4}")
    print(f"  seconds   min {min(spans):>6.1f}  "
          f"avg {sum(spans) / len(spans):>6.1f}  max {max(spans):>6.1f}")
    print()

    # The real check: read a few topic cuts and ask "did the topic change?"
    print("--- sample topic cuts (end of one chunk | start of next) ---")
    step = max(1, len(cuts) // 8)
    for before, after in cuts[::step][:8]:
        m = after.metadata
        print(f"Day {m['day']}  @ {m['start']:.0f}s")
        print(f"  ... {before.page_content[-120:]}")
        print(f"  >>> {after.page_content[:120]} ...")
        print()