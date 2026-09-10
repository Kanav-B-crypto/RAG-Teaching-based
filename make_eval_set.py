"""
make_eval_set.py — Draft an evaluation set from the chunks.

For each video it picks a few chunks, asks the LLM to write the question a
student would ask that the chunk answers, and records WHERE the answer is
(day + time range). That location is the ground truth evaluate.py checks
retrieval against.

The output is a DRAFT. Open eval/eval_set.json and review it:
  - delete questions that are vague, wrong, or answerable from many videos
  - fix awkward wording
  - add ~10 questions of your own (see the format below)

Generated questions tend to reuse the chunk's words, which makes them
easier to retrieve than real student questions. Your own questions keep the
scores honest.

Item format (write your own ones the same way, "source": "manual"):
  {"id": "m01", "question": "...", "day": 36,
   "start": "4:10", "end": "5:30", "source": "manual"}
  Times can be "m:ss" or seconds. The title field is optional.

Refuses to overwrite an existing eval set, so your review is never lost.
Use --force to regenerate from scratch.

Needs:  a .env with GROQ_API_KEY (same as answer.py)
Run:    python make_eval_set.py
"""

import json
import random
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq, RateLimitError

from answer import LLM_MODEL
from create_chunks_semantic import load_chunks
from retrieve import mmss

load_dotenv()

EVAL_DIR = Path("eval")
EVAL_FILE = EVAL_DIR / "eval_set.json"

PER_VIDEO = 2           # questions per video -> ~44 for 22 videos
MIN_WORDS = 120         # skip small leftover chunks
SEED = 42               # same seed -> same chunks picked

# Rotated across questions so the set isn't all "what is X?"
STYLES = [
    'a "what is / what does ... mean" question',
    'a "why" question',
    'a "when should I use ..." or "which method should I choose" question',
    'a "how do I do this" or "how does it work" question',
    'a question about a problem or disadvantage of a technique',
]

PROMPT = """Below is an excerpt from a lecture transcript of the "100 Days of \
Machine Learning" course (feature engineering section).

Write ONE question that a student of this course might ask, which this \
excerpt answers well. Make it {style}.

Rules:
- Use your own words, the way a student would type it. Do not copy \
distinctive phrases from the excerpt.
- Be specific enough that this excerpt is clearly a good place to answer it.
- Do not mention "the excerpt", "the video" or "the lecture".
- If the excerpt is only greetings, channel promotion, or filler with no \
teachable content, reply with just: SKIP

Reply in exactly this format:
QUESTION: <the question>

Excerpt:
{text}"""


def ask_llm(client, text, style, retries=5):
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(
                model=LLM_MODEL,
                messages=[{"role": "user",
                           "content": PROMPT.format(style=style, text=text)}],
                temperature=0.7,
                max_completion_tokens=800,
                reasoning_effort="low",
                include_reasoning=False,
            )
            return (r.choices[0].message.content or "").strip()
        except RateLimitError:
            wait = 15 * (attempt + 1)
            print(f"  rate limited, waiting {wait}s ...")
            time.sleep(wait)
    raise RuntimeError("Still rate limited after several retries - "
                       "try again in a few minutes.")


def parse_question(reply):
    """Return the question, or None if the model skipped the chunk."""
    for line in reply.splitlines():
        line = line.strip()
        if line.upper().startswith("QUESTION:"):
            q = line.split(":", 1)[1].strip()
            return q or None
    return None                         # SKIP, or an unexpected reply


def pick_candidates(chunks, rng):
    """Chunks per video in a random (seeded) order, skipping each video's
    first chunk (usually the intro) and small leftover chunks."""
    by_day = {}
    for c in chunks:
        by_day.setdefault(c.metadata["day"], []).append(c)

    for day in sorted(by_day):
        vid_chunks = sorted(by_day[day], key=lambda c: c.metadata["start"])
        usable = [c for c in vid_chunks[1:]
                  if len(c.page_content.split()) >= MIN_WORDS]
        rng.shuffle(usable)
        yield day, usable


def build(client, chunks, per_video=PER_VIDEO, seed=SEED, pause=1.0):
    rng = random.Random(seed)
    items, style_i = [], 0

    for day, candidates in pick_candidates(chunks, rng):
        got = 0
        for c in candidates:
            if got == per_video:
                break
            m = c.metadata
            reply = ask_llm(client, c.page_content,
                            STYLES[style_i % len(STYLES)])
            time.sleep(pause)           # stay under the free-tier limits
            q = parse_question(reply)
            if not q:
                print(f"  Day {day} {mmss(m['start'])}: skipped (no content)")
                continue
            style_i += 1
            got += 1
            items.append({
                "id": f"g{len(items) + 1:02d}",
                "question": q,
                "day": m["day"],
                "title": m["title"],
                "start": mmss(m["start"]),
                "end": mmss(m["end"]),
                "source": "generated",
            })
            print(f"  Day {day} {mmss(m['start'])}-{mmss(m['end'])}: {q}")
        if got < per_video:
            print(f"  Day {day}: only {got} usable chunk(s)")
    return items


if __name__ == "__main__":
    if EVAL_FILE.exists() and "--force" not in sys.argv:
        print(f"{EVAL_FILE} already exists - not overwriting your review.")
        print("Delete it or run with --force to regenerate.")
        sys.exit(1)

    chunks = load_chunks()
    print(f"Drafting ~{PER_VIDEO} questions per video with {LLM_MODEL}\n")
    items = build(Groq(), chunks)

    EVAL_DIR.mkdir(exist_ok=True)
    EVAL_FILE.write_text(json.dumps(items, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    print(f"\nSaved {len(items)} questions to {EVAL_FILE}")
    print("Next: review the file, add your own questions, then run "
          "python evaluate.py")