"""
Needs:  pip install groq python-dotenv
Run:    python answer.py
"""

import re

from dotenv import load_dotenv
from groq import Groq

from retrieve import Retriever, mmss

load_dotenv()           # puts GROQ_API_KEY from .env into the environment

LLM_MODEL = "openai/gpt-oss-120b"
TOP_K = 5
TEMPERATURE = 0.5
MAX_TOKENS = 1500       # includes the model's hidden reasoning tokens

NOT_COVERED = ("This isn't covered in the lectures I have "
               "(Days 23-44 of 100 Days of ML).")

SYSTEM_PROMPT = f"""You are a teaching assistant for the "100 Days of Machine \
Learning" YouTube course. You can only see transcript excerpts from the \
feature engineering section (Days 23-44).

Rules:
- Always answer in English.
- Answer ONLY from the excerpts provided. Do not add facts from your own \
knowledge.
- If the excerpts don't contain the answer, reply exactly: "{NOT_COVERED}"
- After each claim, cite the excerpt it came from using plain square \
brackets, like [1] or [2][4]. Do not use any other citation style.
- The excerpts are auto-transcribed from spoken lectures, so expect filler \
words and some transcription errors. Read them for meaning.
- Explain simply, like a good teacher: short paragraphs, bullet points when \
listing steps or options. Keep it under 250 words unless the question needs \
more."""


def format_context(results):
    """Number the chunks so the model can cite them as [1], [2], ..."""
    parts = []
    for i, r in enumerate(results, 1):
        m = r["metadata"]
        parts.append(
            f"[{i}] Day {m['day']} - {m['title']} "
            f"({mmss(m['start'])}-{mmss(m['end'])})\n{r['text']}"
        )
    return "\n\n".join(parts)


def build_messages(question, results):
    user = (f"Transcript excerpts:\n\n{format_context(results)}\n\n"
            f"Question: {question}")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def generate(client, question, results, stream=True):
    """Call the LLM. Returns the answer text, or a generator of text pieces
    when stream=True (used by the Streamlit app to type the answer out)."""
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=build_messages(question, results),
        temperature=TEMPERATURE,
        max_completion_tokens=MAX_TOKENS,
        reasoning_effort="low",      # gpt-oss: think briefly, answer fast
        include_reasoning=False,     # gpt-oss: return only the final answer
        stream=stream,
    )
    if not stream:
        return normalize_citations(response.choices[0].message.content or "")

    def pieces():
        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                yield normalize_citations(chunk.choices[0].delta.content)
    return pieces()


def normalize_citations(text):
    """gpt-oss sometimes cites as 【1】 instead of [1]. Swapping the single
    bracket characters is safe even when a citation is split across two
    streamed pieces."""
    return text.replace("\u3010", "[").replace("\u3011", "]")


def cited_sources(answer, results):
    """The retrieved chunks the answer actually cites, as (number, result),
    in number order. Numbers outside 1..len(results) are ignored."""
    # matches [1], [1, 3] and [1†L2-L5]-style variants
    groups = re.findall(r"\[(\d+(?:\s*,\s*\d+)*)", answer)
    nums = sorted({int(n) for g in groups for n in g.split(",")})
    return [(n, results[n - 1]) for n in nums if 1 <= n <= len(results)]


def source_label(n, result):
    m = result["metadata"]
    return (f"[{n}] Day {m['day']} - {m['title']}  "
            f"{mmss(m['start'])}-{mmss(m['end'])}")


if __name__ == "__main__":
    retriever = Retriever()
    client = Groq()          # reads GROQ_API_KEY from the environment
    print(f"Model: {LLM_MODEL}")
    print("Ask a question (empty line to quit)\n")

    while True:
        q = input("> ").strip()
        if not q:
            break

        results = retriever.search(q, k=TOP_K)
        print()
        answer = ""
        for piece in generate(client, q, results):
            print(piece, end="", flush=True)
            answer += piece
        print("\n")

        sources = cited_sources(answer, results)
        if sources:
            print("Sources:")
            for n, r in sources:
                print(f"  {source_label(n, r)}\n     {r['link']}")
            print()