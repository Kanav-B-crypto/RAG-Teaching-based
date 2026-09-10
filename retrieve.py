"""
retrieve.py — Retrieval stage (hybrid: cosine similarity + title keywords).

For a user question:
  1. Embed the question with the same model used for the chunks.
  2. Vector search: the N_CANDIDATES most similar chunks (cosine).
  3. Title keywords: find videos whose title words appear in the question
     and also pull the most similar chunks from just those videos, so a
     question that names a topic ("KNN imputer") can't miss that video.
  4. Re-rank every candidate:
         score = cosine_similarity + KEYWORD_WEIGHT * title_score
     where title_score is the Dice overlap between the question's keywords
     and the title's keywords (0 = no shared words, 1 = identical sets).
  5. Return the top k, each with a timestamped YouTube link.

KEYWORD_WEIGHT = 0 gives pure vector search, which is what the eval should
compare against to prove the keyword part actually helps.

Run:  python retrieve.py
"""

import re

import chromadb

from embed import COLLECTION, DB_DIR, get_model
from loader import youtube_link

# bge-v1.5 models retrieve better when short queries carry this instruction.
# Chunks are embedded WITHOUT it - that asymmetry is intended.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

TOP_K = 5
N_CANDIDATES = 20
KEYWORD_WEIGHT = 0.15   # starting guess - tune it with the eval set

# Words that carry no topic meaning in a question or a title. Includes
# words that appear across many titles here ("data", "handling") and would
# otherwise match half the course.
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in",
    "on", "for", "and", "or", "with", "by", "from", "at", "as", "it", "its",
    "this", "that", "these", "those", "what", "why", "how", "when", "where",
    "which", "who", "do", "does", "did", "can", "could", "should", "would",
    "will", "i", "we", "you", "me", "my", "our", "your", "use", "used",
    "using", "vs", "versus", "between", "difference", "explain", "about",
    "tell", "part", "video", "day", "data", "handling", "method",
    "technique", "techniques", "machine", "learning", "introduction",
}


def normalize(word):
    """Crude stemming: compare long words by their first 5 letters, so
    imputer/imputation, outlier/outliers, encoding/encode all match."""
    return word[:5] if len(word) >= 5 else word


def keywords(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {normalize(w) for w in words if len(w) >= 2 and w not in STOPWORDS}


def title_score(query_kw, title):
    """Dice overlap between question keywords and title keywords (0..1).

    Counts the overlap against both sides, so a one-word title like
    "what are outliers" can't outscore "outlier detection ... IQR method"
    for a question that actually mentions IQR.
    """
    title_kw = keywords(title)
    if not query_kw or not title_kw:
        return 0.0
    matched = len(query_kw & title_kw)
    return 2 * matched / (len(query_kw) + len(title_kw))


def mmss(seconds):
    s = int(seconds)
    return f"{s // 60}:{s % 60:02d}"


class Retriever:
    def __init__(self, collection=COLLECTION, model=None):
        self.model = model or get_model()
        client = chromadb.PersistentClient(path=DB_DIR)
        self.col = client.get_collection(collection)

        # one title per video, plus chunk counts, for the keyword step
        metas = self.col.get(include=["metadatas"])["metadatas"]
        self.titles, self.days, self.counts = {}, {}, {}
        for m in metas:
            self.titles[m["video_id"]] = m["title"]
            self.days[m["video_id"]] = m["day"]
            self.counts[m["video_id"]] = self.counts.get(m["video_id"], 0) + 1

    def search(self, query, k=TOP_K, n_candidates=N_CANDIDATES,
               keyword_weight=KEYWORD_WEIGHT):
        q_emb = self.model.encode([QUERY_PREFIX + query],
                                  normalize_embeddings=True).tolist()

        q_kw = keywords(query)
        t_scores = {vid: title_score(q_kw, t) for vid, t in self.titles.items()}
        matched = [vid for vid, s in t_scores.items() if s > 0]

        candidates = {}

        def collect(n, where=None):
            res = self.col.query(query_embeddings=q_emb, n_results=n,
                                 where=where,
                                 include=["documents", "metadatas",
                                          "distances"])
            for cid, doc, meta, dist in zip(res["ids"][0],
                                            res["documents"][0],
                                            res["metadatas"][0],
                                            res["distances"][0]):
                # Chroma's cosine distance = 1 - cosine similarity
                candidates[cid] = (doc, meta, 1 - dist)

        collect(n_candidates)
        if matched and keyword_weight > 0:
            n = min(n_candidates, sum(self.counts[v] for v in matched))
            collect(n, where={"video_id": {"$in": matched}})

        results = []
        for cid, (doc, meta, cos) in candidates.items():
            ts = t_scores[meta["video_id"]]
            results.append({
                "id": cid,
                "text": doc,
                "metadata": meta,
                "cosine": cos,
                "title_score": ts,
                "score": cos + keyword_weight * ts,
                "link": youtube_link(meta),
            })

        results.sort(key=lambda r: r["score"], reverse=True)
        return results[:k]


if __name__ == "__main__":
    retriever = Retriever()
    print(f"Collection: {COLLECTION}  ({retriever.col.count()} chunks)")
    print("Ask a question (empty line to quit)\n")

    while True:
        q = input("> ").strip()
        if not q:
            break

        matched = sorted({t for t in retriever.titles.values()
                          if title_score(keywords(q), t) > 0})
        print(f"  title matches: {matched if matched else 'none'}\n")

        for rank, r in enumerate(retriever.search(q), 1):
            m = r["metadata"]
            print(f"{rank}. score {r['score']:.3f}  "
                  f"(cosine {r['cosine']:.3f} + title {r['title_score']:.2f})")
            print(f"   Day {m['day']} - {m['title']}   "
                  f"{mmss(m['start'])}-{mmss(m['end'])}")
            print(f"   {r['link']}")
            print(f"   {r['text'][:200]} ...\n")