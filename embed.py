"""
embed.py — Embedding stage.

Turns every chunk into a vector and stores it in a persistent ChromaDB
collection that uses cosine distance.

The model name is imported from create_chunks_semantic.py, so the chunks
are embedded with the same model that decided where they were cut.

Each run rebuilds the collection from scratch, so re-running after
re-chunking never leaves stale chunks behind.

Input :  chunks/chunks_semantic.json  (via create_chunks_semantic.load_chunks)
Output:  vectordb/                    (ChromaDB files - safe to delete, just
                                       re-run this script)

Needs:  pip install chromadb sentence-transformers
Run:    python embed.py
"""

import chromadb

from create_chunks_semantic import MODEL_NAME, OUT_FILE, load_chunks

DB_DIR = "vectordb"
COLLECTION = "lectures"


def get_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)


def chunk_id(meta):
    """Stable, readable id: video + start time in centiseconds."""
    return f"{meta['video_id']}_{int(round(meta['start'] * 100))}"


def build_collection(client, model, name=COLLECTION, path=OUT_FILE):
    chunks = load_chunks(path)

    try:
        client.delete_collection(name)      # fresh rebuild every run
    except Exception:
        pass                                # didn't exist yet
    col = client.create_collection(name=name,
                                   metadata={"hnsw:space": "cosine"})

    texts = [c.page_content for c in chunks]
    metas = [c.metadata for c in chunks]
    ids = [chunk_id(m) for m in metas]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate chunk ids - check start times")

    # How many chunks are longer than the model can read? Anything past the
    # limit is silently cut off when embedding.
    lens = [len(model.tokenizer(t)["input_ids"]) for t in texts]
    limit = model.max_seq_length

    emb = model.encode(texts, normalize_embeddings=True, batch_size=32,
                       show_progress_bar=True)
    col.add(ids=ids, documents=texts, metadatas=metas,
            embeddings=emb.tolist())

    return {
        "count": col.count(),
        "tok_min": min(lens), "tok_avg": sum(lens) // len(lens),
        "tok_max": max(lens), "limit": limit,
        "truncated": sum(n > limit for n in lens),
    }


if __name__ == "__main__":
    model = get_model()
    client = chromadb.PersistentClient(path=DB_DIR)

    print(f"Embedding {OUT_FILE} -> collection '{COLLECTION}'")
    s = build_collection(client, model)
    print(f"  chunks stored : {s['count']}")
    print(f"  tokens/chunk  : min {s['tok_min']}  avg {s['tok_avg']}  "
          f"max {s['tok_max']}   (model limit {s['limit']})")
    if s["truncated"]:
        print(f"  WARNING: {s['truncated']} chunks exceed the limit and "
              f"were truncated when embedded")
    else:
        print("  no chunks truncated")
    print()
    print(f"Saved to: {DB_DIR}/")
    print("Try it:  python retrieve.py")