"""
app.py — Streamlit chat front end for the RAG teaching assistant.

Ask a question about the feature engineering lectures (Days 23-44 of
100 Days of ML). The app retrieves the most relevant transcript chunks,
has the Groq LLM answer from them with [n] citations, and links every
cited chunk to the exact moment in the YouTube video.

Needs:  pip install streamlit groq python-dotenv
        a .env file in this folder containing GROQ_API_KEY=your-key
Run:    streamlit run app.py
"""

import os

import streamlit as st
from groq import APIError, Groq

from answer import TOP_K, cited_sources, generate, source_label
from retrieve import Retriever, mmss

st.set_page_config(page_title="100 Days of ML teaching assistant",
                   page_icon="🎓")


@st.cache_resource(show_spinner="Loading the lecture index "
                                "(the first start takes about a minute)...")
def load_retriever():
    """Embedding model + ChromaDB, loaded once.

    vectordb/ is not in the repo, so on a fresh deploy (Streamlit Cloud)
    the collection doesn't exist yet: build it from the committed chunks.
    """
    import chromadb
    from embed import COLLECTION, DB_DIR, build_collection, get_model

    model = get_model()
    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        client.get_collection(COLLECTION)
    except Exception:
        build_collection(client, model)
    return Retriever(model=model)


@st.cache_resource
def load_client():
    return Groq()


# answer.py has already loaded .env on import
if not os.getenv("GROQ_API_KEY"):
    st.error("GROQ_API_KEY isn't set. Create a file named .env in the "
             "project folder with this line, then restart the app:\n\n"
             "`GROQ_API_KEY=your-key-here`")
    st.stop()

retriever = load_retriever()
client = load_client()

if "messages" not in st.session_state:
    st.session_state.messages = []


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.subheader("Lectures covered")
    st.caption("Answers come only from these videos.")
    for day, title in sorted((retriever.days[v], retriever.titles[v])
                             for v in retriever.titles):
        st.markdown(f"**Day {day}:** {title}")
    st.divider()
    show_chunks = st.toggle("Show retrieved chunks", value=False,
                            help="See exactly what the model was given, "
                                 "with retrieval scores.")
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ---------------------------------------------------------------- helpers
def render_sources(sources, results):
    if sources:
        st.markdown("**Sources**")
        for n, r in sources:
            label = source_label(n, r).split("] ", 1)[1]   # drop the "[n] "
            st.markdown(f"**[{n}]** [{label}]({r['link']})")

        n, top = sources[0]
        m = top["metadata"]
        with st.expander(f"Watch source [{n}] from {mmss(m['start'])}"):
            st.video(f"https://www.youtube.com/watch?v={m['video_id']}",
                     start_time=int(m["start"]))

    if show_chunks:
        with st.expander("Retrieved chunks"):
            for i, r in enumerate(results, 1):
                st.markdown(f"**{source_label(i, r)}**  \n"
                            f"score {r['score']:.3f} = cosine "
                            f"{r['cosine']:.3f} + title bonus "
                            f"({r['title_score']:.2f})")
                st.caption(r["text"])


# ---------------------------------------------------------------- chat
st.title("Ask the feature engineering lectures")
st.caption("Answers are built from the lecture transcripts and link to the "
           "exact moment in each video.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_sources(msg["sources"], msg["results"])

question = st.chat_input("Ask a question, e.g. when should I use "
                         "normalization instead of standardization?")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the lectures..."):
            results = retriever.search(question, k=TOP_K)
        try:
            answer = st.write_stream(generate(client, question, results))
        except APIError as e:
            st.error(f"The Groq API returned an error, so no answer was "
                     f"generated: {e}")
            st.stop()

        sources = cited_sources(answer, results)
        render_sources(sources, results)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "results": results,
    })