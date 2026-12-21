
# RAG Teaching Assistant — 100 Days of ML
https://kanav-rag-assistant.streamlit.app/

A RAG teaching assistant that answers questions about ML lectures and cites the exact Day + timestamp where the answer was said.

## Screenshot

<!-- TODO: add a screenshot of the Streamlit app here -->
![Streamlit app](docs/screenshot.png)

## How it works

Each script is one stage of the pipeline. They run in this order:

| Script | What it does |
| --- | --- |
| `process_video.py` | Runs ffmpeg over `videos/*.mp4` and writes mono 16 kHz mp3 files to `audios/`. The output name keeps the video number and the 11-character YouTube ID. |
| `stt.py` | Transcribes each mp3 with faster-whisper `large-v2`, `compute_type="int8_float16"` on the GPU (`device="cuda"`), batched and with VAD filtering. Writes one JSON per video to `transcripts/`, with a `start`/`end` timestamp on every segment. |
| `loader.py` | Reads the transcripts into LangChain `Document` objects, one per Whisper segment. It holds an explicit `DAY_BY_NUMBER` map because the download order did not match the course order — the day for each video was worked out from "Day NN" tags left on five of the original filenames and from the "in the last video we studied X" references in the transcripts. `day` is the authoritative ordering field. |
| `create_chunks_semantic.py` | Topic-aware chunking. It embeds every segment, measures how similar the text before each gap is to the text after it (smoothed over a 2-segment window), and cuts where similarity dips into the lowest 25% for that video. Chunks stay between 150 and 380 words and never span two videos, so the first segment's `start` and the last segment's `end` carry through as an exact citation. Output: `chunks/chunks_semantic.json`. |
| `embed.py` | Embeds the finished chunks with the same model and stores them in a persistent ChromaDB collection called `lectures`, using cosine distance. Rebuilds the collection from scratch on every run. |
| `retrieve.py` | Hybrid retrieval. It embeds the question, pulls the 20 nearest chunks by cosine similarity, also pulls chunks from any video whose *title* words appear in the question, then re-ranks everything with `score = cosine + 0.15 * title_score`, where `title_score` is the Dice overlap between the question's keywords and the title's keywords. Returns the top 5, each with a timestamped YouTube link. |
| `answer.py` | Sends the retrieved chunks to a Groq LLM (`openai/gpt-oss-120b`) with a system prompt that tells it to answer only from the excerpts and cite them as `[1]`, `[2]`. If the excerpts do not cover the question it says so instead of guessing. |
| `app.py` | Streamlit chat UI. Streams the answer, lists the cited sources as links to the exact moment, embeds the top source's video, and can show the raw retrieved chunks with their scores. |

The embedding model is `BAAI/bge-small-en-v1.5`. It is named once in `create_chunks_semantic.py` and imported from there by `embed.py` and `retrieve.py`, so chunking, chunk embeddings and query embeddings always agree on what "similar" means.

Current corpus: 22 transcripts, 1,121 segments, 296 chunks (39 / 287 / 380 words min / avg / max).

## Evaluation

`make_eval_set.py` drafts `eval/eval_set.json`: for each video it picks a couple of chunks, asks the LLM to write the question a student would ask that the chunk answers, and records where the answer is (day + time range). That location is the ground truth.

`evaluate.py` runs the retriever over every question and checks whether a returned chunk is in the right video *and* covers at least half of the answer's time range. It reports the rank at which that first correct chunk appears, and repeats the whole run at three keyword weights so you can see whether the title bonus actually helps.

Latest run — 44 questions, all LLM-generated:

|  | Hit@1 | Hit@3 | Hit@5 | MRR | Video@5 |
| --- | --- | --- | --- | --- | --- |
| keyword weight 0.00 (pure vector) | 43% | 75% | 89% | 0.61 | 98% |
| **keyword weight 0.15 (current)** | **43%** | **77%** | **91%** | **0.62** | **98%** |
| keyword weight 0.30 | 43% | 77% | 84% | 0.60 | 93% |

Four questions miss the top 5 at the current weight. Note that generated questions tend to reuse the chunk's wording, which makes them easier to retrieve than real student questions — `make_eval_set.py` says as much in its docstring, and hand-written questions would keep the scores honest.

## Dataset

The lectures come from the CampusX **"100 Days of Machine Learning"** YouTube playlist:
<https://www.youtube.com/playlist?list=PLKnIA16_Rmvbr7zKYQuBfsVkjoLcJgxHH>

This project uses **Days 23–44** — the feature engineering section — which is 22 lectures and about 8.8 hours of video. All credit for the teaching content goes to CampusX.

The videos and the extracted audio are **not** included in this repo. The transcripts (`transcripts/`) and the chunks (`chunks/chunks_semantic.json`) are, so the assistant can be run without downloading anything.

## Tech stack

- **ffmpeg** — video to audio
- **faster-whisper** (`large-v2`) — speech to text with timestamps
- **sentence-transformers** (`BAAI/bge-small-en-v1.5`) — embeddings
- **ChromaDB** — persistent vector store, cosine distance
- **LangChain Core** — `Document` objects only, no chains
- **Groq** (`openai/gpt-oss-120b`) — answer generation
- **Streamlit** — chat UI
- **NumPy** — the similarity maths in the chunker

## Project structure

```
RAG/
├── process_video.py            # mp4 -> mp3 (ffmpeg)
├── stt.py                      # mp3 -> timestamped transcripts (faster-whisper)
├── loader.py                   # transcripts -> Documents, day mapping
├── create_chunks_semantic.py   # topic-aware chunking
├── embed.py                    # chunks -> ChromaDB
├── retrieve.py                 # hybrid retrieval (cosine + title keywords)
├── answer.py                   # Groq LLM, cited answers
├── app.py                      # Streamlit UI
├── make_eval_set.py            # draft the eval questions
├── evaluate.py                 # retrieval metrics
├── transcripts/                # 22 transcript JSON files (committed)
├── chunks/
│   └── chunks_semantic.json    # 296 chunks (committed)
├── eval/
│   └── eval_set.json           # 44 eval questions (committed)
├── requirements.txt
├── .env.example
└── README.md

not in the repo (see .gitignore):
videos/  audios/  vectordb/  .venv/  .env  eval/last_results.json
```

## Setup (Windows)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

copy .env.example .env
```

Then open `.env` and put a Groq API key in it:

```
GROQ_API_KEY=your-key-here
```

Keys come from <https://console.groq.com>.

### Quick start

The transcripts and chunks are already in the repo, so the only thing left to build is the vector database:

```powershell
python embed.py
streamlit run app.py
```

`embed.py` downloads the embedding model on first run and writes `vectordb/`.

The assistant also runs in the terminal: `python retrieve.py` for retrieval only, `python answer.py` for full answers.

### Full rebuild from the videos

Only needed to redo the whole pipeline. First install the speech-to-text packages as well: `pip install -r requirements-full.txt`. Then put the downloaded `.mp4` files in `videos/` — `process_video.py` expects the filename format `N. Title [VIDEOID].mp4` — and make sure `ffmpeg` is on PATH.

```powershell
python process_video.py            # mp4 -> mp3
python stt.py                      # mp3 -> transcripts (needs a GPU)
python create_chunks_semantic.py   # transcripts -> chunks
python embed.py                    # chunks -> vectordb
streamlit run app.py
```

To rebuild the eval set as well: `python make_eval_set.py` (it refuses to overwrite an existing set — use `--force`), review the questions, then `python evaluate.py`.

### Note: CUDA DLLs on Windows

On Windows, faster-whisper does not find the cuBLAS and cuDNN DLLs that ship inside the `nvidia-*` pip packages, and fails when loading the model. `stt.py` fixes this at the top of the file: it adds `.venv/Lib/site-packages/nvidia/cublas/bin` and `.../cudnn/bin` to `PATH` and calls `os.add_dll_directory` on each, **before** importing `faster_whisper`. That block has to stay above the import — moving it below is enough to break it.

Without an NVIDIA GPU, change `device="cuda"` / `compute_type="int8_float16"` in `stt.py` to `device="cpu"` / `compute_type="int8"`. It will be much slower.

## Credits

Lecture content: [CampusX — 100 Days of Machine Learning](https://www.youtube.com/playlist?list=PLKnIA16_Rmvbr7zKYQuBfsVkjoLcJgxHH). This repo only builds a search and question-answering layer on top of it.
