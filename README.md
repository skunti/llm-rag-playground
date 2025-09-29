# llm-rag-playground

A minimal **LLM Retrieval-Augmented Generation (RAG) playground** you can run locally with Docker.

- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (via `transformers`)
- **Vector store:** FAISS (inner product over L2-normalized embeddings ≈ cosine)
- **Parsing:** `unstructured`
- **Generation:** `distilgpt2` (tiny local LM; swap later for a chat/instruct model)
- **API:** FastAPI → `/ingest`, `/query`, `/health`
- **Persistence:** FAISS index + metadata saved under a host-mounted volume

> Works on Apple Silicon (M1/M2/M3) using `--platform linux/arm64`.

## Quick start

```bash
# 1) Clone & enter
git clone <your-github-url>.git llm-rag-playground
cd llm-rag-playground

# 2) Build image (Apple Silicon)
docker build --platform linux/arm64 -t llm-rag:latest .

# 3) Run container with volumes for models + index
docker run --platform linux/arm64 --rm -it \
  -p 8000:8000 \
  -v "$(pwd)/models:/root/.cache/huggingface" \
  -v "$(pwd)/index:/data/index" \
  --name llm-rag llm-rag:latest
```

Open another terminal to interact with the API.

### Health
```bash
curl -s http://127.0.0.1:8000/health | jq
```

### Ingest
Put your docs in `data/`. Prefer **.txt / .md / .docx**. For PDFs, convert first:
```bash
# requires: brew install poppler
pdftotext -layout input.pdf output.txt
```

Then ingest:
```bash
# one file
curl -X POST "http://127.0.0.1:8000/ingest" \ 
  -H "accept: application/json" \ 
  -H "Content-Type: multipart/form-data" \ 
  -F "files=@data/sample_faq.txt;type=text/plain"

# many files from data/
bash scripts/ingest.sh
```

### Query
```bash
bash scripts/query.sh "What is the late payment fee for a personal loan under $10,000?"
```

## Repo layout
```
.
├── Dockerfile
├── docker-compose.yml
├── local_rag_app.py
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── data/
│   └── sample_faq.txt
├── index/                # created at runtime (mounted)
├── models/               # huggingface cache (mounted)
└── scripts/
    ├── ingest.sh
    └── query.sh
```

## Notes
- **Sanitization:** the app strips binary-looking content during ingest and prompt-building to avoid PDF image streams.
- **Token safety:** uses `max_new_tokens` and trims the prompt to fit model’s positional limit.
- **Reset index:** delete `index/faiss_index.bin` and `index/faiss_meta.json` to start fresh.
- **Swap generator:** change `GEN_MODEL_NAME` in `local_rag_app.py` to another small instruct model.
- **Apple Silicon:** keep the `--platform linux/arm64` flag when building/running.
