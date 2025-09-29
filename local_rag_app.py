"""
local_rag_app.py

Local RAG FastAPI app (sanitized & robust trimming)
"""
import os
import json
import tempfile
import re
from typing import List, Optional

from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
import numpy as np

# Torch + transformers for embeddings & generation
import torch
from transformers import (
    AutoTokenizer,
    AutoModel,
    pipeline,
    AutoTokenizer as GenTokenizer,
    AutoModelForCausalLM,
    logging as hf_logging,
)

# FAISS
import faiss

# Document parsing
from unstructured.partition.auto import partition

hf_logging.set_verbosity_error()

# ----------------- Configuration -----------------
EMBEDDING_CHECKPOINT = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_BATCH_SIZE = 32

GEN_MODEL_NAME = "distilgpt2"  # small local model (can be swapped)
CHUNK_SIZE = 400
CHUNK_OVERLAP = 100

# Paths inside container (mounted from host)
FAISS_INDEX_PATH = "/data/index/faiss_index.bin"
META_PATH = "/data/index/faiss_meta.json"

# ----------------- Embedding model (transformers) -----------------
tokenizer_embed = AutoTokenizer.from_pretrained(EMBEDDING_CHECKPOINT)
model_embed = AutoModel.from_pretrained(EMBEDDING_CHECKPOINT)
model_embed.eval()
device = torch.device("cpu")
model_embed.to(device)

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output.last_hidden_state  # (batch_size, seq_len, dim)
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
    sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    return sum_embeddings / sum_mask

def embed_texts(texts: List[str]) -> np.ndarray:
    """
    Compute embeddings for a list of texts using transformers-based sentence model.
    Returns (n, dim) float32 numpy array, L2-normalized.
    """
    all_vecs = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i:i + EMBED_BATCH_SIZE]
        encoded = tokenizer_embed(batch, padding=True, truncation=True, max_length=256, return_tensors="pt")
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.no_grad():
            model_out = model_embed(**encoded)
        pooled = mean_pooling(model_out, encoded["attention_mask"])
        pooled = pooled.cpu().numpy().astype("float32")
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        norms[norms == 0.0] = 1e-9
        pooled = pooled / norms
        all_vecs.append(pooled)
    if all_vecs:
        arr = np.vstack(all_vecs)
    else:
        arr = np.zeros((0, model_embed.config.hidden_size), dtype="float32")
    return arr

# ----------------- Generation model -----------------
gen_tokenizer = GenTokenizer.from_pretrained(GEN_MODEL_NAME)
gen_model = AutoModelForCausalLM.from_pretrained(GEN_MODEL_NAME)
if gen_tokenizer.pad_token_id is None:
    gen_tokenizer.pad_token = gen_tokenizer.eos_token
generator = pipeline("text-generation", model=gen_model, tokenizer=gen_tokenizer, device=-1)

# ----------------- Globals (FAISS + metadata) -----------------
faiss_index: Optional[faiss.Index] = None
metadata: List[dict] = []

# ----------------- Helpers -----------------
def split_text_into_chunks(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
        if start < 0:
            start = 0
    return chunks

def ensure_faiss_index(dim: int):
    global faiss_index
    if faiss_index is None:
        idx = faiss.IndexFlatIP(dim)
        faiss_index = idx
    return faiss_index

def save_index_and_meta(index: faiss.Index, meta: List[dict], index_path=FAISS_INDEX_PATH, meta_path=META_PATH):
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    faiss.write_index(index, index_path)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

def load_index_and_meta(index_path=FAISS_INDEX_PATH, meta_path=META_PATH):
    global faiss_index, metadata
    if os.path.exists(index_path) and os.path.exists(meta_path):
        idx = faiss.read_index(index_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        faiss_index = idx
        metadata = meta
        return True
    return False

# ---------- sanitize / binary-filter helpers ----------
def sanitize_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\\x00", " ")
    text = "".join(ch for ch in text if ch.isprintable())
    text = re.sub(r"\\s+", " ", text).strip()
    return text

def is_mostly_text(text: str, alpha_threshold: float = 0.25) -> bool:
    if not text:
        return False
    total = len(text)
    if total == 0:
        return False
    alpha = sum(1 for c in text if c.isalpha())
    return (alpha / total) >= alpha_threshold

# ----------------- Request / Response models -----------------
class QueryRequest(BaseModel):
    query: str
    top_k: int = 4
    max_length: int = 200  # interpreted as requested new tokens (capped)

class QueryResponse(BaseModel):
    answer: str
    retrieved: List[dict]

# ----------------- App & Endpoints -----------------
app = FastAPI(title="LLM RAG Playground")

@app.on_event("startup")
def startup_load():
    loaded = load_index_and_meta()
    if loaded:
        print(f"Loaded FAISS index with {faiss_index.ntotal} vectors and {len(metadata)} metadata entries.")
    else:
        print("No existing FAISS index found; starting with empty index. Ingest to populate.")

@app.post("/ingest")
async def ingest(files: List[UploadFile] = File(...)):
    global metadata, faiss_index
    all_chunks = []
    all_meta = []

    for f in files:
        suffix = os.path.splitext(f.filename)[1] or ".txt"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        content = await f.read()
        tmp.write(content)
        tmp.flush()
        tmp.close()

        extracted = ""
        try:
            elements = partition(filename=tmp.name)
            extracted = "\\n".join([getattr(e, "text", "") for e in elements if getattr(e, "text", None)])
        except Exception:
            try:
                extracted = content.decode("utf-8", errors="ignore")
            except Exception:
                extracted = ""
        finally:
            try:
                os.unlink(tmp.name)
            except Exception:
                pass

        extracted = sanitize_text(extracted)
        if not is_mostly_text(extracted, alpha_threshold=0.25):
            continue

        chunks = split_text_into_chunks(extracted, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
        for i, c in enumerate(chunks):
            c_s = sanitize_text(c)
            if not is_mostly_text(c_s, alpha_threshold=0.25):
                continue
            meta = {"source": f.filename, "chunk_id": f"{f.filename}__{i}", "length": len(c_s), "text": c_s}
            all_chunks.append(c_s)
            all_meta.append(meta)

    if not all_chunks:
        raise HTTPException(status_code=400, detail="No text extracted from uploaded files.")

    emb_matrix = embed_texts(all_chunks)
    dim = emb_matrix.shape[1]
    ensure_faiss_index(dim)
    faiss_index.add(emb_matrix)
    metadata.extend(all_meta)
    save_index_and_meta(faiss_index, metadata)
    return {"status": "ok", "chunks_added": len(all_chunks), "total_vectors": faiss_index.ntotal}

@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    try:
        global metadata, faiss_index
        if faiss_index is None or (hasattr(faiss_index, 'ntotal') and faiss_index.ntotal == 0):
            ok = load_index_and_meta()
            if not ok:
                raise HTTPException(status_code=400, detail="No index found. Please /ingest documents first.")

        q_vec = embed_texts([req.query])
        if q_vec.shape[0] == 0:
            raise HTTPException(status_code=500, detail="Failed to compute query embedding.")

        D, I = faiss_index.search(q_vec.astype("float32"), req.top_k)
        retrieved = []
        context_pieces = []
        for score, idx in zip(D[0], I[0]):
            if idx < 0 or idx >= len(metadata):
                continue
            md = metadata[idx]
            text_snip = sanitize_text(md.get("text", ""))
            if not is_mostly_text(text_snip, alpha_threshold=0.20):
                continue
            retrieved.append({
                "score": float(score),
                "source": md.get("source"),
                "chunk_id": md.get("chunk_id"),
                "length": md.get("length"),
                "text_snippet": (text_snip[:500] + "...") if len(text_snip) > 500 else text_snip
            })
            ctx_text = text_snip
            if len(ctx_text) > 1500:
                ctx_text = ctx_text[:1500] + "..."
            context_pieces.append(f"[{md.get('chunk_id')}] Source: {md.get('source')}\\n{ctx_text}")

        context_text = "\\n\\n".join(context_pieces) if context_pieces else "No context available."
        context_text = sanitize_text(context_text)

        # Generation safety: use max_new_tokens and trim prompt to model position limit
        MAX_NEW_TOKENS_CAP = 256
        new_tokens = min(req.max_length, MAX_NEW_TOKENS_CAP)

        question_text = f"User question:\\n{req.query}\\n\\n"
        prompt_prefix = ("You are a helpful assistant. Use ONLY the context below to answer the user's question. "
                         "If the answer is not contained in the context, say you don't know.\\n\\nContext:\\n")
        prompt_suffix = "Answer concisely and cite source chunk_ids in square brackets (e.g., [file.pdf__3])."

        full_context = prompt_prefix + context_text + "\\n\\n" + question_text + prompt_suffix
        enc = gen_tokenizer(full_context, return_tensors="pt", truncation=False, add_special_tokens=False)
        input_ids = enc["input_ids"][0].tolist()
        input_len = len(input_ids)
        max_positions = getattr(gen_model.config, "n_positions", None) or getattr(gen_model.config, "max_position_embeddings", None)
        if max_positions is None:
            max_positions = 1024
        allowed_input_len = max_positions - new_tokens - 1

        if allowed_input_len <= 0:
            full_prompt = prompt_prefix + question_text + prompt_suffix
        elif input_len > allowed_input_len:
            trimmed_ids = input_ids[-allowed_input_len:]
            full_prompt = gen_tokenizer.decode(trimmed_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)
            if req.query not in full_prompt:
                full_prompt = (prompt_prefix + (full_prompt + "\\n\\n" if full_prompt.strip() else "") + question_text + prompt_suffix)
        else:
            full_prompt = full_context

        gen_output = generator(full_prompt, max_new_tokens=new_tokens, do_sample=False, num_return_sequences=1)
        answer = gen_output[0].get("generated_text", "")

        return QueryResponse(answer=answer, retrieved=retrieved)

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        try:
            os.makedirs('/data/index', exist_ok=True)
            with open('/data/index/error.log', 'a', encoding='utf-8') as fh:
                fh.write('\\n--- Exception captured ---\\n')
                fh.write(tb)
                fh.write('\\n--- End exception ---\\n')
        except Exception as write_exc:
            raise HTTPException(status_code=500, detail=f'Failed to write error log: {write_exc}; original error: {str(e)}')
        raise HTTPException(status_code=500, detail='Internal server error (exception logged).')

@app.get("/health")
def health():
    return {"status": "ok", "vectors": faiss_index.ntotal if faiss_index is not None else 0, "metadata": len(metadata)}

if __name__ == "__main__":
    load_index_and_meta()
    import uvicorn
    uvicorn.run("local_rag_app:app", host="0.0.0.0", port=8000, reload=False)
