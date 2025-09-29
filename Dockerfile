# Dockerfile for LLM RAG Playground (Apple Silicon friendly)
FROM condaforge/mambaforge:latest

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y \
    git curl build-essential poppler-utils \ && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
COPY local_rag_app.py /app/local_rag_app.py

# Create env
RUN mamba create -y -n rag-env python=3.10 && /opt/conda/bin/conda clean -afy

# Use env for subsequent RUNs
SHELL ["conda", "run", "-n", "rag-env", "/bin/bash", "-lc"]

# FAISS/torch via conda-forge if available (ignore failures gracefully)
RUN mamba install -y -c conda-forge faiss-cpu pytorch cpuonly || true

# Python deps
RUN pip install --upgrade pip setuptools wheel \ && pip install -r /app/requirements.txt

# Mount points
RUN mkdir -p /data/models /data/index

EXPOSE 8000

ENTRYPOINT ["tini", "--"]
CMD ["conda", "run", "uvicorn", "local_rag_app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
