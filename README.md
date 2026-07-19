# 🏥 Medical RAG System

Production-grade Retrieval-Augmented Generation (RAG) system for medical documents, featuring **hybrid search**, **cross-encoder reranking**, and **smart multi-LLM routing** with automatic fallback mechanisms.

## 🌟 Key Features

- **🔀 Smart LLM Routing**: Automatically routes queries to the most appropriate model based on context length, complexity patterns, and medical keywords.
- **🧠 Multi-Model Support**: 
  - `Phi-3.5-mini` (Local, 2.3GB): Fast, general-purpose responses.
  - `Meditron 7B` (Local, 4GB): Medical domain specialist.
  - `YandexGPT` (Cloud): Complex reasoning and long-context handling.
- **🛡️ Resilient Fallback**: If the primary routed model is unavailable, the system seamlessly falls back to Phi-3.5-mini without crashing.
- **🔍 Advanced Retrieval**: Hybrid search (Dense PubMedBERT + Sparse BM42) fused via Reciprocal Rank Fusion (RRF) in Qdrant.
- **🎯 Cross-Encoder Reranking**: BGE Reranker v2 M3 for high-precision context filtering.
- **✍️ Query Rewriting**: LLM-based query refinement to fix typos and expand abbreviations before retrieval.
- **💻 Modern Stack**: FastAPI backend, Streamlit UI, `uv` package manager, and structured logging (`structlog`).

## 🏗️ Architecture

```text
[User Query] 
      │
      ▼
[Query Rewriter] ──(improves retrieval/routing)──► [Query Router]
      │                                              │
      │                                      ┌───────┴────────┐
      ▼                                      ▼                ▼
[Dense Embedding]                    [Simple/Default]  [Medical Keywords]  [Complex/Long]
      │                              (Phi-3.5-mini)    (Meditron 7B)       (YandexGPT)
[Sparse Embedding]                            │                │                │
      │                                       └───────┬────────┘                │
      ▼                                               ▼                         ▼
[Qdrant Hybrid Search] ◄──────────────────── [Context Truncation & Prep] ◄─────┘
      │                                               │
      ▼                                               ▼
[BGE Reranker] ──(top_k=3)──────────────────► [LLM Generation]
                                                      │
                                                      ▼
                                               [Final Response]
```

## 🛠️ Tech Stack

- **Backend**: FastAPI, Uvicorn, Python 3.12
- **Frontend**: Streamlit
- **Vector Database**: Qdrant (Docker)
- **Embeddings**: `NeuML/pubmedbert-base-embeddings` (Dense), `Qdrant/bm42-all-minilm-l6-v2-attentions` (Sparse)
- **Reranker**: `BAAI/bge-reranker-v2-m3`
- **LLMs**: `Phi-3.5-mini-instruct` (GGUF), `meditron-7b` (GGUF), YandexGPT (API)
- **Package Manager**: `astral-sh/uv`
- **Logging**: `structlog`

## 🚀 Quick Start

### 1. Prerequisites
- WSL2 (Ubuntu 22.04/24.04) or native Linux
- Docker (for Qdrant)
- NVIDIA GPU with CUDA support (recommended for fast embeddings/reranking)
- `uv` package manager installed

### 2. Installation
```bash
# Clone the repository
cd ~/projects/medical-rag

# Create and activate virtual environment
uv venv
source .venv/bin/activate

# Install dependencies
uv pip install -e .
```

### 3. Environment Configuration
Copy the example environment file and fill in your credentials:
```bash
cp .env.example .env
nano .env
```
*Ensure `YANDEX_GPT_API_KEY` and `YANDEX_GPT_FOLDER_ID` are set if you want to test cloud routing.*

### 4. Start Qdrant
```bash
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 qdrant/qdrant
```

### 5. Run the Application
**Terminal 1: FastAPI Backend**
```bash
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TRANSFORMERS_VERBOSITY=error
uvicorn src.medical_rag.api.main:app --reload --port 8000
```

**Terminal 2: Streamlit UI**
```bash
streamlit run src/medical_rag/ui/app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

## 📂 Project Structure
```text
medical-rag/
├── src/medical_rag/
│   ├── api/            # FastAPI endpoints (/health, /ingest, /query)
│   ├── ingestion/      # PDF loading, semantic chunking, embedding
│   ├── retrieval/      # Qdrant hybrid search, sparse/dense embeddings, reranking
│   ├── routing/        # Rule-based query router, query rewriter
│   ├── llm/            # Local LLM (llama-cpp) and Cloud LLM (YandexGPT) wrappers
│   ├── services/       # Business logic (IngestionService, QueryService with retry)
│   ├── ui/             # Streamlit application
│   └── config.py       # Pydantic settings management
├── tests/              # Pytest unit tests (Router, Rewriter)
├── models/             # Local GGUF models (Phi-3.5, Meditron)
├── pyproject.toml      # Project dependencies and metadata
└── .env                # Environment variables
```

## ⚠️ Known Issues & Workarounds

1. **WSL2 PyTorch CUDA NCCL Bug**: 
   - *Issue*: `ImportError: undefined symbol: ncclCommResume` when using `uv run` with recent PyTorch CUDA wheels.
   - *Workaround*: Run the application directly via the activated venv interpreter (`uvicorn ...` instead of `uv run uvicorn ...`) or ensure system-level `nvidia-nccl-2` is installed and pip's `nvidia-nccl-cu12` is removed.
2. **Meditron 7B Context Limits**: 
   - *Issue*: Training context is 2048 tokens. Passing more causes generation degradation or warnings.
   - *Workaround*: The `QueryService` automatically truncates context to `700` tokens and limits `max_tokens` to `512` specifically for the `local_medical` provider.

## 🧪 Testing
```bash
# Run unit tests
uv run pytest tests/ -v

# Test API directly
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "Is cancer curable?"}'
```

## 🚧 Future Improvements
- [ ] **Table Extraction**: Integrate `pdfplumber` or `unstructured` to parse medical tables into Markdown.
- [ ] **GPU Acceleration for LLMs**: Recompile `llama-cpp-python` with `LLAMA_CUDA=on` for local LLM generation.
- [ ] **Query Rewriter Fine-tuning**: LoRA fine-tuning of Phi-3.5 on medical query-rewriting datasets for better pattern alignment.
- [ ] **Observability**: Integrate Langfuse or LangSmith for tracing and RAGAS for automated evaluation.