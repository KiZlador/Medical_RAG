# 🏥 Medical RAG System

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109+-009688.svg)](https://fastapi.tiangolo.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Hybrid_Search-7B3F96.svg)](https://qdrant.tech/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Production-grade Retrieval-Augmented Generation (RAG) system tailored for medical documents. It features hybrid search, cross-encoder reranking, intelligent multi-model routing, and advanced PDF table extraction, all optimized to run on consumer-grade hardware (6GB+ VRAM).

---

## ✨ Key Features

- **🔍 Hybrid Search**: Combines dense embeddings (`NeuML/pubmedbert-base-embeddings`) with sparse embeddings (`Qdrant/bm42-all-minilm-l6-v2-attentions`) using Reciprocal Rank Fusion (RRF) for maximum retrieval recall and precision.
- **🎯 Cross-Encoder Reranking**: Utilizes `BAAI/bge-reranker-v2-m3` to rescore top candidates, ensuring the most clinically relevant context is passed to the LLM.
- **🧠 Smart Query Routing**: A rule-based router dynamically selects the optimal LLM based on query characteristics:
  - **Phi-3.5-mini**: Fast, general-purpose queries and metadata extraction.
  - **Meditron 7B**: Domain-specific medical reasoning (heavily optimized for 6GB VRAM).
  - **YandexGPT**: Complex analytical tasks, comparisons, and long-context summarization.
- **✍️ Query Rewriting**: Automatic typo correction and medical abbreviation expansion (e.g., "chemo" → "chemotherapy") before retrieval to boost search quality.
- **📊 Advanced PDF Parsing**: Integrates `pdfplumber` to detect and convert medical tables (dosages, survival rates, protocols) into clean Markdown, drastically reducing LLM hallucinations on structured data.
- **🛡️ Graceful Degradation**: Automatic fallback mechanism. If a targeted model is unavailable (e.g., missing API key or local weights), the system seamlessly routes to the next best available model without crashing.
- **⚡ Production Engineering**: Singleton patterns, lazy loading, `tenacity` retry logic, structured logging (`structlog`), and strict Pydantic type validation.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[User Query] --> B{Query Rewriter}
    B -->|Fixes typos/abbreviations| C[Clean Query]
    C --> D{Query Router}
    
    D -->|Long context / Complex| E[YandexGPT Cloud]
    D -->|Medical keywords| F[Meditron 7B Local]
    D -->|Default / Simple| G[Phi-3.5-mini Local]
    
    C --> H[Hybrid Retriever]
    H --> I[Dense: PubMedBERT]
    H --> J[Sparse: BM42]
    I & J --> K[(Qdrant Vector DB)]
    K --> L[RRF Fusion]
    L --> M[BGE Cross-Encoder Reranker]
    M --> N[Top-K Context]
    
    N --> D
    E & F & G --> O[Final RAG Response]
```

---

## 🛠️ Tech Stack

| Category | Technologies |
| :--- | :--- |
| **Backend & API** | Python 3.12, FastAPI, Pydantic, Structlog |
| **Vector Database** | Qdrant (Hybrid Search with RRF) |
| **Embeddings** | PubMedBERT (Dense), BM42 / FastEmbed (Sparse) |
| **Reranker** | BGE Reranker v2 M3 (SentenceTransformers) |
| **Local LLMs** | `llama-cpp-python` (Phi-3.5-mini, Meditron 7B, GGUF Q4_K_M) |
| **Cloud LLM** | YandexGPT Foundation Models API |
| **Document Parsing**| `pdfplumber` (Text + Table to Markdown extraction) |
| **UI** | Streamlit |
| **Testing** | `pytest` (Unit & Integration) |
| **Package Manager**| `uv` (Ultra-fast Python package installer) |

---

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.12 or higher
- CUDA-capable GPU (6GB+ VRAM recommended for local 7B models)
- Docker (for running Qdrant)

### 2. Installation

Clone the repository and navigate to the project directory:
```bash
git clone https://github.com/KiZlador/Medical_RAG.git
cd Medical_RAG
```

Create and activate a virtual environment, then install dependencies using `uv`:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
uv pip install -e .
```

**Crucial Step: Compile `llama-cpp-python` with CUDA support**
```bash
export CMAKE_ARGS="-DGGML_CUDA=on"
export FORCE_CMAKE=1
uv pip install llama-cpp-python --no-binary llama-cpp-python --no-cache-dir --force-reinstall
```

### 3. Download Local Models
Create a `models` directory and download the quantized GGUF models:
```bash
mkdir -p models
uv run hf download bartowski/Phi-3.5-mini-instruct-GGUF Phi-3.5-mini-instruct-Q4_K_M.gguf --local-dir models
uv run hf download TheBloke/Meditron-7B-GGUF meditron-7b.Q4_K_M.gguf --local-dir models
```
*(Note: These files are excluded from Git via `.gitignore` due to their size).*

### 4. Environment Configuration
Copy the example environment file and fill in your credentials:
```bash
cp .env.example .env
```
Edit `.env` and add your Yandex Cloud credentials (required only if you want to test cloud routing):
```env
YANDEX_GPT_API_KEY=your_actual_api_key_here
YANDEX_GPT_FOLDER_ID=your_actual_folder_id_here
```

### 5. Start Qdrant
Run Qdrant locally using Docker:
```bash
docker run -p 6333:6333 -p 6334:6334 -v $(pwd)/qdrant_storage:/qdrant/storage qdrant/qdrant
```

### 6. Run the Application

**Start the FastAPI backend:**
```bash
uvicorn src.medical_rag.api.main:app --reload --port 8000
```

**Start the Streamlit UI (in a separate terminal):**
```bash
streamlit run src/medical_rag/ui/app.py
```

---

## 📊 Performance & Hardware Profile

Tested on **NVIDIA RTX 4050 Laptop (6GB VRAM)** in WSL2:

| Component | Model / Config | Speed / Latency |
| :--- | :--- | :--- |
| **Dense Embedding** | PubMedBERT (768d) | ~1000 tokens/sec |
| **Sparse Embedding** | BM42 (FastEmbed) | ~500 tokens/sec |
| **Reranking** | BGE Reranker v2 M3 | ~50 pairs/sec |
| **Phi-3.5-mini** | Q4_K_M, `n_ctx=4096` | ~40-50 tokens/sec |
| **Meditron 7B** | Q4_K_M, `n_ctx=2048`, `n_batch=256` | ~5-7 tokens/sec |
| **YandexGPT** | Cloud API | ~30 tokens/sec |


---

## 🧪 Testing

The project includes comprehensive unit and integration tests.

```bash
# Run all tests
pytest tests/ -v

# Run only unit tests
pytest tests/unit/ -v

# Run integration pipeline test (requires sample PDF in data/)
pytest tests/integration/test_ingestion_pipeline.py -v -s
```

---

## 📁 Project Structure

```text
Medical_RAG/
├── data/sample_medical_docs/   # Sample PDFs for testing ingestion
├── eval/                       # Placeholder for future RAGAS evaluation
├── models/                     # Local GGUF models (gitignored)
├── qdrant_storage/             # Local vector DB data (gitignored)
├── src/medical_rag/
│   ├── api/                    # FastAPI endpoints (/health, /ingest, /query)
│   ├── ingestion/              # PDF loading (with table extraction) & chunking
│   ├── llm/                    # LLM providers (Local GGUF, YandexGPT)
│   ├── retrieval/              # Embeddings, Qdrant hybrid search, reranking
│   ├── routing/                # Query rewriting & rule-based LLM routing
│   ├── services/               # Business logic orchestration (Ingestion, Query)
│   ├── storage/                # Qdrant client wrapper
│   ├── ui/                     # Streamlit frontend
│   ├── config.py               # Pydantic settings management
│   └── custom_types.py         # Strict Pydantic data models
├── tests/                      # pytest suite (unit & integration)
├── .env.example                # Environment variables template
├── pyproject.toml              # Project dependencies and metadata
└── README.md                   # This file
```

---

## 🔮 Future Improvements

- [ ] **Automated Evaluation**: Integrate `RAGAS` or `DeepEval` to quantitatively measure Faithfulness, Answer Relevancy, and Context Precision.
- [ ] **Observability**: Add `Langfuse` or `LangSmith` for tracing LLM calls, latency monitoring, and cost tracking.
- [ ] **Dynamic Chunking**: Implement recursive character chunking with overlap tuned specifically for medical literature structures.
- [ ] **Multi-modal RAG**: Extend `pdfplumber` pipeline to extract and embed medical diagrams/charts using a Vision-Language Model (VLM).

---
