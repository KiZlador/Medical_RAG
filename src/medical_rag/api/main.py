from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import structlog
from src.medical_rag.services import IngestionService, QueryService
from src.medical_rag.custom_types import QueryResponse

logger = structlog.get_logger(__name__)

app = FastAPI(
    title="Medical RAG API",
    description="Production-grade Medical RAG with hybrid search, reranking, and smart routing",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    question: str

class IngestResponse(BaseModel):
    source_id: str
    total_chunks: int
    total_pages: int

@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "medical-rag"}

@app.post("/ingest", response_model=IngestResponse)
async def ingest_pdf(file: UploadFile = File(...)):
    if not file.filename or not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="File must be a PDF")
    
    try:
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_file.write(await file.read())
            temp_file_path = temp_file.name
        
        result = IngestionService.ingest_pdf(
            pdf_path=temp_file_path,
            source_id=file.filename,
            use_semantic_chunking=True,
        )
        return IngestResponse(**result)
    except Exception as e:
        logger.error("Ingestion failed", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        import os
        if 'temp_file_path' in locals():
            os.unlink(temp_file_path)

@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    try:
        response = QueryService.query(question=request.question)
        return response
    except Exception as e:
        logger.error("Query failed", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))