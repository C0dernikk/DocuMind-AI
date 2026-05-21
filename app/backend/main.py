import os
import shutil
from typing import List, Optional
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.config.settings import Settings
from app.utils.logger import get_logger
from app.rag.pdf_processor import PDFProcessor
from app.rag.vector_store import VectorStoreManager
from app.rag.llm_chain import QAChainManager

# Initialize logger
logger = get_logger("backend_api")

# ==============================================================================
# PIPELINE STEP: API ACCESS LAYER (FastAPI)
# ------------------------------------------------------------------------------
# We build a robust, production-ready FastAPI backend. It decouples the core AI/RAG
# logic from any frontend representation. This makes the system scalable, testable,
# and allows it to integrate with any UI (Web, mobile, or CLI).
# ==============================================================================

app = FastAPI(
    title="DocuMind AI Backend",
    description="FastAPI backend serving vector store management and Gemini RAG pipeline.",
    version="1.0.0"
)

# Enable CORS (Cross-Origin Resource Sharing)
# Allows our frontend (Streamlit, React) to make requests to this API even if hosted on different ports
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------------------------------------------------------------
# Request & Response Schemas
# ------------------------------------------------------------------------------
class QueryRequest(BaseModel):
    question: str = Field(..., description="The question related to the uploaded PDFs")
    k: int = Field(default=4, ge=1, le=10, description="Number of top chunks to retrieve")

class SourceCitation(BaseModel):
    filename: str
    page_number: int
    chunk_id: str
    confidence: float
    content: str

class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceCitation]

# ------------------------------------------------------------------------------
# Dependency Managers (Singletons)
# ------------------------------------------------------------------------------
# Instantiate RAG pipeline orchestrators
vector_manager = VectorStoreManager()
qa_manager = QAChainManager()

# ------------------------------------------------------------------------------
# API Endpoints
# ------------------------------------------------------------------------------

@app.get("/health", status_code=status.HTTP_200_OK)
async def health_check():
    """
    Diagnostic endpoint to verify API health, Gemini API availability,
    and vector database registration status.
    """
    has_gemini_key = len(Settings.GEMINI_API_KEY) > 0
    vector_db_loaded = vector_manager.db is not None
    
    return {
        "status": "healthy",
        "gemini_api_configured": has_gemini_key,
        "vector_store_active": vector_db_loaded,
        "total_documents_cached": len(os.listdir(Settings.DATA_DIR)) if Settings.DATA_DIR.exists() else 0
    }

@app.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_pdfs(
    files: List[UploadFile] = File(...),
    chunk_size: Optional[int] = Query(default=Settings.DEFAULT_CHUNK_SIZE),
    chunk_overlap: Optional[int] = Query(default=Settings.DEFAULT_CHUNK_OVERLAP)
):
    """
    Accepts one or multiple PDF files, stores them, extracts text page-by-page,
    chunks them, generates vector embeddings, and registers them to the FAISS store.
    """
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, 
            detail="No files uploaded."
        )

    processed_files = []
    total_chunks_indexed = 0

    for file in files:
        # Enforce PDF files only
        if not file.filename.lower().endswith(".pdf"):
            logger.warning(f"File skipped: {file.filename}. Only PDF format is supported.")
            continue
            
        try:
            # 1. Save uploaded file to the data directory
            file_path = Settings.DATA_DIR / file.filename
            with open(file_path, "wb") as f:
                shutil.copyfileobj(file.file, f)
            
            # 2. Extract Text & Metadata
            pages = PDFProcessor.extract_text_and_metadata(file_path)
            
            # 3. Create semantic overlapping chunks
            chunks = PDFProcessor.chunk_documents(
                documents=pages, 
                chunk_size=chunk_size, 
                chunk_overlap=chunk_overlap
            )
            
            # 4. Generate Embeddings & Add to FAISS Vector DB
            vector_manager.add_documents(chunks)
            
            processed_files.append(file.filename)
            total_chunks_indexed += len(chunks)
            logger.info(f"Successfully processed and indexed {file.filename}")
            
        except Exception as e:
            logger.error(f"Failed to process file {file.filename}: {str(e)}")
            # Cleanup partially saved file if it exists
            if (Settings.DATA_DIR / file.filename).exists():
                os.remove(Settings.DATA_DIR / file.filename)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Error indexing {file.filename}: {str(e)}"
            )

    if not processed_files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No valid PDF files were processed. Please upload standard PDF documents."
        )

    return {
        "message": f"Successfully processed {len(processed_files)} files.",
        "uploaded_files": processed_files,
        "total_chunks_indexed": total_chunks_indexed
    }

@app.post("/query", response_model=QueryResponse, status_code=status.HTTP_200_OK)
async def query_rag(request: QueryRequest):
    """
    Performs semantic search to retrieve the top-k context chunks, builds
    a hallucination-resistant prompt, queries Gemini, and returns the response with citations.
    """
    if vector_manager.db is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The vector database is empty. Please upload PDF documents in the sidebar first."
        )
        
    try:
        # 1. Retrieve relevant chunks using semantic distance similarity search
        logger.info(f"Query API received question: '{request.question}'")
        matched_docs = vector_manager.similarity_search(query=request.question, k=request.k)
        
        # 2. Feed retrieved contexts to LLM to formulate answer
        result = qa_manager.generate_answer(question=request.question, matched_docs=matched_docs)
        
        return QueryResponse(
            answer=result["answer"],
            sources=result["sources"]
        )
        
    except Exception as e:
        logger.error(f"Error during RAG querying pipeline: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while processing your query: {str(e)}"
        )

@app.post("/clear", status_code=status.HTTP_200_OK)
async def clear_session():
    """
    Cleans up the database and files, reverting the system to an uninitialized state.
    """
    try:
        # Clear vector database (both in-memory and disk)
        vector_manager.clear()
        
        # Clear files in data/ directory
        if Settings.DATA_DIR.exists():
            for filename in os.listdir(Settings.DATA_DIR):
                file_path = Settings.DATA_DIR / filename
                try:
                    if os.path.isfile(file_path) or os.path.islink(file_path):
                        os.unlink(file_path)
                    elif os.path.isdir(file_path):
                        shutil.rmtree(file_path)
                except Exception as e:
                    logger.error(f"Failed to delete {file_path}. Reason: {e}")
                    
        logger.info("Session wiped successfully.")
        return {"message": "Database and temporary files cleared successfully."}
    except Exception as e:
        logger.error(f"Error clearing session: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error resetting database and files: {str(e)}"
        )
