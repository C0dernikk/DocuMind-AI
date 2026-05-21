import os
from pathlib import Path
from dotenv import load_dotenv

# ==============================================================================
# PIPELINE STEP: CONFIGURATION MANAGEMENT
# ------------------------------------------------------------------------------
# We load the environment variables from a .env file located at the root of 
# our project. This allows us to separate code from secrets (like API keys) and
# environment-specific values. We also establish core paths and chunk guidelines.
# ==============================================================================

# Find the project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Load environment variables
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

class Settings:
    # --------------------------------------------------------------------------
    # API & Model Credentials
    # --------------------------------------------------------------------------
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    
    # --------------------------------------------------------------------------
    # AI & LLM Model Names
    # --------------------------------------------------------------------------
    # gemini-2.5-flash is fast, cost-effective, and highly suitable for RAG tasks.
    LLM_MODEL: str = "gemini-2.5-flash"
    
    # Local Sentence Transformers embedding model running on CPU.
    # 'all-MiniLM-L6-v2' maps sentences to a 384-dimensional dense vector space.
    EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
    
    # --------------------------------------------------------------------------
    # RAG Chunking Parameters
    # --------------------------------------------------------------------------
    # Controls how we partition the PDF texts. Large chunks keep more context, 
    # but small chunks are more precise and fit better in the LLM's context window.
    DEFAULT_CHUNK_SIZE: int = 1000
    DEFAULT_CHUNK_OVERLAP: int = 200
    
    # --------------------------------------------------------------------------
    # Directory Configurations
    # --------------------------------------------------------------------------
    # data/ stores the original uploaded PDF files for reference caching.
    DATA_DIR: Path = PROJECT_ROOT / "data"
    
    # vectorstore/ holds the persisted FAISS vector index files.
    VECTOR_STORE_DIR: Path = PROJECT_ROOT / "vectorstore"
    
    # Ensure standard directories exist on application startup
    @classmethod
    def initialize_dirs(cls) -> None:
        cls.DATA_DIR.mkdir(parents=True, exist_ok=True)
        cls.VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------------------------
    # Backend URL & Ports
    # --------------------------------------------------------------------------
    BACKEND_HOST: str = os.getenv("BACKEND_HOST", "127.0.0.1")
    BACKEND_PORT: int = int(os.getenv("BACKEND_PORT", "8000"))
    BACKEND_URL: str = f"http://{BACKEND_HOST}:{BACKEND_PORT}"

# Initialize directories automatically when settings are imported
Settings.initialize_dirs()
