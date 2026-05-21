import os
import shutil
from typing import List, Tuple, Dict, Any
from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from app.utils.logger import get_logger
from app.config.settings import Settings

# Initialize logger
logger = get_logger("vector_store")

# ==============================================================================
# RAG PIPELINE STEP 3 & 4: EMBEDDINGS GENERATION & VECTOR DATABASE PERSISTENCE
# ------------------------------------------------------------------------------
# 1. Embeddings: Converts textual chunks into high-dimensional vectors representing
#    their semantic meaning. We use Sentence Transformers 'all-MiniLM-L6-v2' locally.
# 2. Vector DB: Stores vectors in a FAISS index, which enables super-fast, 
#    sub-millisecond similarity search.
# 3. Confidence Metrics: FAISS returns distances for matches. We convert distance
#    to a human-friendly "confidence percentage" based on the distance strategy.
# ==============================================================================

class VectorStoreManager:
    def __init__(self) -> None:
        """
        Initializes the Embedding Model. Loads HuggingFaceEmbeddings to local cache
        so that all vector math happens in-memory on CPU.
        """
        logger.info(f"Loading local embedding model: {Settings.EMBEDDING_MODEL_NAME}")
        # Initialize HuggingFace embeddings locally
        self.embeddings = HuggingFaceEmbeddings(
            model_name=Settings.EMBEDDING_MODEL_NAME,
            model_kwargs={'device': 'cpu'}
        )
        self.vector_store_path = Settings.VECTOR_STORE_DIR
        self.db = None
        
        # Load existing index if it exists on disk
        self.load_vector_store()

    def load_vector_store(self) -> bool:
        """
        Loads a pre-existing FAISS vector store index from disk.
        
        Returns:
            bool: True if loaded successfully, False otherwise.
        """
        index_file = self.vector_store_path / "index.faiss"
        if index_file.exists():
            try:
                logger.info(f"Loading existing FAISS index from {self.vector_store_path}")
                self.db = FAISS.load_local(
                    folder_path=str(self.vector_store_path),
                    embeddings=self.embeddings,
                    allow_dangerous_deserialization=True, # Required for loading local pickle-based FAISS index
                    distance_strategy=DistanceStrategy.COSINE
                )
                logger.info("Vector database loaded successfully.")
                return True
            except Exception as e:
                logger.error(f"Error loading FAISS index: {str(e)}")
                self.db = None
        else:
            logger.info("No pre-existing FAISS index found on disk.")
        return False

    def save_vector_store(self) -> None:
        """
        Saves/Persists the current FAISS index to the configured directory.
        """
        if self.db is not None:
            try:
                logger.info(f"Saving FAISS index to {self.vector_store_path}")
                self.db.save_local(str(self.vector_store_path))
                logger.info("Vector database saved to disk.")
            except Exception as e:
                logger.error(f"Failed to save FAISS index: {str(e)}")
                raise e

    def add_documents(self, documents: List[Document]) -> None:
        """
        Adds new chunked documents to the FAISS vector database. If a database
        already exists, the new documents are merged/appended. If not, a new database is created.
        
        Args:
            documents (List[Document]): The chunked documents with metadata.
        """
        if not documents:
            logger.warning("No documents provided to add to vector store.")
            return

        try:
            logger.info(f"Adding {len(documents)} chunks to the vector database...")
            if self.db is None:
                # Create a new index using Cosine Distance strategy
                self.db = FAISS.from_documents(
                    documents=documents,
                    embedding=self.embeddings,
                    distance_strategy=DistanceStrategy.COSINE
                )
            else:
                # Append to existing index
                self.db.add_documents(documents)
            
            # Persist changes to disk
            self.save_vector_store()
            logger.info("Successfully indexed chunks.")
        except Exception as e:
            logger.error(f"Error adding documents to FAISS index: {str(e)}")
            raise e

    def similarity_search(self, query: str, k: int = 4) -> List[Tuple[Document, float]]:
        """
        Performs semantic similarity search for a query and returns matching chunks.
        
        Args:
            query (str): The search phrase / question.
            k (int): Number of top results to return.
            
        Returns:
            List[Tuple[Document, float]]: List of tuples containing (Document, Confidence Score).
        """
        if self.db is None:
            logger.warning("Similarity search attempted on empty vector database.")
            return []
            
        try:
            logger.info(f"Performing similarity search for query: '{query}' (k={k})")
            
            # similarity_search_with_score returns tuples of (Document, score)
            # Under DistanceStrategy.COSINE, FAISS returns "Cosine Distance" (1 - Cosine Similarity)
            # A distance of 0 means perfect similarity, 1 means completely dissimilar.
            raw_results = self.db.similarity_search_with_score(query, k=k)
            
            processed_results = []
            for doc, raw_score in raw_results:
                # Convert Cosine Distance (0 to 2 range) to Cosine Similarity (-1 to 1 range),
                # then normalize to confidence score percentage (0.0 to 1.0)
                # Cosine Similarity = 1.0 - raw_score
                # Let's map it safely so that distance of 0 -> 100% confidence, distance of 1 -> 0% confidence
                confidence_score = max(0.0, min(1.0, 1.0 - float(raw_score)))
                processed_results.append((doc, confidence_score))
                
            return processed_results
            
        except Exception as e:
            logger.error(f"Error during similarity search: {str(e)}")
            raise e

    def clear(self) -> None:
        """
        Wipes the in-memory vector database and deletes the persisted files on disk.
        """
        logger.info("Clearing vector database...")
        self.db = None
        try:
            # Delete FAISS files
            if self.vector_store_path.exists():
                shutil.rmtree(self.vector_store_path)
                # Re-create empty directory
                Settings.initialize_dirs()
            logger.info("Vector database deleted successfully.")
        except Exception as e:
            logger.error(f"Error while clearing vector database files: {str(e)}")
            raise e
