import os
import uuid
from typing import List
from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.utils.logger import get_logger
from app.config.settings import Settings

# Initialize logger
logger = get_logger("pdf_processor")

# ==============================================================================
# RAG PIPELINE STEP 1 & 2: PDF TEXT EXTRACTION & METADATA-AWARE CHUNKING
# ------------------------------------------------------------------------------
# 1. Extraction: We read the PDF file page-by-page using pypdf. Reading page-by-page 
#    is essential to accurately map text segments back to their original page source.
# 2. Chunking: Large documents cannot be fed directly to vector databases or LLMs due 
#    to token limits. We split text into overlapping chunks using a recursive splitter.
#    Overlapping ensures that context bridging paragraphs isn't lost.
# 3. Metadata Tracking: Each chunk gets tagged with its source filename, page number, 
#    and a unique chunk ID, which is critical for citation display.
# ==============================================================================

class PDFProcessor:
    @staticmethod
    def extract_text_and_metadata(file_path: Path) -> List[Document]:
        """
        Reads a PDF file page by page, extracts the raw text, and packages
        it into standard LangChain Document objects with page-level metadata.
        
        Args:
            file_path (Path): Path to the PDF document.
            
        Returns:
            List[Document]: List of documents, each representing one page.
        """
        filename = file_path.name
        logger.info(f"Extracting text from: {filename}")
        
        documents = []
        try:
            reader = PdfReader(file_path)
            total_pages = len(reader.pages)
            
            for page_idx in range(total_pages):
                page = reader.pages[page_idx]
                page_num = page_idx + 1 # 1-indexed for reader friendliness
                text = page.extract_text()
                
                if not text:
                    logger.warning(f"No text extracted from page {page_num} of {filename}. It might be scanned/image-based.")
                    text = ""
                
                # Strip leading/trailing whitespaces and standardise spacing
                text = text.strip()
                
                # We save each page as a single LangChain Document with metadata
                doc = Document(
                    page_content=text,
                    metadata={
                        "filename": filename,
                        "page_number": page_num,
                        "total_pages": total_pages
                    }
                )
                documents.append(doc)
                
            logger.info(f"Extracted {len(documents)} pages from {filename}")
            
        except Exception as e:
            logger.error(f"Error extracting PDF text from {filename}: {str(e)}")
            raise e
            
        return documents

    @staticmethod
    def chunk_documents(
        documents: List[Document], 
        chunk_size: int = Settings.DEFAULT_CHUNK_SIZE, 
        chunk_overlap: int = Settings.DEFAULT_CHUNK_OVERLAP
    ) -> List[Document]:
        """
        Splits a list of page-level documents into smaller, overlapping chunks.
        Applies chunking page-by-page to preserve accurate page number metadata.
        
        Args:
            documents (List[Document]): The extracted pages.
            chunk_size (int): Max character length of a single chunk.
            chunk_overlap (int): Overlap size between adjacent chunks.
            
        Returns:
            List[Document]: A list of chunked documents with precise metadata tracking.
        """
        logger.info(f"Chunking {len(documents)} pages (Size: {chunk_size}, Overlap: {chunk_overlap})")
        
        # RecursiveCharacterTextSplitter splits by paragraphs, then sentences, then words
        # to preserve textual structure (semantic integrity) as much as possible.
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        chunked_docs = []
        
        for doc in documents:
            # Skip empty pages to avoid creating empty vectors
            if not doc.page_content.strip():
                continue
                
            # Split the single page text into smaller blocks
            page_chunks = text_splitter.split_text(doc.page_content)
            
            for chunk_idx, chunk_text in enumerate(page_chunks):
                # Unique chunk ID formulation: filename_page_chunkIndex
                filename_clean = doc.metadata["filename"].replace(" ", "_")
                chunk_id = f"{filename_clean}_p{doc.metadata['page_number']}_c{chunk_idx}"
                
                # Create a new Document for the chunk, inheriting parent metadata
                chunk_doc = Document(
                    page_content=chunk_text,
                    metadata={
                        "filename": doc.metadata["filename"],
                        "page_number": doc.metadata["page_number"],
                        "chunk_id": chunk_id,
                        "chunk_index": chunk_idx,
                        "total_pages": doc.metadata["total_pages"]
                    }
                )
                chunked_docs.append(chunk_doc)
                
        logger.info(f"Generated {len(chunked_docs)} semantic text chunks.")
        return chunked_docs
