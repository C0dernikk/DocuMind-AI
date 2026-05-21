import os
from typing import List, Dict, Any, Tuple
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from app.utils.logger import get_logger
from app.config.settings import Settings

# Initialize logger
logger = get_logger("llm_chain")

# ==============================================================================
# RAG PIPELINE STEP 5 & 6: GENERATIVE ANSWER FORMULATION & ANTI-HALLUCINATION
# ------------------------------------------------------------------------------
# 1. API Validation: We load the Gemini model. If the GEMINI_API_KEY is not set,
#    we block queries with a friendly diagnostic alert.
# 2. Temperature Tuning: We use temperature=0.0. In AI models, higher temperature
#    increases creativity. For RAG, we want strict factuality, so a temperature of 0
#    forces the model to choose the most mathematically probable words.
# 3. System Prompt Engineering: We implement a rigid instruction template. The LLM 
#    is instructed to look ONLY at the retrieved snippets. If it cannot find the 
#    answer, it MUST reply with a preset failure phrase instead of fabricating facts.
# ==============================================================================

class QAChainManager:
    def __init__(self) -> None:
        """
        Initializes the Gemini LLM and prepares the Prompt Templates.
        """
        api_key = Settings.GEMINI_API_KEY
        if not api_key:
            logger.error("GEMINI_API_KEY environment variable is missing.")
            self.llm = None
            return
            
        try:
            logger.info(f"Initializing Gemini LLM model: {Settings.LLM_MODEL} with temperature=0")
            # Initialize ChatGoogleGenerativeAI with strict zero temperature
            self.llm = ChatGoogleGenerativeAI(
                model=Settings.LLM_MODEL,
                google_api_key=api_key,
                temperature=0.0,
                max_output_tokens=2048
            )
        except Exception as e:
            logger.error(f"Failed to initialize ChatGoogleGenerativeAI: {str(e)}")
            self.llm = None

        # Build our custom Chat Prompt Template.
        # System instructions define the LLM persona, boundaries, and formatting rules.
        # Human input feeds the raw retrieved text snippets along with the user's question.
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", 
             "You are DocuMind AI, an expert assistant that answers questions based strictly on uploaded PDF documents.\n\n"
             "CRITICAL INSTRUCTIONS FOR ACCURACY (ANTI-HALLUCINATION):\n"
             "1. Answer the question using ONLY the provided text snippets in the 'CONTEXT' section.\n"
             "2. If the answer cannot be found in the CONTEXT, you MUST say exactly: 'I cannot find the answer in the provided documents.'\n"
             "3. Do NOT make up any facts, do NOT use external knowledge, and do NOT assume or extrapolate details not explicitly present in the CONTEXT.\n"
             "4. Keep your response professional, structured, and factual. Use bullet points or markdown tables where appropriate.\n"
             "5. Make your answer direct and reference page numbers or files if they help make the response clear."
            ),
            ("human", 
             "CONTEXT:\n"
             "----------------------\n"
             "{context}\n"
             "----------------------\n\n"
             "QUESTION: {question}\n\n"
             "ANSWER:"
            )
        ])
        
        # Define a clean output parser
        self.output_parser = StrOutputParser()

    def is_ready(self) -> bool:
        """
        Checks if the LLM is initialized and ready to receive queries.
        """
        return self.llm is not None

    def _format_context(self, matched_docs: List[Tuple[Document, float]]) -> str:
        """
        Formats retrieved documents and similarity scores into a clean XML-like
        structure that the LLM can parse easily.
        """
        formatted_blocks = []
        for idx, (doc, score) in enumerate(matched_docs):
            filename = doc.metadata.get("filename", "Unknown File")
            page_num = doc.metadata.get("page_number", "Unknown Page")
            chunk_id = doc.metadata.get("chunk_id", f"chunk_{idx}")
            
            block = (
                f"Source Document: {filename}\n"
                f"Page Number: {page_num}\n"
                f"Chunk ID: {chunk_id}\n"
                f"Relevance Score: {score:.2%}\n"
                f"Content:\n{doc.page_content}\n"
                f"----------------------------------------"
            )
            formatted_blocks.append(block)
            
        return "\n\n".join(formatted_blocks)

    def generate_answer(self, question: str, matched_docs: List[Tuple[Document, float]]) -> Dict[str, Any]:
        """
        Combines retrieved documents and question, sends them to Gemini LLM,
        and returns the generated text alongside citation references.
        
        Args:
            question (str): User's input question.
            matched_docs (List[Tuple[Document, float]]): Retrieved contexts from similarity search.
            
        Returns:
            Dict[str, Any]: Dictionary containing "answer" (str) and "sources" (list of dicts).
        """
        if not self.is_ready():
            return {
                "answer": "Error: Gemini API Key is missing. Please create a `.env` file at the project root with `GEMINI_API_KEY=your_key` to enable generative replies.",
                "sources": []
            }
            
        if not matched_docs:
            return {
                "answer": "No documents have been indexed yet. Please upload one or more PDFs first in the sidebar.",
                "sources": []
            }
            
        try:
            # 1. Format the context from retrieved chunks
            context_str = self._format_context(matched_docs)
            
            # 2. Construct the pipeline using LCEL (LangChain Expression Language)
            # chain = prompt | llm | output_parser
            chain = self.prompt | self.llm | self.output_parser
            
            logger.info("Sending query and formatted context to Gemini API...")
            
            # 3. Invoke LLM chain
            answer = chain.invoke({
                "context": context_str,
                "question": question
            })
            
            # 4. Extract citations for frontend rendering
            sources = []
            for doc, score in matched_docs:
                sources.append({
                    "filename": doc.metadata.get("filename", "Unknown File"),
                    "page_number": doc.metadata.get("page_number", 0),
                    "chunk_id": doc.metadata.get("chunk_id", "Unknown ID"),
                    "confidence": score,
                    "content": doc.page_content
                })
                
            return {
                "answer": answer.strip(),
                "sources": sources
            }
            
        except Exception as e:
            logger.error(f"Error executing LangChain QA generation: {str(e)}")
            return {
                "answer": f"An error occurred while generating the answer: {str(e)}",
                "sources": []
            }
