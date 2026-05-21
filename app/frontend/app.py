import streamlit as st
import requests
import os
from pathlib import Path
from typing import List, Dict, Any

# ==============================================================================
# PIPELINE STEP: STREAMLIT FRONTEND & INTERACTIVE UI
# ------------------------------------------------------------------------------
# We implement the frontend using Streamlit, augmented with custom CSS styling to
# achieve a premium, modern, glassmorphic look. 
# The UI connects directly to the FastAPI backend to keep state clean and separated.
# It supports drag-and-drop files, live parameter adjustments (chunk size/overlap),
# scrollable chat history, and interactive citations with relevance scores.
# ==============================================================================

# Page Configuration
st.set_page_config(
    page_title="DocuMind AI - PDF RAG Chatbot",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Backend API Configuration
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")

# Custom CSS for Premium Design & Aesthetics
# We inject global CSS to override Streamlit defaults, adding gradients, glassmorphism,
# custom fonts, and beautiful animated elements.
st.markdown("""
<style>
    /* Global Styles */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Plus+Jakarta+Sans:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    h1, h2, h3 {
        font-family: 'Outfit', sans-serif;
        font-weight: 800;
    }

    /* Main Container Customization */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #020617 100%);
        color: #f8fafc;
    }
    
    /* Header Gradient Text */
    .main-title {
        background: linear-gradient(90deg, #38bdf8 0%, #818cf8 50%, #c084fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3.2rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
        letter-spacing: -1px;
    }
    
    .subtitle {
        color: #94a3b8;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }

    /* Glassmorphic Cards (Sidebar & Main Cards) */
    [data-testid="stSidebar"] {
        background: rgba(15, 23, 42, 0.7) !important;
        backdrop-filter: blur(12px);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    .glass-card {
        background: rgba(30, 41, 59, 0.45);
        backdrop-filter: blur(8px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.3);
    }

    /* Badge & Scores styling */
    .badge {
        display: inline-block;
        padding: 0.25rem 0.6rem;
        font-size: 0.75rem;
        font-weight: 600;
        border-radius: 30px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .badge-success {
        background: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    
    .badge-warning {
        background: rgba(245, 158, 11, 0.15);
        color: #fbbf24;
        border: 1px solid rgba(245, 158, 11, 0.3);
    }
    
    .badge-info {
        background: rgba(59, 130, 246, 0.15);
        color: #60a5fa;
        border: 1px solid rgba(59, 130, 246, 0.3);
    }

    /* Chat bubble enhancements */
    .chat-bubble {
        padding: 1.25rem;
        border-radius: 16px;
        margin-bottom: 1rem;
        border: 1px solid rgba(255, 255, 255, 0.05);
        animation: fadeIn 0.4s ease-in-out;
    }
    
    .chat-user {
        background: rgba(99, 102, 241, 0.15);
        border-color: rgba(99, 102, 241, 0.25);
    }
    
    .chat-assistant {
        background: rgba(30, 41, 59, 0.6);
    }
    
    /* Animation definition */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    /* Buttons Customization */
    .stButton>button {
        background: linear-gradient(135deg, #4f46e5 0%, #3b82f6 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.5rem 1.5rem !important;
        font-weight: 600 !important;
        transition: all 0.2s ease-in-out !important;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.4) !important;
    }
    
    /* Alert details customization */
    .stAlert {
        border-radius: 12px !important;
    }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# Backend Communication Helpers
# ------------------------------------------------------------------------------
def check_backend_health() -> Dict[str, Any]:
    """Queries the backend /health API endpoint to determine connection state."""
    try:
        response = requests.get(f"{BACKEND_URL}/health", timeout=3)
        if response.status_code == 200:
            return response.json()
    except Exception:
        pass
    return {"status": "offline", "gemini_api_configured": False, "vector_store_active": False, "total_documents_cached": 0}

def upload_files_to_backend(files: List[Any], chunk_size: int, chunk_overlap: int) -> Dict[str, Any]:
    """Sends raw PDF binary objects to the backend /upload endpoint."""
    files_payload = []
    for f in files:
        # Create standard multipart tuple: (param_name, (filename, file_bytes, content_type))
        files_payload.append(("files", (f.name, f.read(), "application/pdf")))
        
    try:
        response = requests.post(
            f"{BACKEND_URL}/upload",
            files=files_payload,
            params={"chunk_size": chunk_size, "chunk_overlap": chunk_overlap},
            timeout=180 # Longer timeout for processing embedding pipeline
        )
        return response.json()
    except Exception as e:
        return {"error": f"Failed to upload files: {str(e)}"}

def query_backend_rag(question: str, k: int) -> Dict[str, Any]:
    """Queries the backend /query endpoint with a user question."""
    try:
        response = requests.post(
            f"{BACKEND_URL}/query",
            json={"question": question, "k": k},
            timeout=60
        )
        if response.status_code == 200:
            return response.json()
        else:
            detail = response.json().get("detail", "Unknown server error")
            return {"error": detail}
    except Exception as e:
        return {"error": f"Failed to connect to backend api: {str(e)}"}

def clear_backend_data() -> bool:
    """Wipes backend file data and FAISS index via /clear endpoint."""
    try:
        response = requests.post(f"{BACKEND_URL}/clear", timeout=10)
        return response.status_code == 200
    except Exception:
        return False

# ------------------------------------------------------------------------------
# Session State Initialization
# ------------------------------------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Fetch active health statistics from backend API
health = check_backend_health()

# ==============================================================================
# UI DESIGN - SIDEBAR
# ==============================================================================
with st.sidebar:
    st.markdown("<h2 style='text-align: center; color: #818cf8; margin-top:0;'>🧠 DocuMind AI</h2>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #94a3b8; font-size:0.9rem;'>Production RAG Chatbot</p>", unsafe_allow_html=True)
    st.markdown("<hr style='border-color: rgba(255,255,255,0.05); margin-top: 0.5rem; margin-bottom: 1.5rem;'>", unsafe_allow_html=True)

    # 1. Health Status Card
    st.markdown("### 🟢 System Status")
    with st.container():
        # Render a glassmorphic status block
        status_html = ""
        if health["status"] == "healthy":
            status_html += "<div><b>API Status:</b> <span class='badge badge-success'>Online</span></div>"
            if health["gemini_api_configured"]:
                status_html += "<div style='margin-top:5px;'><b>Gemini API:</b> <span class='badge badge-success'>Ready</span></div>"
            else:
                status_html += "<div style='margin-top:5px;'><b>Gemini API:</b> <span class='badge badge-warning'>Key Missing</span></div>"
                
            if health["vector_store_active"]:
                status_html += f"<div style='margin-top:5px;'><b>Vector Index:</b> <span class='badge badge-success'>Active ({health['total_documents_cached']} PDFs)</span></div>"
            else:
                status_html += "<div style='margin-top:5px;'><b>Vector Index:</b> <span class='badge badge-info'>Empty</span></div>"
        else:
            status_html += "<div><b>API Status:</b> <span class='badge badge-warning' style='background: rgba(239, 68, 68, 0.15); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.3);'>Offline</span></div>"
            status_html += "<div style='margin-top:8px; font-size: 0.8rem; color: #f87171;'>FastAPI backend is offline. Run: <code>uvicorn app.backend.main:app --reload</code> to start.</div>"
            
        st.markdown(f"<div class='glass-card' style='padding: 1rem;'>{status_html}</div>", unsafe_allow_html=True)

    # 2. PDF Document Uploader
    st.markdown("### 📂 Upload documents")
    uploaded_files = st.file_uploader(
        "Upload one or multiple PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_uploader",
        help="Drag and drop PDFs to extract text, chunk, embed, and store in FAISS."
    )
    
    # Process files if uploaded and button is clicked
    if uploaded_files:
        upload_btn = st.button("🚀 Index Documents", use_container_width=True)
        if upload_btn:
            if health["status"] == "offline":
                st.error("Cannot index: FastAPI backend is offline.")
            else:
                with st.spinner("Extracting text and generating embeddings..."):
                    result = upload_files_to_backend(
                        files=uploaded_files,
                        chunk_size=st.session_state.get("param_chunk_size", 1000),
                        chunk_overlap=st.session_state.get("param_chunk_overlap", 200)
                    )
                    if "error" in result:
                        st.error(result["error"])
                    else:
                        st.success(f"Success! Indexed {result['total_chunks_indexed']} chunks.")
                        # Force refresh health stats
                        st.rerun()

    # 3. Parameters Customization
    with st.expander("⚙️ RAG Configuration", expanded=False):
        chunk_size = st.slider(
            "Chunk Size (Characters)",
            min_value=200,
            max_value=2000,
            value=1000,
            step=100,
            key="param_chunk_size",
            help="Maximum size of each text segment."
        )
        chunk_overlap = st.slider(
            "Chunk Overlap (Characters)",
            min_value=0,
            max_value=500,
            value=200,
            step=50,
            key="param_chunk_overlap",
            help="Overlap size between contiguous text segments. Ensures context bridging is saved."
        )
        top_k = st.slider(
            "Retrieve Chunks (k)",
            min_value=1,
            max_value=10,
            value=4,
            key="param_top_k",
            help="Number of highly similar text blocks to feed to the LLM."
        )

    # 4. Clear/Wipe Session
    st.markdown("<div style='margin-top: 2rem;'></div>", unsafe_allow_html=True)
    clear_btn = st.button("🗑️ Reset Database & Chat", use_container_width=True, type="secondary")
    if clear_btn:
        if clear_backend_data():
            st.session_state.chat_history = []
            st.success("Session wiped!")
            st.rerun()
        else:
            # Fallback if offline
            st.session_state.chat_history = []
            st.warning("Chat wiped locally, but backend could not be reached to clear vector index.")

# ==============================================================================
# UI DESIGN - MAIN APP PANEL
# ==============================================================================
# Header Layout
st.markdown("<h1 class='main-title'>DocuMind AI</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Ask questions and receive context-aware, hallucination-resistant answers with visual citations.</p>", unsafe_allow_html=True)

# Warning if Gemini Key is Missing
if health["status"] == "healthy" and not health["gemini_api_configured"]:
    st.warning("⚠️ **GEMINI_API_KEY is not configured.** You can search indexed files locally and retrieve matching chunks, but generative answers will be disabled until you specify the API key in the `.env` file.")

# Check for Empty State
if not health["vector_store_active"]:
    # Beautiful welcome guide explaining RAG pipeline stages
    st.markdown("""
    <div class='glass-card'>
        <h3>👋 Welcome to DocuMind AI!</h3>
        <p>No documents have been indexed yet. Please upload and index PDF documents in the sidebar to get started.</p>
        <h4 style="margin-top: 1.5rem; color:#818cf8;">How Retrieval-Augmented Generation (RAG) works here:</h4>
        <div style="display: flex; gap: 1.5rem; flex-wrap: wrap; margin-top: 1rem;">
            <div style="flex: 1; min-width: 250px; background: rgba(255,255,255,0.02); padding: 1rem; border-radius: 12px; border: 1px solid rgba(255,255,255,0.03);">
                <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">📄 1. PDF Parsing</div>
                <div style="color: #94a3b8; font-size: 0.9rem;">Your PDFs are uploaded to FastAPI and read page-by-page to accurately extract raw text and maintain page numbers.</div>
            </div>
            <div style="flex: 1; min-width: 250px; background: rgba(255,255,255,0.02); padding: 1rem; border-radius: 12px; border: 1px solid rgba(255,255,255,0.03);">
                <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">✂️ 2. Semantic Chunking</div>
                <div style="color: #94a3b8; font-size: 0.9rem;">Text is split into smaller chunks (e.g. 1000 chars) with overlap (e.g. 200 chars) to prevent context fragmentation.</div>
            </div>
            <div style="flex: 1; min-width: 250px; background: rgba(255,255,255,0.02); padding: 1rem; border-radius: 12px; border: 1px solid rgba(255,255,255,0.03);">
                <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">📊 3. FAISS Embedding</div>
                <div style="color: #94a3b8; font-size: 0.9rem;">A local Sentence Transformer converts chunks to vector embeddings, stored locally in a FAISS vector database.</div>
            </div>
            <div style="flex: 1; min-width: 250px; background: rgba(255,255,255,0.02); padding: 1rem; border-radius: 12px; border: 1px solid rgba(255,255,255,0.03);">
                <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">🤖 4. LLM QA Synthesis</div>
                <div style="color: #94a3b8; font-size: 0.9rem;">When you ask a question, we extract relevant chunks and feed them to the Gemini API with strict instruction rules.</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
else:
    # ------------------------------------------------------------------------------
    # Chat History Rendering
    # ------------------------------------------------------------------------------
    for message in st.session_state.chat_history:
        role = message["role"]
        content = message["content"]
        
        # User message
        if role == "user":
            st.markdown(f"""
            <div class="chat-bubble chat-user">
                <span style="font-weight: 600; color: #a5b4fc; font-size:0.85rem; display:block; margin-bottom:4px;">👤 YOU</span>
                <div>{content}</div>
            </div>
            """, unsafe_allow_html=True)
        # Assistant response
        else:
            st.markdown(f"""
            <div class="chat-bubble chat-assistant">
                <span style="font-weight: 600; color: #818cf8; font-size:0.85rem; display:block; margin-bottom:4px;">🧠 DOCUMIND AI</span>
                <div>{content}</div>
            </div>
            """, unsafe_allow_html=True)
            
            # If citations exist, render them inside an expander
            if "sources" in message and message["sources"]:
                with st.expander("🔍 Citations & Source References", expanded=False):
                    cols = st.columns(len(message["sources"]))
                    for idx, src in enumerate(message["sources"]):
                        with cols[idx]:
                            # Color badge based on confidence level
                            score_pct = src["confidence"]
                            badge_class = "badge-success" if score_pct >= 0.7 else ("badge-info" if score_pct >= 0.5 else "badge-warning")
                            
                            st.markdown(f"""
                            <div style="background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.04); border-radius: 8px; padding: 0.75rem; margin-bottom: 0.5rem; height: 100%;">
                                <div style="font-size:0.8rem; font-weight:600; color:#818cf8; text-overflow:ellipsis; overflow:hidden; white-space:nowrap;" title="{src['filename']}">📄 {src['filename']}</div>
                                <div style="display:flex; justify-content:space-between; margin-top:5px; font-size:0.75rem; color:#94a3b8;">
                                    <span>Page {src['page_number']}</span>
                                    <span class="badge {badge_class}">{score_pct:.1%} Match</span>
                                </div>
                                <hr style="border-color: rgba(255,255,255,0.03); margin: 6px 0;">
                                <div style="font-size:0.75rem; color:#cbd5e1; height: 80px; overflow-y:auto; line-height:1.3; font-style:italic;">
                                    "... {src['content'][:250]} ..."
                                </div>
                            </div>
                            """, unsafe_allow_html=True)

    # ------------------------------------------------------------------------------
    # Chat Input Form
    # ------------------------------------------------------------------------------
    # st.chat_input creates an input box at the bottom of the page
    user_query = st.chat_input("Ask a question about the uploaded PDFs...")
    
    if user_query:
        # 1. Immediately append and display the user query in the chat
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        st.markdown(f"""
        <div class="chat-bubble chat-user">
            <span style="font-weight: 600; color: #a5b4fc; font-size:0.85rem; display:block; margin-bottom:4px;">👤 YOU</span>
            <div>{user_query}</div>
        </div>
        """, unsafe_allow_html=True)
        
        # 2. Query the backend RAG pipeline with loader indicator
        with st.spinner("Analyzing document context and synthesizing answer..."):
            result = query_backend_rag(
                question=user_query,
                k=st.session_state.get("param_top_k", 4)
            )
            
            if "error" in result:
                st.error(f"Error querying RAG backend: {result['error']}")
            else:
                answer = result["answer"]
                sources = result["sources"]
                
                # 3. Add reply to chat history
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })
                
                # 4. Rerun to render conversation history including the new message
                st.rerun()
