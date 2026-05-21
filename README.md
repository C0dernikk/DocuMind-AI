# DocuMind AI - Full-Stack PDF QA Chatbot using RAG 🧠📄

DocuMind AI is a production-style, full-stack Retrieval-Augmented Generation (RAG) chatbot that enables users to upload multiple PDF files and ask questions about them. The system extracts text page-by-page, partitions it into semantic chunks with metadata tracking, builds a local FAISS vector database using Sentence Transformers, and generates context-aware, hallucination-resistant answers via the Gemini API.

This project is structured modularly to align with software engineering best practices, making it beginner-friendly, deployment-ready, and ideal for interviews.

---

## 🏗️ Architecture & Pipeline Flow

The diagram below details the end-to-end data pipeline, from raw PDF parsing to retrieval and generative answer rendering:

```
[ Upload PDF Files ] 
       │
       ▼
┌───────────────────────────────────────────┐
│              PDF Extraction               │  <-- extracted page-by-page (pypdf)
└───────────────────────────────────────────┘
       │
       ▼
┌───────────────────────────────────────────┐
│            Semantic Chunking              │  <-- recursive splitter (size: 1000, overlap: 200)
└───────────────────────────────────────────┘
       │
       ▼
┌───────────────────────────────────────────┐
│           Embedding Generation            │  <-- local sentence-transformers (all-MiniLM-L6-v2)
└───────────────────────────────────────────┘
       │
       ▼
┌───────────────────────────────────────────┐
│          FAISS Vector Database            │  <-- saved locally in /vectorstore (Cosine distance)
└───────────────────────────────────────────┘
       │
  Query Search (Cosine Similarity Match)
       │
       ▼
┌───────────────────────────────────────────┐
│           Context Extraction              │  <-- Top-k matching contexts retrieved with metadata
└───────────────────────────────────────────┘
       │
       ▼
┌───────────────────────────────────────────┐
│           Zero-Temp Prompting             │  <-- Formulate strict instructions to Gemini LLM
└───────────────────────────────────────────┘
       │
       ▼
┌───────────────────────────────────────────┐
│           Generate Answer & Citations     │  <-- HTML/CSS frontend renders response & matching badges
└───────────────────────────────────────────┘
```

---

## 🛠️ Tech Stack

- **Backend**: Python 3.9+, FastAPI, Uvicorn, Pydantic, Python-Multipart
- **Frontend**: Streamlit, Custom HTML/CSS (Indigo/Dark Theme)
- **Vector Database**: FAISS (Facebook AI Similarity Search - CPU version)
- **Embeddings**: Sentence Transformers (`all-MiniLM-L6-v2` running locally)
- **LLM Engine**: Google Gemini API (`gemini-2.5-flash`) via `langchain-google-genai`
- **RAG Orchestrator**: LangChain (Expression Language LCEL, Prompts, Parsers)
- **PDF Extraction**: PyPDF

---

## 📁 Folder Structure

```
d:/DocuMind AI/
├── app/
│   ├── backend/
│   │   ├── __init__.py
│   │   └── main.py          # FastAPI application server & routes
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py      # App configurations, path parameters & secrets
│   ├── frontend/
│   │   ├── __init__.py
│   │   └── app.py           # Streamlit UI & interactive chat layout
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── llm_chain.py     # Gemini chain setup & anti-hallucination prompts
│   │   ├── pdf_processor.py # PDF text extraction and chunk partitioner
│   │   └── vector_store.py  # Local FAISS index & similarity search handlers
│   └── utils/
│       ├── __init__.py
│       └── logger.py        # System logging configuration
├── assets/
│   └── screenshots/         # Placeholders for application screenshots
├── data/                    # Temporary cache for raw uploaded PDFs
├── vectorstore/             # Persistence folder for FAISS index files
├── requirements.txt         # Package dependencies
├── README.md                # Project documentation
└── .env.example             # Configuration settings template
```

---

## 🚀 Setup & Execution Guide

### Prerequisites
1. Python 3.9 or higher installed.
2. A Gemini API key. You can get one for free from the [Google AI Studio](https://aistudio.google.com/).

### Step 1: Clone or Open the Project
Ensure the project files are located in your workspace directory.

### Step 2: Create a Virtual Environment & Install Dependencies
Open your terminal (PowerShell or Bash) and run:

```bash
# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install required packages
pip install -r requirements.txt
```

### Step 3: Configure Environment Variables
1. Copy the `.env.example` file and rename it to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Open the `.env` file and replace `your_gemini_api_key_here` with your actual Google Gemini API key:
   ```env
   GEMINI_API_KEY=AIzaSyD...
   ```

### Step 4: Run the Backend (FastAPI)
Run the FastAPI backend server using Uvicorn:
```bash
uvicorn app.backend.main:app --reload --host 127.0.0.1 --port 8000
```
You can verify the backend is running by opening [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health) in your browser.

### Step 5: Run the Frontend (Streamlit)
In a new terminal window (with the virtual environment activated), start the Streamlit frontend:
```bash
streamlit run app/frontend/app.py
```
This command will automatically open the web UI in your default browser at [http://localhost:8501](http://localhost:8501).

---

## 🔍 How to Verify the Application

1. **Check System Health**: The sidebar in the Streamlit UI should display a green `Online` status badge.
2. **Upload a PDF**: Drag and drop one or more PDF files into the file uploader and click **🚀 Index Documents**.
3. **Ask a Question**: Type a question about the PDF contents in the chat input. 
4. **Inspect Citations**: Expand the **Citations & Source References** card under the assistant response to see:
   - The specific page numbers and source filenames.
   - The semantic matching/relevance scores (e.g. `94.2% Match`).
   - The exact paragraph snippets retrieved from the PDF.
5. **Anti-Hallucination Guardrail Check**: Ask an unrelated question like *"What is the recipe for baking a chocolate cake?"*. The chatbot will strictly respond: *"I cannot find the answer in the provided documents."*

---

## 🔮 Future Improvements

- **Hybrid Search**: Combine FAISS dense semantic search with BM25 sparse keyword search for better accuracy on technical acronyms.
- **OCR Integration**: Integrate `pdfplumber` or `pytesseract` to extract text from scanned, image-only PDFs.
- **User Authentication**: Add login screens to save conversation histories per user.
- **Cloud Vector DB**: Migrate local FAISS to a cloud service (such as Pinecone or Qdrant) to support enterprise scalability.

---

## ☁️ Deployment Instructions

### Option 1: Streamlit Community Cloud (Recommended for Frontend)
If you package your code to run with an in-memory/direct database without a separate backend, you can host directly on Streamlit Cloud:
1. Push this project folder to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and log in with GitHub.
3. Click "New App", select your repository, branch, and set `app/frontend/app.py` as the entry file.
4. Add your secrets (like `GEMINI_API_KEY`) under **App Settings -> Secrets**.

### Option 2: Render or Railway (For Full-Stack FastAPI + Streamlit)
To deploy the backend and frontend separately:
1. **FastAPI Backend**:
   - Create a web service on Render/Railway.
   - Set the build command: `pip install -r requirements.txt`.
   - Set the start command: `uvicorn app.backend.main:app --host 0.0.0.0 --port $PORT`.
   - Set the environment variable `GEMINI_API_KEY` in the service settings.
2. **Streamlit Frontend**:
   - Create another web service.
   - Set the start command: `streamlit run app/frontend/app.py --server.port $PORT --server.address 0.0.0.0`.
   - Set the environment variable `BACKEND_URL` to point to the FastAPI Render/Railway service URL.
