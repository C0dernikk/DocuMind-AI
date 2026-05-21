# DocuMind AI - Project Description & Local Execution Guide 🚀

DocuMind AI is an enterprise-grade, full-stack Retrieval-Augmented Generation (RAG) system. It enables users to upload multiple PDF files and interact with their content in a conversational, hallucination-resistant chat interface.

This guide provides a comprehensive overview of the project's design, file modules, and step-by-step local running instructions customized for Windows.

---

## 🏗️ 1. Project Overview & Features

DocuMind AI works by breaking down PDFs into manageable semantic text segments, embedding those segments into numerical vectors, storing them in a local FAISS index, and querying them using the Gemini LLM.

### Key Features
- **Page-Level Source Citation**: Keeps track of the exact page numbers, filenames, and chunk indices for every piece of retrieved context.
- **Strict Anti-Hallucination Guardrails**: Employs prompt engineering that forces the Gemini LLM to respond with a fallback phrase if the answer is missing from the uploaded PDFs.
- **Local Embedding Execution**: Performs vector math locally on the CPU using the `all-MiniLM-L6-v2` Sentence Transformer, eliminating network delay and API cost.
- **Dynamic Config Sidebar**: Allows users to dynamically change chunk size, chunk overlap, and retrieval size ($k$) during runtime.
- **Reset Options**: Wipes session states, data caches, and FAISS database tables instantly.
- **Premium UI Aesthetics**: Custom-styled dark/indigo theme with animations, file cards, confidence percentage badges, and scrollable chat bubbles.

---

## 📂 2. File-by-File Module Explanation

To keep this codebase interview-ready and maintainable, the project uses a modular folder structure:

*   **`app/config/settings.py`**: Reads `.env` configuration values, verifies API key variables, and initializes temporary caching folders.
*   **`app/utils/logger.py`**: Formats console prints with timestamps, log levels, and calling modules.
*   **`app/rag/pdf_processor.py`**: Uses `pypdf` to extract raw text page-by-page. Implements a `RecursiveCharacterTextSplitter` to chunk pages while preserving metadata keys.
*   **`app/rag/vector_store.py`**: Initializes the FAISS index database using cosine distance metrics and local HuggingFace embeddings. Converts distances into similarity percentages.
*   **`app/rag/llm_chain.py`**: Orchestrates `langchain-google-genai` and prompt templates. Sanitizes inputs and formats source documents into context text blocks.
*   **`app/backend/main.py`**: Sets up FastAPI routes, enables CORS rules, and exposes endpoints: `/health`, `/upload`, `/query`, and `/clear`.
*   **`app/frontend/app.py`**: Embeds CSS stylesheets into Streamlit. Coordinates uploader states, chat loops, sidebar parameters, and citation panels.

---

## 💻 3. Step-by-Step Local Run Guide (Windows)

> [!IMPORTANT]
> **Required Execution Directory**:
> All subsequent commands in both options must be run from the **project root directory**:
> - **PowerShell / CMD**: `d:\DocuMind AI`
> - **Git Bash**: `/d/DocuMind AI`
>
> If you open new windows or tabs, always make sure you navigate to this directory before activating the virtual environment or launching servers.

Follow these instructions to start the backend and frontend servers using **PowerShell / Command Prompt** or **Git Bash**:

---

### Option A: Running with PowerShell or Command Prompt

#### Step 3.1: Open PowerShell / CMD
Open your terminal and navigate to the project directory:
```powershell
d:
cd "d:\DocuMind AI"
```

#### Step 3.2: Activate the Virtual Environment
Activate the venv with:
```powershell
.\venv\Scripts\activate
```
*(Your terminal prefix should change to `(venv)` to indicate the virtual environment is active.)*

#### Step 3.3: Verify Environment Variables
Confirm your API key is correctly written in the `.env` file at the root directory:
```powershell
Get-Content .env
```
Ensure you see a line similar to: `GEMINI_API_KEY=AIzaSyBa0Af80K04fCfiM8uDUt2Gl7dM_2wpA_M`

#### Step 3.4: Launch the FastAPI Backend
Start the backend web server:
```powershell
uvicorn app.backend.main:app --reload --host 127.0.0.1 --port 8000
```

#### Step 3.5: Launch the Streamlit Frontend (In a New Terminal Window)
Open a **second PowerShell window**, navigate to the project root, activate the virtual environment, and start Streamlit:
```powershell
d:
cd "d:\DocuMind AI"
.\venv\Scripts\activate
streamlit run app/frontend/app.py
```

---

### Option B: Running with Git Bash

#### Step 3.1: Open Git Bash
Open Git Bash and navigate to the project directory:
```bash
cd "/d/DocuMind AI"
```

#### Step 3.2: Activate the Virtual Environment
In Git Bash, you use the `source` command to activate Windows virtual environments:
```bash
source venv/Scripts/activate
```
*(Your terminal prefix should change to `(venv)` to indicate the virtual environment is active.)*

#### Step 3.3: Verify Environment Variables
Verify that the `.env` file has the correct API key:
```bash
cat .env
```

#### Step 3.4: Launch the FastAPI Backend
Start the backend web server:
```bash
uvicorn app.backend.main:app --reload --host 127.0.0.1 --port 8000
```

#### Step 3.5: Launch the Streamlit Frontend (In a New Terminal Window)
Open a **second Git Bash window**, navigate to the project root, activate the virtual environment, and start Streamlit:
```bash
cd "/d/DocuMind AI"
source venv/Scripts/activate
streamlit run app/frontend/app.py
```

---

## 🔍 4. How to Test and Verify the App

Once both windows are running, follow these steps to verify full-stack operation:

1.  **Sidebar Status**: Ensure the **System Status** card shows green badges: `API Status: Online`, `Gemini API: Ready`, and `Vector Index: Empty`.
2.  **Upload Documents**:
    *   Find any PDF document.
    *   Drag and drop it into the uploader area in the sidebar.
    *   Click **🚀 Index Documents**.
    *   The spinner will show indexing progress, and once complete, a green success message will detail the number of indexed text chunks. The status card will update to `Vector Index: Active`.
3.  **Conversation**:
    *   Ask a specific question based on the content of the uploaded PDF in the bottom chat bar.
    *   The assistant will reply with a context-rich response.
    *   Expand the **🔍 Citations & Source References** container beneath the reply to review the specific filename, page number, confidence match rate (e.g. `95.4% Match`), and the verbatim text snippet used.
4.  **Anti-Hallucination Guardrail Check**:
    *   Ask an unrelated query (e.g., *"What is the standard weight of a soccer ball?"*).
    *   Because the context is missing from the PDF, the chatbot will strictly output:
        `I cannot find the answer in the provided documents.`
5.  **Reset**:
    *   Click **🗑️ Reset Database & Chat** in the sidebar.
    *   Verify that your chat history is cleared, all cached files in `data/` are deleted, and the vector index reverts to `Empty`.

---

## 🛠️ 5. Troubleshooting Common Issues

### 1. `ModuleNotFoundError: No module named '...'`
Ensure you have activated the virtual environment (`.\venv\Scripts\activate`) before running uvicorn or streamlit commands.

### 2. Port `8000` or `8501` is Already in Use
If another service is running on those ports, you can specify alternative ports when launching:
- **FastAPI**: `uvicorn app.backend.main:app --reload --port 8080`
- **Streamlit**: `streamlit run app/frontend/app.py --server.port 8502`
*(If you change the backend port, make sure to update the `BACKEND_URL` or `BACKEND_PORT` variable inside your `.env` file.)*

### 3. Missing API Key Warn Alert
If the sidebar states `Gemini API: Key Missing`, check that the name of the file is exactly `.env` (not `.env.txt` or `.env.example`) and resides directly in `d:\DocuMind AI`.
