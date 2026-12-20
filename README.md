# AI Chatbot — Local RAG with Ollama & ChromaDB

A fully local AI chatbot that answers questions using Retrieval-Augmented Generation (RAG). It reads from a local knowledge base, generates embeddings, stores them in ChromaDB, and queries an Ollama LLM — all running on your machine with **no API keys required**.

---

## command to run

```bash
python3 -m uvicorn main:app --reload
```

# to kill the server

```bash
lsof -i :8000
kill -9 12345
```

## How it works

1. **Ingestion**: `ingest.py` reads `.txt` files from `knowledge/`, splits them into chunks, generates embeddings using `nomic-embed-text`, and stores them in `vectordb/`.
2. **Retrieval**: When a question is asked, `rag.py` embeds the question and searches ChromaDB for the top 3 most similar chunks.
3. **Generation**: The retrieved chunks are combined with the question and sent to the `phi` model via Ollama. The model generates an answer based on this context.
4. **Frontend**: `index.html` provides a simple chat interface that communicates with the backend API at `http://localhost:8000/chat`.

## Project Structure

```
ai-chatbot/
│
├── backend/
│   ├── main.py           # FastAPI server with /chat endpoint
│   ├── rag.py            # RAG pipeline (search → retrieve → generate)
│   ├── ingest.py         # Ingests knowledge files into ChromaDB
│   ├── requirements.txt  # Python dependencies
│   └── vectordb/         # ChromaDB storage (auto-created)
│
├── knowledge/
│   ├── faq.txt           # Sample FAQ data
│   ├── product.txt       # Sample product information
│   └── pricing.txt       # Sample pricing details
│
├── frontend/
│   ├── index.html        # Chat UI
│   ├── style.css         # Styling
│   └── script.js         # Frontend logic
│
└── README.md
```

---

## Setup Instructions

### 1. Install Ollama

Download and install Ollama from [https://ollama.com](https://ollama.com).

### 2. Pull the Required Models

Open a terminal and run:

```bash
ollama pull phi
ollama pull nomic-embed-text
```

### 3. Install Python Dependencies

```bash
cd backend
pip install -r requirements.txt
```

### 4. Ingest the Knowledge Base

Make sure Ollama is running, then:

```bash
cd backend
python ingest.py
```

This reads all `.txt` files from the `knowledge/` folder, splits them into chunks, generates embeddings, and stores them in `backend/vectordb/`.

### 5. Start the Backend Server

```bash
cd backend
uvicorn main:app --reload
```

The API will be available at **http://localhost:8000**.

### 6. Open the Frontend

Open `frontend/index.html` in your browser (double-click the file or use a local server).

---

## API Endpoints

| Method | Endpoint | Description                                     |
| ------ | -------- | ----------------------------------------------- |
| GET    | `/`      | Health check — returns status message           |
| POST   | `/chat`  | Send a question, receive a RAG-generated answer |

### POST `/chat` — Example

**Request:**

```json
{
  "question": "What plans are available?"
}
```

**Response:**

```json
{
  "answer": "SmartHome Hub offers three plans: Basic ($9.99/month), Pro ($19.99/month), and Enterprise ($49.99/month)..."
}
```

---

## Configuration

| Setting         | Default            | How to Change                                      |
| --------------- | ------------------ | -------------------------------------------------- |
| LLM model       | `phi`              | Set the `OLLAMA_MODEL` environment variable        |
| Embedding model | `nomic-embed-text` | Edit `EMBEDDING_MODEL` in `ingest.py` and `rag.py` |
| Chunk size      | 500                | Edit `CHUNK_SIZE` in `ingest.py`                   |
| Top-K results   | 3                  | Edit `TOP_K` in `rag.py`                           |

---

## Adding Your Own Data

1. Add `.txt` files to the `knowledge/` folder.
2. Re-run the ingestion script:
   ```bash
   cd backend
   python ingest.py
   ```
3. Restart the backend server.

---

## Tech Stack

- **Backend:** Python, FastAPI, LangChain, ChromaDB, Ollama
- **Frontend:** HTML, CSS, Vanilla JavaScript
- **LLM:** Ollama (runs locally — no API keys needed)
# RAG-model-idarpan
