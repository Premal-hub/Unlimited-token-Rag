"""
ingest.py — Knowledge Base Ingestion Script

This script reads all .txt files from the 'knowledge' folder,
splits them into smaller chunks, generates embeddings using
Ollama's nomic-embed-text model, and stores the vectors in
a ChromaDB database for later retrieval.

Usage:
    python ingest.py
"""

import os
import glob
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────

# Path to the folder containing knowledge-base text files
KNOWLEDGE_DIR = os.path.join(os.path.dirname(__file__), "..", "knowledge")

# Path where the ChromaDB vector database will be stored
VECTORDB_DIR = os.path.join(os.path.dirname(__file__), "vectordb")

# Embedding model served by Ollama
EMBEDDING_MODEL = "nomic-embed-text"

# Chunk settings for the text splitter
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def load_documents(knowledge_dir: str):
    """
    Load every .txt file from the knowledge directory and
    return a flat list of LangChain Document objects.
    """
    documents = []
    # Find all .txt files in the knowledge folder
    txt_files = glob.glob(os.path.join(knowledge_dir, "*.txt"))

    if not txt_files:
        print(f"⚠️  No .txt files found in: {knowledge_dir}")
        return documents

    for file_path in txt_files:
        print(f"📄 Loading: {file_path}")
        loader = TextLoader(file_path, encoding="utf-8")
        documents.extend(loader.load())

    print(f"✅ Loaded {len(documents)} document(s) in total.\n")
    return documents


def split_documents(documents):
    """
    Split documents into smaller chunks so each chunk fits
    within the embedding model's context window and provides
    focused, retrievable pieces of information.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)
    print(f"🔪 Split into {len(chunks)} chunk(s).\n")
    return chunks


def create_vector_store(chunks):
    """
    Generate embeddings for each chunk using the Ollama
    embedding model and persist them in a ChromaDB database.
    """
    print(f"🧠 Generating embeddings with model: {EMBEDDING_MODEL}")
    print(f"💾 Storing vectors in: {VECTORDB_DIR}\n")

    # Initialise the Ollama embedding function
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    # Create (or overwrite) the Chroma vector store
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=VECTORDB_DIR,
    )

    print("✅ Vector database created and persisted successfully!")
    return vectorstore


# ──────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 50)
    print("  NovaTech Solutions — Knowledge Base Ingestion")
    print("=" * 50 + "\n")

    # Step 1 — Load .txt files
    docs = load_documents(KNOWLEDGE_DIR)
    if not docs:
        print("❌ No documents to ingest. Exiting.")
        exit(1)

    # Step 2 — Split into chunks
    chunks = split_documents(docs)

    # Step 3 — Embed and store in ChromaDB
    create_vector_store(chunks)

    print("\n🎉 Ingestion complete! You can now start the backend server.")
