GitHub: Code Available upon request
"""
rag.py — Retrieval-Augmented Generation Logic

This module contains the core RAG pipeline:
  1. Detect greetings and small-talk for instant conversational replies.
  2. Load the ChromaDB vector store.
  3. Perform a similarity search with relevance scoring.
  4. Filter chunks by a relevance threshold.
  5. Build a rich prompt with the retrieved context.
  6. Send the prompt to Ollama and return the answer.
"""

import os
import re
import ollama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────

# Path to the persisted ChromaDB vector database
VECTORDB_DIR = os.path.join(os.path.dirname(__file__), "vectordb")

# Ollama models
EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")

# Number of top chunks to retrieve
TOP_K = 5

# Minimum relevance score (0-1) for a chunk to be included
RELEVANCE_THRESHOLD = 0.25

# ──────────────────────────────────────────────
# Greeting / small-talk detection
# ──────────────────────────────────────────────

GREETING_PATTERNS = [
    r"^\s*(hi|hello|hey|hola|namaste|good\s*(morning|afternoon|evening|day))\s*[!?.]*\s*$",
    r"^\s*(how\s+are\s+you|what'?s\s+up|sup|howdy|yo)\s*[!?.]*\s*$",
    r"^\s*(thanks?|thank\s*you|thx|ty)\s*[!?.]*\s*$",
    r"^\s*(bye|goodbye|see\s+you|take\s+care|cya)\s*[!?.]*\s*$",
]

GREETING_RESPONSES = {
    "greeting": (
        "Hello! 👋 Welcome to NovaTech Solutions. I'm your AI assistant and I can help you with "
        "information about our services, products, industries we serve, pricing models, case studies, "
        "and contact details. What would you like to know?"
    ),
    "howru": (
        "I'm doing great, thank you for asking! 😊 I'm here to help you learn about "
        "NovaTech Solutions — our services, products, and solutions. How can I assist you today?"
    ),
    "thanks": (
        "You're welcome! 😊 If you have any more questions about NovaTech Solutions, "
        "feel free to ask anytime."
    ),
    "bye": (
        "Goodbye! 👋 Thanks for chatting with NovaTech Solutions. "
        "Feel free to come back anytime you need help!"
    ),
}


def detect_greeting(question: str):
    """
    Check if the user's message is a simple greeting or small-talk.
    Returns a response string if it's a greeting, otherwise None.
    """
    q = question.strip().lower()

    # Greeting
    if re.match(GREETING_PATTERNS[0], q, re.IGNORECASE):
        return GREETING_RESPONSES["greeting"]
    # How are you
    if re.match(GREETING_PATTERNS[1], q, re.IGNORECASE):
        return GREETING_RESPONSES["howru"]
    # Thanks
    if re.match(GREETING_PATTERNS[2], q, re.IGNORECASE):
        return GREETING_RESPONSES["thanks"]
    # Goodbye
    if re.match(GREETING_PATTERNS[3], q, re.IGNORECASE):
        return GREETING_RESPONSES["bye"]

    return None


# ──────────────────────────────────────────────
# Core RAG functions
# ──────────────────────────────────────────────

# Company summary baked into the system prompt so the model
# always has baseline knowledge even for broad questions.
COMPANY_SUMMARY = (
    "NovaTech Solutions is a global digital engineering services provider "
    "headquartered in Noida, India with offices in USA (Boston), Netherlands, "
    "Spain, Saudi Arabia, and Germany. Founded in 2019, they empower businesses "
    "through digital transformation using open-source software, mobile tech, "
    "and cloud solutions. Key services include: Software Development, "
    "AI Automation & Intelligence, Digital Transformation, Web & Mobile Engineering, "
    "Cloud Security & Compliance, Blockchain & Web3, Technology Consulting, "
    "Managed IT Support, and Dedicated Product Pods. Products include HRJEE "
    "(HR management platform) and Healthonova (healthtech). They serve industries "
    "like Healthcare, Retail, Fintech, Manufacturing, Energy, Education, "
    "Construction, Logistics, and Media & Entertainment."
)

SYSTEM_PROMPT = f"""You are the official AI assistant for NovaTech Solutions — a global digital engineering company.

ABOUT NOVATECH SOLUTIONS:
{COMPANY_SUMMARY}

YOUR BEHAVIOR RULES:
1. Be warm, professional, and conversational. Use a friendly tone.
2. For questions about NovaTech Solutions, use the provided CONTEXT to give accurate, detailed answers.
3. If the context contains relevant information, use it to craft a clear, well-structured response.
4. If the user asks something general about NovaTech (like "what do you do?" or "tell me about NovaTech"), use both the context AND the company summary above to give a comprehensive answer.
5. If the context truly has NO relevant information for a very specific query, say something like: "I don't have specific details on that topic in my knowledge base, but I'd recommend reaching out to our team at sales@novatechsolutions.com or calling +91 120 444 5440 for more information."
6. NEVER make up facts, statistics, or details that aren't in the context or company summary.
7. Format your responses cleanly — use bullet points or numbered lists when listing multiple items.
8. Keep answers concise but complete. Aim for 2-4 sentences for simple questions, more for complex ones.
9. When mentioning contact information, include both email and phone when available.
"""


def get_vectorstore():
    """
    Load and return the persisted Chroma vector store
    using the Ollama embedding model.
    """
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma(
        persist_directory=VECTORDB_DIR,
        embedding_function=embeddings,
    )
    return vectorstore


def answer_query(question: str) -> str:
    """
    Full RAG pipeline with greeting detection and relevance filtering:
      1. Check if the question is a greeting/small-talk.
      2. Search the vector database for relevant chunks.
      3. Filter by relevance score.
      4. Build a rich prompt with the retrieved context.
      5. Send the prompt to Ollama and return the response.
    """
    # Step 0 — Check for greetings and small-talk
    greeting_response = detect_greeting(question)
    if greeting_response:
        print(f"👋 Greeting detected: {question}")
        return greeting_response

    # Step 1 — Load the vector store and perform similarity search with scores
    vectorstore = get_vectorstore()

    try:
        scored_results = vectorstore.similarity_search_with_relevance_scores(question, k=TOP_K)
        # Filter by relevance threshold
        relevant_results = [
            (doc, score) for doc, score in scored_results if score >= RELEVANCE_THRESHOLD
        ]
        print(f"🔍 Found {len(scored_results)} chunks, {len(relevant_results)} above threshold ({RELEVANCE_THRESHOLD})")
        for doc, score in scored_results[:5]:
            print(f"   Score: {score:.3f} | Preview: {doc.page_content[:80]}...")
    except Exception as e:
        # Fallback to regular similarity search if scoring fails
        print(f"⚠️ Scored search failed ({e}), falling back to basic search")
        results = vectorstore.similarity_search(question, k=TOP_K)
        relevant_results = [(doc, 1.0) for doc in results]

    # If no relevant documents were found, give a helpful fallback
    if not relevant_results:
        return (
            "I don't have specific details on that topic in my knowledge base. "
            "You can reach out to our team at sales@novatechsolutions.com or call "
            "+91 120 444 5440 for more information. Is there anything else "
            "about NovaTech Solutions I can help you with?"
        )

    # Step 2 — Combine the retrieved chunks into one context block
    context = "\n\n---\n\n".join(doc.page_content for doc, score in relevant_results)

    # Step 3 — Build the user message with context
    user_content = (
        f"CONTEXT FROM KNOWLEDGE BASE:\n{context}\n\n"
        f"USER QUESTION: {question}\n\n"
        "Please provide a helpful, accurate answer based on the context above."
    )

    # Step 4 — Send the message sequence to the Ollama model
    print(f"🤖 Querying Ollama model: {LLM_MODEL}")
    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    )

    # Step 5 — Extract and return the answer text
    answer = response["message"]["content"]
    return answer.strip()


# ──────────────────────────────────────────────
# Quick test (optional)
# ──────────────────────────────────────────────

if __name__ == "__main__":
    test_question = "What services does NovaTech offer?"
    print(f"Question: {test_question}\n")
    print(f"Answer: {answer_query(test_question)}")
