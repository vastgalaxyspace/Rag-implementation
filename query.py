# query.py
import re
"""
Query + Retrieval example for local Chroma vector DB.
Assumes ingest.py used the same embedding model and persist_directory="chroma_db".
Run: python query.py
"""

import os
from typing import List, Tuple

# try both import paths (compat with different langchain versions)
try:
    from langchain.embeddings import SentenceTransformerEmbeddings
    from langchain.vectorstores import Chroma
    from langchain.schema import Document
except Exception:
    # fallback to community package
    from langchain_community.embeddings import SentenceTransformerEmbeddings
    from langchain_community.vectorstores import Chroma
    from langchain_core.documents import Document  # older compat fallback

# --- Config ---
PERSIST_DIR = "chroma_db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # MUST match ingestion
TOP_K = 1
MAX_CONTEXT_CHARS = 3000  # trim combined context to fit your LLM's window

# --- Helpers ---
def load_vectorstore(persist_directory: str = PERSIST_DIR,
                     embedding_model: str = EMBEDDING_MODEL):
    """
    Load the persisted Chroma vectorstore with the same embedding function used at ingest.
    """
    emb = SentenceTransformerEmbeddings(model_name=embedding_model)
    # LangChain/Chroma wrapper: pass persist_directory and embedding function
    vectordb = Chroma(persist_directory=persist_directory, embedding_function=emb)
    return vectordb

def retrieve_with_scores(vectordb, query: str, k: int = TOP_K) -> List[Tuple[Document, float]]:
    """
    Return list of (Document, score). If Chroma returns distance (smaller better),
    you'll see the numeric score indicating closeness.
    """
    # Preferred: get docs with a numeric score
    try:
        results = vectordb.similarity_search_with_score(query, k=k)
        # results: List[(Document, float)]
    except Exception as e:
        print("similarity_search_with_score not supported; falling back to similarity_search()")
        docs = vectordb.similarity_search(query, k=k)
        # wrap docs with dummy scores
        results = [(d, None) for d in docs]
    return results

def build_context(results: List[Tuple[Document, float]], max_chars: int = MAX_CONTEXT_CHARS) -> str:
    """
    Concatenate retrieved chunks into a context string with simple headers.
    """
    parts = []
    for idx, (doc, score) in enumerate(results, start=1):
        meta = getattr(doc, "metadata", {}) or {}
        source = meta.get("source", meta.get("source_document", "unknown"))
        header = f"--- CHUNK {idx} | score={score} | source={source} ---\n"
        content = doc.page_content.strip()
        parts.append(header + content)
    joined = "\n\n".join(parts)
    if len(joined) > max_chars:
        return joined[:max_chars] + "\n\n...[TRIMMED]"
    return joined

def interactive_loop():
    if not os.path.exists(PERSIST_DIR):
        raise RuntimeError(f"Vector DB directory '{PERSIST_DIR}' not found. Run ingest.py first.")

    vectordb = load_vectorstore()
    print(f"Loaded vectorstore from {PERSIST_DIR}")
    print("Type your query (or 'exit'):\n")

    while True:
        q = input("Query> ").strip()
        if q.lower() in ("exit", "quit"):
            print("bye")
            break

        # Retrieve top-k chunks
        results = retrieve_with_scores(vectordb, q, k=TOP_K)
        if not results:
            print("No results found. Try a different query.")
            continue

        # Build context (optional, can skip if you just want emails)
        context = build_context(results)

        # If query is about emails, extract them directly
        if "email" in q.lower():
            emails = re.findall(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", context)
            if emails:
                print("Extracted emails:", emails)
            else:
                print("No emails found in retrieved chunks.")
        else:
            # For other queries, just print retrieved chunk content concisely
            print(f"\nTop {len(results)} retrieved chunks:")
            for i, (doc, score) in enumerate(results, start=1):
                meta = getattr(doc, "metadata", {}) or {}
                src = meta.get("source", meta.get("source_document", "unknown"))
                print(f"\n[{i}] source={src} | score={score}\n{doc.page_content[:300]}...\n")


if __name__ == "__main__":
    interactive_loop()
