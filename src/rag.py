# rag.py

import os
from typing import List, Tuple, Dict
from dotenv import load_dotenv

# local module: make sure src/ is on PYTHONPATH or run from project root
from vector_store import load_faiss

# Groq client
from groq import Groq

load_dotenv()

# -------------------------
# Config
# -------------------------
EMBEDDINGS_FILE = "data/embeddings.json"   # produced by your embedder.py (optional; FAISS.from_texts recomputes embeddings)
TOP_K = int(os.environ.get("TOP_K", 4))
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")  # change if you prefer a different Groq model
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in environment. Add it to .env or export it.")

# -------------------------
# Initialize Groq client
# -------------------------
client = Groq(api_key=GROQ_API_KEY)

# -------------------------
# Load FAISS vectorstore and retriever
# -------------------------
print("Loading FAISS vectorstore from", EMBEDDINGS_FILE)
vectorstore = load_faiss(EMBEDDINGS_FILE)
retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
print("Retriever ready (k=", TOP_K, ")")

# -------------------------
# Helper: retrieve top documents
# -------------------------
def retrieve_documents(query: str, k: int = TOP_K):
    """
    Use the LangChain retriever invoke API to get relevant Document objects.
    Returns a list of Document-like objects (page_content, metadata).
    """
    # Some LangChain versions expect retriever.invoke(...) and return list of Document
    docs = retriever.invoke(query)
    # if retriever.invoke returns a dict or other wrapper, try to extract list
    if isinstance(docs, dict) and "documents" in docs:
        docs = docs["documents"]
    return docs

# -------------------------
# Helper: build prompt for Groq
# -------------------------
def build_prompt(query: str, docs: List, max_chars: int = 4000) -> str:
    """
    Construct a context prompt from retrieved docs and the user query.
    Truncates long documents to keep prompt size manageable.
    """
    context_parts = []
    for i, d in enumerate(docs):
        text = getattr(d, "page_content", None) or d.get("page_content", "") if isinstance(d, dict) else str(d)
        # read source info from metadata if present
        meta = getattr(d, "metadata", None) or d.get("metadata", {}) if isinstance(d, dict) else {}
        source = meta.get("source") or meta.get("url") or meta.get("file") or f"doc_{i}"
        snippet = text[:2000]  # limit per source
        context_parts.append(f"### Source {i+1} ({source}):\n{snippet}")

    context = "\n\n".join(context_parts)
    prompt = (
        "You are a helpful, concise question answering assistant. "
        "Use ONLY the information provided in the Context sections below to answer the question. "
        "If the answer cannot be found in the context, reply with \"I don't know\".\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\nAnswer:"
    )

    # Ensure prompt isn't outrageously long (Groq will truncate if too large)
    if len(prompt) > max_chars:
        prompt = prompt[:max_chars]
    return prompt

# -------------------------
# Helper: call Groq chat completions
# -------------------------
def groq_generate(prompt: str, model: str = GROQ_MODEL, temperature: float = 0.1, max_tokens: int = 300) -> str:
    """
    Use Groq chat completions API to get an answer string.
    """
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens
    )
    # Response shape: response.choices[0].message.content (per SDK)
    content = response.choices[0].message.content
    return content

# -------------------------
# Main RAG function
# -------------------------
def answer_query(query: str) -> Tuple[str, List[Dict]]:
    """
    Returns: (answer_text, sources_list)
    sources_list is a list of dicts with keys: source, snippet
    """
    docs = retrieve_documents(query, k=TOP_K)
    if not docs:
        return "No relevant documents found.", []

    prompt = build_prompt(query, docs)
    answer = groq_generate(prompt)

    # build sources list
    sources = []
    for d in docs:
        meta = getattr(d, "metadata", None) or (d.get("metadata") if isinstance(d, dict) else {}) or {}
        src = meta.get("source") or meta.get("url") or meta.get("file") or None
        snippet = getattr(d, "page_content", None) or (d.get("page_content") if isinstance(d, dict) else str(d))
        sources.append({"source": src, "snippet": snippet[:400]})

    return answer, sources

# -------------------------
# Simple CLI for quick testing
# -------------------------
if __name__ == "__main__":
    print("RAG (FAISS + Groq) ready. Type your question (or 'exit').")
    try:
        while True:
            q = input("\nQuestion> ").strip()
            if not q:
                continue
            if q.lower() in ("exit", "quit"):
                break
            ans, srcs = answer_query(q)
            print("\n=== Answer ===\n")
            print(ans)
            print("\n=== Sources ===\n")
            for i, s in enumerate(srcs, 1):
                print(f"{i}. source: {s['source']}\n   snippet: {s['snippet']}\n")
    except KeyboardInterrupt:
        print("\nExiting.")
