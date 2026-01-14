# vector_store.py
import json
import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


def load_faiss(embedding_file="data/embeddings.json"):
    """
    Load embeddings.json and create a FAISS vectorstore.
    """

    # Load embedding data
    with open(embedding_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    texts = [d["text"] for d in data]
    metadatas = [d["meta"] for d in data]

    # ---- IMPORTANT ----
    # Recompute embeddings using HF model because
    # FAISS.from_texts expects *fresh embeddings*
    # (This avoids all unpacking errors)
    # --------------------
    embedder = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_texts(
        texts=texts,
        embedding=embedder,
        metadatas=metadatas
    )

    print(f"✅ FAISS index built with {len(texts)} text chunks.")
    return vectorstore
