# embedder.py
import json
import os
from pathlib import Path
from sentence_transformers import SentenceTransformer
import torch


# -------------------------------
# Force CPU (stops CUDA DLL errors)
# -------------------------------
os.environ["CUDA_VISIBLE_DEVICES"] = ""
torch.set_num_threads(4)   # optional, faster on Windows


# -------------------------------
# Config
# -------------------------------
MODEL_NAME = "all-MiniLM-L6-v2"
CHUNKS_FILE = Path("data/chunks.json")
EMBEDDINGS_FILE = Path("data/embeddings.json")

# -------------------------------
# Load chunks
# -------------------------------
if not CHUNKS_FILE.exists():
    raise FileNotFoundError(f"{CHUNKS_FILE} not found. Run preprocess.py first.")

with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
    chunks = json.load(f)

print(f"Loaded {len(chunks)} text chunks for embedding using {MODEL_NAME}")

# -------------------------------
# Initialize model (CPU)
# -------------------------------
model = SentenceTransformer(MODEL_NAME, device="cpu")

# -------------------------------
# Generate embeddings
# -------------------------------
embeddings_data = []

for i, chunk in enumerate(chunks):
    vector = model.encode(chunk["text"], device="cpu")
    embeddings_data.append({
        "id": str(i),
        "text": chunk["text"],
        "embedding": vector.tolist(),
        "meta": chunk["meta"]
    })

# -------------------------------
# Save embeddings
# -------------------------------
EMBEDDINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
with open(EMBEDDINGS_FILE, "w", encoding="utf-8") as f:
    json.dump(embeddings_data, f, ensure_ascii=False, indent=2)

print(f"✅ Saved {len(embeddings_data)} embeddings to {EMBEDDINGS_FILE}")
