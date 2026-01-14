import json
import re
from pathlib import Path

INPUT_FILE = Path("data/scraped_docs.json")
OUTPUT_FILE = Path("data/chunks.json")

def clean_text(text: str) -> str:
    """
    Clean text by removing extra whitespace, newlines, and unwanted characters.
    """
    text = re.sub(r'\s+', ' ', text)  # Replace multiple spaces/newlines with single space
    text = text.strip()
    return text

def chunk_text(text: str, max_chars: int = 1000) -> list:
    """
    Split text into chunks of approximately max_chars.
    """
    words = text.split()
    chunks = []
    current_chunk = []

    current_length = 0
    for word in words:
        current_chunk.append(word)
        current_length += len(word) + 1  # +1 for space
        if current_length >= max_chars:
            chunks.append(' '.join(current_chunk))
            current_chunk = []
            current_length = 0

    if current_chunk:
        chunks.append(' '.join(current_chunk))

    return chunks

def process_scraped_data(input_file=INPUT_FILE, output_file=OUTPUT_FILE):
    """
    Read scraped_docs.json, clean and chunk text, save chunks to chunks.json
    """
    if not input_file.exists():
        raise FileNotFoundError(f"{input_file} not found. Run scraper.py first.")

    with open(input_file, 'r', encoding='utf-8') as f:
        docs = json.load(f)

    all_chunks = []
    for doc in docs:
        text = clean_text(doc.get("text", ""))
        if not text:
            continue

        chunks = chunk_text(text, max_chars=1000)
        for c in chunks:
            all_chunks.append({
                "text": c,
                "meta": {
                    "source": doc.get("url", "unknown")
                }
            })

    # Ensure data directory exists
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"Processed {len(all_chunks)} chunks from {len(docs)} documents.")
    return output_file

if __name__ == "__main__":
    process_scraped_data()
