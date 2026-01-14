import requests
from bs4 import BeautifulSoup
import json
import time
from pathlib import Path

def fetch_page(url):
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; RAGBot/1.0)"
    }
    res = requests.get(url, headers=headers, timeout=15)
    res.raise_for_status()
    return res.text

def extract_text(html):
    soup = BeautifulSoup(html, "html.parser")
    elements = soup.find_all(["p", "h1", "h2", "h3", "li"])
    text = "\n".join(el.get_text(strip=True) for el in elements if el.get_text(strip=True))
    return text

def scrape_urls(urls, out_path="data/scraped_docs.json"):
    docs = []
    for url in urls:
        print(f"Fetching: {url}")
        try:
            html = fetch_page(url)
            text = extract_text(html)
            docs.append({"url": url, "text": text})
            print(f"Scraped {len(text.split())} words")
            time.sleep(1)
        except Exception as e:
            print(f"Error scraping {url}: {e}")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)

    print(f"Saved scraped content to {out_path}")

if __name__ == "__main__":
    urls = [
        "https://www.flightaware.com/",  # try a few other URLs too
    ]
    scrape_urls(urls)
