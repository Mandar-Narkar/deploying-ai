"""
embed_nutrition.py
==================
Run this script ONCE to chunk the nutrition PDF and store embeddings in ChromaDB.
It does NOT run at app startup.

Usage (from the deploying-ai root folder):
    python -m assignment_chat.embed_nutrition

Or run directly:
    python 05_src/assignment_chat/embed_nutrition.py
"""

import os
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from tqdm import tqdm
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
load_dotenv(ROOT / ".secrets")

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
PDF_PATH   = os.path.join(BASE_DIR, "data", "human-nutrition-text.pdf")
DB_PATH    = os.path.join(BASE_DIR, "data", "nutrition_db")
COLLECTION = "nutrition_textbook"

# ── Config ───────────────────────────────────────────────────────────────────
CHUNK_SIZE    = 500    # characters per chunk
CHUNK_OVERLAP = 50     # overlap between chunks
BATCH_SIZE    = 100    # how many chunks to upsert at once


def extract_text_from_pdf(pdf_path: str) -> list[dict]:
    """Extract text page by page from the PDF."""
    print(f"Reading PDF: {pdf_path}")
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(tqdm(reader.pages, desc="Extracting pages")):
        text = page.extract_text()
        if text and text.strip():
            pages.append({"page": i + 1, "text": text.strip()})
    print(f"  Extracted text from {len(pages)} pages.")
    return pages


def chunk_pages(pages: list[dict]) -> list[dict]:
    """Split pages into smaller chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = []
    for page in tqdm(pages, desc="Chunking pages"):
        splits = splitter.split_text(page["text"])
        for j, split in enumerate(splits):
            chunks.append({
                "id":       f"page{page['page']}_chunk{j}",
                "text":     split,
                "metadata": {"page": page["page"], "chunk": j}
            })
    print(f"  Created {len(chunks)} chunks total.")
    return chunks


def store_in_chromadb(chunks: list[dict]):
    """Store chunks and embeddings in ChromaDB persistent client."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not found. Check your .secrets file.")

    print(f"Connecting to ChromaDB at: {DB_PATH}")
    client = chromadb.PersistentClient(path=DB_PATH)

    # Delete collection if it already exists (safe re-run)
    try:
        client.delete_collection(name=COLLECTION)
        print("  Deleted existing collection for fresh embed.")
    except Exception:
        pass

    embedding_fn = OpenAIEmbeddingFunction(
        api_key=api_key,
        model_name="text-embedding-3-small"
    )
    collection = client.create_collection(
        name=COLLECTION,
        embedding_function=embedding_fn
    )

    # Upsert in batches to avoid rate limits
    total = len(chunks)
    for start in tqdm(range(0, total, BATCH_SIZE), desc="Embedding & storing"):
        batch = chunks[start : start + BATCH_SIZE]
        collection.upsert(
            ids        = [c["id"]   for c in batch],
            documents  = [c["text"] for c in batch],
            metadatas  = [c["metadata"] for c in batch]
        )

    print(f"\n✅ Done! {total} chunks stored in ChromaDB at {DB_PATH}")
    print(f"   Collection name: '{COLLECTION}'")


if __name__ == "__main__":
    pages  = extract_text_from_pdf(PDF_PATH)
    chunks = chunk_pages(pages)
    store_in_chromadb(chunks)
