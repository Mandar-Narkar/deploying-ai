"""
tools_nutrition.py
==================
Service 2: Semantic search against the nutrition textbook using ChromaDB.
"""

import os
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from langchain.tools import tool
from dotenv import load_dotenv

load_dotenv(".env")
load_dotenv(".secrets")

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DB_PATH     = os.path.join(BASE_DIR, "data", "nutrition_db")
COLLECTION  = "nutrition_textbook"

# ── Initialise ChromaDB (file-based persistent client) ───────────────────────
_api_key = os.getenv("OPENAI_API_KEY")

_embedding_fn = OpenAIEmbeddingFunction(
    api_key=_api_key,
    model_name="text-embedding-3-small"
)

_chroma_client = chromadb.PersistentClient(path=DB_PATH)
_collection    = _chroma_client.get_collection(
    name=COLLECTION,
    embedding_function=_embedding_fn
)


@tool
def search_nutrition_textbook(query: str, n_results: int = 3) -> str:
    """
    Search the Human Nutrition textbook for information related to the query.
    Use this tool to answer questions about nutrients, vitamins, minerals,
    metabolism, dietary guidelines, food groups, health conditions related
    to diet, macronutrients, micronutrients, and any general nutrition topic.

    Args:
        query:     The nutrition question or topic to search for.
        n_results: Number of textbook passages to retrieve (default 3).

    Returns:
        Relevant passages from the textbook as a single string.
    """
    results = _collection.query(
        query_texts=[query],
        n_results=n_results
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    if not documents:
        return "No relevant information found in the nutrition textbook."

    passages = []
    for doc, meta in zip(documents, metadatas):
        page = meta.get("page", "?")
        passages.append(f"[Textbook p.{page}]\n{doc}")

    return "\n\n---\n\n".join(passages)
