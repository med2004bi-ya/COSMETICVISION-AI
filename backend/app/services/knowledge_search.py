"""Recherche documentaire CosmeticVision. Placer dans backend/app/services/.

Depuis backend : python -m app.services.knowledge_search "Votre question"
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

BACKEND_DIR = Path(__file__).resolve().parents[2]
INDEX_DIR = BACKEND_DIR.parent / "storage" / "knowledge_index"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
COLLECTION_NAME = "cosmeticvision_knowledge"


@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME)


@lru_cache(maxsize=1)
def _collection():
    if not INDEX_DIR.is_dir():
        raise RuntimeError("Index absent. Lancez scripts/index_knowledge.py.")
    client = chromadb.PersistentClient(path=str(INDEX_DIR))
    collection = client.get_collection(name=COLLECTION_NAME, embedding_function=None)
    if (collection.metadata or {}).get("embedding_model") != MODEL_NAME:
        raise RuntimeError("Le modèle d’embeddings de l’index ne correspond pas.")
    return collection


def search_knowledge(question: str, k: int = 3) -> list[dict]:
    question = question.strip()
    if not question:
        raise ValueError("La question est vide.")
    if not 1 <= k <= 20:
        raise ValueError("k doit être compris entre 1 et 20.")
    collection = _collection()
    count = collection.count()
    if not count:
        return []
    vector = _model().encode([question], normalize_embeddings=True).tolist()
    result = collection.query(
        query_embeddings=vector, n_results=min(k, count),
        include=["documents", "metadatas", "distances"],
    )
    return [
        {"text": text, "source": meta["source"], "section": meta["section"],
         "chunk": meta["chunk"], "distance": float(distance)}
        for text, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    args = parser.parse_args()
    for item in search_knowledge(args.question):
        print(f"\n{item['source']} | {item['section']} | distance={item['distance']:.3f}")
        print(item["text"])
