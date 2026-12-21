"""Indexe les documents Markdown de backend/knowledge dans ChromaDB.

Placer ce fichier dans backend/scripts/ puis lancer depuis backend :
    python scripts/index_knowledge.py
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

BACKEND_DIR = Path(__file__).resolve().parent.parent
KNOWLEDGE_DIR = BACKEND_DIR / "knowledge"
INDEX_DIR = BACKEND_DIR.parent / "storage" / "knowledge_index"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
COLLECTION_NAME = "cosmeticvision_knowledge"
CHUNK_SIZE = 800
OVERLAP = 100


def split_document(text: str) -> list[tuple[str, str]]:
    """Découpe par sections, puis en passages avec chevauchement."""
    sections = re.split(r"(?m)^(#{1,6}\s+[^\n]+)\n?", text)
    heading = "Introduction"
    chunks: list[tuple[str, str]] = []
    for i, section in enumerate(sections):
        if i % 2:
            heading = section.lstrip("# ").strip()
            continue
        body = section.strip()
        if not body:
            continue
        start = 0
        while start < len(body):
            end = min(start + CHUNK_SIZE, len(body))
            if end < len(body):
                boundary = body.rfind(" ", start + CHUNK_SIZE // 2, end)
                if boundary != -1:
                    end = boundary
            chunks.append((heading, f"{heading}\n{body[start:end].strip()}"))
            if end == len(body):
                break
            start = max(start + 1, end - OVERLAP)
    return chunks


def main() -> None:
    files = sorted(KNOWLEDGE_DIR.glob("*.md"))
    if not files:
        raise SystemExit(f"Aucun fichier Markdown trouvé dans {KNOWLEDGE_DIR}")

    ids, documents, metadata = [], [], []
    for file in files:
        for number, (heading, chunk) in enumerate(
            split_document(file.read_text(encoding="utf-8-sig")), start=1
        ):
            key = hashlib.sha256(f"{file.name}\0{number}\0{chunk}".encode()).hexdigest()
            ids.append(key)
            documents.append(chunk)
            metadata.append({"source": file.name, "section": heading, "chunk": number})
    if not documents:
        raise SystemExit("Les documents ne contiennent aucun passage.")

    print(f"{len(files)} documents, {len(documents)} passages. Chargement du modèle…")
    model = SentenceTransformer(MODEL_NAME)
    vectors = model.encode(documents, normalize_embeddings=True, show_progress_bar=True)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(INDEX_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"embedding_model": MODEL_NAME},
        embedding_function=None,
    )
    if (collection.metadata or {}).get("embedding_model") != MODEL_NAME:
        raise SystemExit("L’index utilise un autre modèle. Choisissez une nouvelle collection.")

    # Insérer avant de retirer les anciens passages pour préserver l’index en cas d’erreur.
    for start in range(0, len(ids), 100):
        end = start + 100
        collection.upsert(
            ids=ids[start:end], documents=documents[start:end],
            metadatas=metadata[start:end], embeddings=vectors[start:end].tolist(),
        )
    obsolete = set(collection.get(include=[])["ids"]) - set(ids)
    for start in range(0, len(obsolete), 100):
        collection.delete(ids=sorted(obsolete)[start:start + 100])
    print(f"Index prêt : {collection.count()} passages dans {INDEX_DIR}")


if __name__ == "__main__":
    main()
