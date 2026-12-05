"""
Standalone script to add a document (PDF or .txt) to the Qdrant
clinical knowledge base. Run this manually whenever you want to add
a guideline, protocol, or textbook excerpt to the system.

Usage:
    python ingest_knowledge.py --file path/to/guideline.pdf --source "AHA ICH Guidelines 2022"
    python ingest_knowledge.py --file path/to/protocol.txt --source "Hospital Escalation Protocol" --section "Neuro ICU"

Run this INSIDE the information-mcp container (or with the same env vars set),
since it needs QDRANT_URL to reach Qdrant. E.g.:
    docker compose exec information-mcp python ingest_knowledge.py --file /information_mcp/ingested_docs/guideline.pdf --source "AHA Guidelines"
"""

import argparse
import os
import uuid
from pathlib import Path

from fastembed import TextEmbedding
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

COLLECTION = "clinical_knowledge"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # same model the search tool uses -- must match
CHUNK_SIZE = 800       # characters per chunk (rough proxy for ~150-200 tokens)
CHUNK_OVERLAP = 150    # characters shared between consecutive chunks

#docker compose exec information-mcp python ingest_knowledge.py --file /information_mcp/ingested_docs/teste.pdf --source "AHA ICH Guidelines 2022"

def read_text(path: Path) -> str:
    """Extract raw text from a .pdf or .txt file."""
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split text into overlapping chunks.

    Overlap matters because a sentence that explains a threshold might get
    cut in half right at a chunk boundary -- the overlap means the next
    chunk still has enough of that sentence to be understood standalone.
    """
    text = " ".join(text.split())  # collapse whitespace/newlines
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap  # step forward, but re-include the overlap
    return chunks


def main():
    parser = argparse.ArgumentParser(description="Ingest a document into the Qdrant clinical knowledge base")
    parser.add_argument("--file", required=True, help="Path to a .pdf or .txt file")
    parser.add_argument("--source", required=True, help="Human-readable source name, e.g. 'AHA ICH Guidelines 2022'")
    parser.add_argument("--section", default="", help="Optional section/category label")
    args = parser.parse_args()

    path = Path(args.file)
    if not path.exists():
        raise SystemExit(f"File not found: {path}")

    print(f"Reading {path}...")
    text = read_text(path)
    if not text.strip():
        raise SystemExit("No extractable text found in file (scanned PDF with no OCR?).")

    chunks = chunk_text(text)
    print(f"Split into {len(chunks)} chunks.")

    client = QdrantClient(url=os.environ["QDRANT_URL"])

    if not client.collection_exists(COLLECTION):
        print(f"Creating collection '{COLLECTION}'...")
        client.create_collection(
            COLLECTION,
            vectors_config=VectorParams(size=384, distance=Distance.COSINE),
        )

    print(f"Loading embedding model '{EMBED_MODEL}' (downloads once, then cached)...")
    embedder = TextEmbedding(model_name=EMBED_MODEL)

    print("Embedding and uploading chunks...")
    vectors = list(embedder.embed(chunks))  # one pass, embeds all chunks at once

    points = []
    for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
        points.append({
            "id": str(uuid.uuid4()),
            "vector": vector.tolist(),
            "payload": {
                "text": chunk,
                "source": args.source,
                "section": args.section,
                "chunk_index": i,
            },
        })

    client.upsert(COLLECTION, points=points)
    print(f"Done. Added {len(points)} chunks from '{args.source}' to '{COLLECTION}'.")


if __name__ == "__main__":
    main()