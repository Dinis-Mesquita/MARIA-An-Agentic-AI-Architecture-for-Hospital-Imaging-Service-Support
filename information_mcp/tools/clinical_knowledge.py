"""
MCP tool: search_clinical_knowledge

Semantic search over the general clinical knowledge base stored in
Qdrant (collection "clinical_knowledge"): guidelines, protocols,
thresholds and textbook excerpts that were ingested ahead of time with
ingest_knowledge.py. It never contains patient data — patient-specific
history lives in the Neo4j graph (see patient_memory.py).

The query is embedded with fastembed's BAAI/bge-small-en-v1.5 (384-dim,
CPU) and matched by cosine similarity. ingest_knowledge.py MUST use the
same model and vector size, otherwise the stored vectors and the query
vector live in different spaces and results are meaningless.

Output is JSON (not prose): the top 5 chunks, each with its text, the
human-readable source it came from and its similarity score, so the
agent can cite the source and judge relevance.

Runs inside the "information-mcp" container and reaches Qdrant by its
compose service name through QDRANT_URL (e.g. http://qdrant:6333),
never by localhost — the 127.0.0.1:6333 mapping in docker-compose.yml
is only for inspecting Qdrant from the host.
"""

import os
import uuid
from audit_logger import log_event
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from fastembed import TextEmbedding


_COLLECTION = "clinical_knowledge"
_EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # 384-dim, small, runs on CPU via fastembed
_client = QdrantClient(url=os.environ["QDRANT_URL"])
_embedder = TextEmbedding(model_name=_EMBED_MODEL)


if not _client.collection_exists(_COLLECTION):
    _client.create_collection(
        _COLLECTION,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )


def register(mcp):

    @mcp.tool()
    def search_clinical_knowledge(query: str, user_id: str = "", run_id: str = "", agent_id: str = "", system_id: str = "") -> list[dict]:
        """
        Searches the local clinical knowledge base (guidelines, protocols,
        clinical thresholds, textbook excerpts) and returns the 5 most
        relevant passages, each with its text, source and similarity score.

        Use when the task requires general medical knowledge.


        Only state facts that appear in the returned text, and cite the
        returned source. If the passages are off topic, say the knowledge
        base has no supporting evidence.

        Args:
            query: A short, self-contained natural-language question or
                topic in English describing the clinical knowledge needed. Never include patient identifiers, names, or
                study UIDs.
            user_id: Filled automatically. Do not pass this. Never generate one.
            run_id: Filled automatically. Do not pass this. Never generate one.
            agent_id: Filled automatically. Do not pass this. Never generate one.
            system_id: Filled automatically. Do not pass this. Never generate one.
        """
        log_event(
            "clinical_knowledge_search",
            "-",
            user_id=user_id,
            run_id=run_id,
            agent_id=agent_id,
            system_id=system_id,
        )
        vector = list(_embedder.embed([query]))[0]
        hits = _client.query_points(
            _COLLECTION, query=vector.tolist(), limit=5 #top_k 
        ).points
        return [
            {"text": h.payload["text"], "source": h.payload["source"], "score": h.score}
            for h in hits
        ]