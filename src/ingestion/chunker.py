"""Corpus chunking and Qdrant vector indexing with hybrid search.

Chunks parsed document elements, generates dense + sparse embeddings
via FastEmbed, and indexes into Qdrant for Reciprocal Rank Fusion
hybrid retrieval.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from langfuse.decorators import observe
from loguru import logger
from qdrant_client import QdrantClient, models

from src.config import settings
from src.ingestion.parser import DocumentElement

DENSE_MODEL = "BAAI/bge-base-en-v1.5"
DENSE_DIM = 768
SPARSE_MODEL = "prithivida/Splade_PP_en_v1"


@dataclass
class SearchResult:
    """A single search result from Qdrant hybrid search."""

    text: str
    score: float
    source_id: str
    metadata: dict = field(default_factory=dict)


def chunk_text(text: str, chunk_size: int = 512, overlap: int = 64) -> list[str]:
    """Split text into overlapping chunks by word count.

    Args:
        text: Input text to chunk.
        chunk_size: Target number of words per chunk.
        overlap: Number of overlapping words between chunks.

    Returns:
        List of text chunks.
    """
    words = text.split()
    if len(words) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


class QdrantIndexer:
    """Manages Qdrant collections for hybrid search over research corpora.

    Uses BAAI/bge-base-en-v1.5 for dense embeddings and SPLADE for
    sparse embeddings, combined via Reciprocal Rank Fusion.

    Args:
        host: Qdrant server hostname.
        port: Qdrant server port.
        collection_name: Name of the Qdrant collection.
    """

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        collection_name: str | None = None,
    ) -> None:
        self.host = host or settings.qdrant_host
        self.port = port or settings.qdrant_port
        self.collection_name = collection_name or settings.qdrant_collection

        self.client = QdrantClient(host=self.host, port=self.port)

        # Lazy-initialised embedding models
        self._dense_model = None
        self._sparse_model = None

    @property
    def dense_model(self):
        """Lazy-load the dense embedding model."""
        if self._dense_model is None:
            from fastembed import TextEmbedding

            self._dense_model = TextEmbedding(DENSE_MODEL)
        return self._dense_model

    @property
    def sparse_model(self):
        """Lazy-load the sparse embedding model."""
        if self._sparse_model is None:
            from fastembed import SparseTextEmbedding

            self._sparse_model = SparseTextEmbedding(SPARSE_MODEL)
        return self._sparse_model

    def create_collection(self) -> None:
        """Create the Qdrant collection with dense + sparse vector config.

        Skips if the collection already exists.
        """
        collections = [c.name for c in self.client.get_collections().collections]
        if self.collection_name in collections:
            logger.info("Collection '{}' already exists", self.collection_name)
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=DENSE_DIM,
                    distance=models.Distance.COSINE,
                ),
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(),
            },
        )
        logger.info("Created Qdrant collection: {}", self.collection_name)

    @observe(name="qdrant_index_documents")
    def index_documents(
        self,
        elements: list[DocumentElement],
        source_id: str,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
    ) -> int:
        """Chunk document elements and index them into Qdrant.

        Args:
            elements: Parsed document elements to index.
            source_id: Identifier for the source document (e.g. arXiv ID).
            chunk_size: Words per chunk.
            chunk_overlap: Overlap words between chunks.

        Returns:
            Number of points indexed.
        """
        self.create_collection()

        # Combine element text and chunk
        full_text = "\n\n".join(e.text for e in elements if e.text.strip())
        chunks = chunk_text(full_text, chunk_size=chunk_size, overlap=chunk_overlap)

        if not chunks:
            logger.warning("No chunks generated for source {}", source_id)
            return 0

        # Generate embeddings
        dense_embeddings = list(self.dense_model.embed(chunks))
        sparse_embeddings = list(self.sparse_model.embed(chunks))

        # Build points
        points: list[models.PointStruct] = []
        for i, (chunk, dense_emb, sparse_emb) in enumerate(
            zip(chunks, dense_embeddings, sparse_embeddings, strict=True)
        ):
            point_id = str(uuid.uuid4())
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={
                        "dense": dense_emb.tolist(),
                        "sparse": models.SparseVector(
                            indices=sparse_emb.indices.tolist(),
                            values=sparse_emb.values.tolist(),
                        ),
                    },
                    payload={
                        "text": chunk,
                        "source_id": source_id,
                        "chunk_index": i,
                        "total_chunks": len(chunks),
                    },
                )
            )

        # Upsert in batches
        batch_size = 100
        for batch_start in range(0, len(points), batch_size):
            batch = points[batch_start : batch_start + batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                wait=True,
                points=batch,
            )

        logger.info(
            "Indexed {} chunks from source '{}' into '{}'",
            len(points),
            source_id,
            self.collection_name,
        )
        return len(points)

    @observe(name="qdrant_hybrid_search")
    def search(self, query: str, top_k: int = 10) -> list[SearchResult]:
        """Perform hybrid search (dense + sparse) with Reciprocal Rank Fusion.

        Args:
            query: The search query.
            top_k: Number of results to return.

        Returns:
            List of SearchResult ordered by relevance.
        """
        dense_emb = list(self.dense_model.embed([query]))[0]
        sparse_emb = list(self.sparse_model.embed([query]))[0]

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            prefetch=[
                models.Prefetch(
                    query=dense_emb.tolist(),
                    using="dense",
                    limit=top_k * 2,
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_emb.indices.tolist(),
                        values=sparse_emb.values.tolist(),
                    ),
                    using="sparse",
                    limit=top_k * 2,
                ),
            ],
            limit=top_k,
        )

        search_results: list[SearchResult] = []
        for point in results.points:
            search_results.append(
                SearchResult(
                    text=point.payload.get("text", ""),
                    score=point.score,
                    source_id=point.payload.get("source_id", ""),
                    metadata={
                        "chunk_index": point.payload.get("chunk_index"),
                        "total_chunks": point.payload.get("total_chunks"),
                        "point_id": point.id,
                    },
                )
            )

        logger.debug("Hybrid search returned {} results for query", len(search_results))
        return search_results

    def delete_collection(self) -> None:
        """Delete the Qdrant collection. Used for cleanup in tests."""
        self.client.delete_collection(collection_name=self.collection_name)
        logger.info("Deleted Qdrant collection: {}", self.collection_name)
