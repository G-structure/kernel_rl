"""
cuTile-specific retriever for RA-ICL.

Provides semantic search over cuTile kernel examples.
"""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path

import numpy as np

from kernel_rl.rag.cutile_corpus import CuTileExample, CuTileCorpus
from kernel_rl.rag.embeddings import (
    BaseEmbedder,
    EmbeddingBackend,
    create_embedder,
)

logger = logging.getLogger(__name__)


class CuTileRetriever:
    """
    Retriever for cuTile kernel examples using embeddings + FAISS.

    Usage:
        # Build index (once)
        corpus = CuTileCorpus("cutile_ref/cutile_rag_examples.jsonl")
        corpus.load()
        retriever = CuTileRetriever()
        retriever.build_index(corpus)
        retriever.save("cutile_rag_index")

        # Use index (at runtime)
        retriever = CuTileRetriever.load("cutile_rag_index")
        examples = retriever.retrieve("matrix multiplication", k=3)
    """

    DEFAULT_MODEL = "bge-small"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        backend: EmbeddingBackend = "auto",
    ):
        """
        Initialize retriever.

        Args:
            model_name: Model name for embeddings
            backend: Embedding backend ("mlx", "cuda", "mps", "cpu", "auto")
        """
        self.model_name = model_name
        self.backend = backend

        self._embedder: BaseEmbedder | None = None
        self._index = None
        self._examples: list[CuTileExample] = []
        self._embeddings: np.ndarray | None = None

    def _get_embedder(self) -> BaseEmbedder:
        """Lazy-load the embedding model."""
        if self._embedder is None:
            self._embedder = create_embedder(self.model_name, self.backend)
        return self._embedder

    def _embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Embed a list of texts."""
        embedder = self._get_embedder()
        return embedder.encode(texts, batch_size=batch_size, show_progress_bar=True)

    def build_index(
        self,
        corpus: CuTileCorpus,
        batch_size: int = 32,
    ) -> None:
        """
        Build FAISS index from corpus.

        Args:
            corpus: CuTileCorpus instance (must be loaded)
            batch_size: Batch size for embedding
        """
        import faiss

        logger.info(f"Building cuTile index for {len(corpus)} examples")

        # Store examples
        self._examples = list(corpus)

        # Get embedding texts
        texts = corpus.get_embedding_texts()

        # Truncate very long texts for embedding
        max_len = 8000
        texts = [text[:max_len] for text in texts]

        # Embed
        logger.info("Embedding cuTile examples...")
        self._embeddings = self._embed(texts, batch_size=batch_size)

        # Build FAISS index (inner product = cosine since normalized)
        dim = self._embeddings.shape[1]
        self._index = faiss.IndexFlatIP(dim)
        self._index.add(self._embeddings.astype(np.float32))

        logger.info(f"Built index with {self._index.ntotal} vectors, dim={dim}")

    def retrieve(
        self,
        query: str,
        k: int = 3,
        tags: list[str] | None = None,
    ) -> list[tuple[float, CuTileExample]]:
        """
        Retrieve top-k similar cuTile examples.

        Args:
            query: Query text (can be natural language or code)
            k: Number of examples to retrieve
            tags: Optional filter - only return examples with these tags

        Returns:
            List of (score, CuTileExample) tuples, sorted by similarity
        """
        if self._index is None:
            raise RuntimeError("Index not built. Call build_index() or load() first.")

        # Embed query
        query = query[:8000]
        query_emb = self._embed([query])[0:1].astype(np.float32)

        # Search (get more if filtering by tags)
        search_k = k * 4 if tags else k
        scores, indices = self._index.search(query_emb, min(search_k, len(self._examples)))

        # Collect results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue

            example = self._examples[idx]

            # Filter by tags if specified
            if tags and not any(tag in example.tags for tag in tags):
                continue

            results.append((float(score), example))

            if len(results) >= k:
                break

        return results

    def retrieve_by_tags(
        self,
        tags: list[str],
        k: int = 10,
    ) -> list[CuTileExample]:
        """
        Retrieve examples by tag matching (no semantic search).

        Args:
            tags: Tags to filter by
            k: Maximum number of examples to return

        Returns:
            List of matching CuTileExample instances
        """
        results = []
        for example in self._examples:
            if any(tag in example.tags for tag in tags):
                results.append(example)
                if len(results) >= k:
                    break
        return results

    def save(self, path: str | Path) -> None:
        """Save index and examples to disk."""
        import faiss

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Save FAISS index
        faiss.write_index(self._index, str(path / "index.faiss"))

        # Save examples (pickle for dataclass compatibility)
        with open(path / "examples.pkl", "wb") as f:
            pickle.dump(self._examples, f)

        # Save metadata
        metadata = {
            "model_name": self.model_name,
            "num_examples": len(self._examples),
            "backend": "cutile",
        }
        with open(path / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Saved cuTile index to {path}")

    @classmethod
    def load(
        cls,
        path: str | Path,
        backend: EmbeddingBackend = "auto",
    ) -> "CuTileRetriever":
        """
        Load index and examples from disk.

        Args:
            path: Path to saved index directory
            backend: Embedding backend for queries

        Returns:
            Loaded CuTileRetriever instance
        """
        import faiss

        path = Path(path)

        # Load metadata
        with open(path / "metadata.json") as f:
            metadata = json.load(f)

        # Create retriever
        retriever = cls(
            model_name=metadata["model_name"],
            backend=backend,
        )

        # Load FAISS index
        retriever._index = faiss.read_index(str(path / "index.faiss"))

        # Load examples
        with open(path / "examples.pkl", "rb") as f:
            retriever._examples = pickle.load(f)

        logger.info(
            f"Loaded cuTile index with {retriever._index.ntotal} vectors, "
            f"{len(retriever._examples)} examples"
        )

        return retriever

    def get_example_by_id(self, example_id: str) -> CuTileExample | None:
        """Get a specific example by its ID."""
        for example in self._examples:
            if example.id == example_id:
                return example
        return None

    def get_stats(self) -> dict:
        """Get retriever statistics."""
        if not self._examples:
            return {"status": "not loaded"}

        sources = {}
        tags_count = {}

        for ex in self._examples:
            sources[ex.source] = sources.get(ex.source, 0) + 1
            for tag in ex.tags:
                tags_count[tag] = tags_count.get(tag, 0) + 1

        return {
            "total_examples": len(self._examples),
            "index_vectors": self._index.ntotal if self._index else 0,
            "by_source": sources,
            "top_tags": dict(sorted(tags_count.items(), key=lambda x: -x[1])[:15]),
        }
