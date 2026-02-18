#!/usr/bin/env python3
"""
Build cuTile RA-ICL corpus and RAG index from local cuTile reference materials.

This script:
1. Mines cuTile examples from cutile_ref/ directory
2. Creates a JSONL corpus file with structured examples
3. Builds a FAISS index for semantic retrieval

Usage:
    # Build corpus and index (default paths)
    uv run python -m kernel_rl.scripts.build_cutile_rag_index

    # Custom paths
    uv run python -m kernel_rl.scripts.build_cutile_rag_index \
        --cutile-ref ./cutile_ref \
        --output ./cutile_rag_index \
        --corpus ./cutile_ref/cutile_rag_examples.jsonl

    # Only build corpus (no index)
    uv run python -m kernel_rl.scripts.build_cutile_rag_index --corpus-only

    # Only build index from existing corpus
    uv run python -m kernel_rl.scripts.build_cutile_rag_index --index-only
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def build_corpus(cutile_ref_path: Path, corpus_output: Path) -> int:
    """Build the cuTile corpus from reference materials."""
    from kernel_rl.rag.cutile_corpus import CuTileCorpusBuilder

    logger.info(f"Building cuTile corpus from {cutile_ref_path}")

    builder = CuTileCorpusBuilder(cutile_ref_path)
    examples = builder.build()

    if len(examples) == 0:
        logger.error("No examples extracted! Check cutile_ref directory structure.")
        return 0

    builder.save_jsonl(corpus_output)

    # Print statistics
    sources = {}
    types = {}
    for ex in examples:
        sources[ex.source] = sources.get(ex.source, 0) + 1
        types[ex.example_type] = types.get(ex.example_type, 0) + 1

    logger.info("Corpus statistics:")
    logger.info(f"  Total examples: {len(examples)}")
    logger.info(f"  By source: {sources}")
    logger.info(f"  By type: {types}")

    return len(examples)


def build_index(corpus_path: Path, index_output: Path, model_name: str, batch_size: int) -> None:
    """Build the RAG index from corpus."""
    from kernel_rl.rag.cutile_corpus import CuTileCorpus
    from kernel_rl.rag.cutile_retriever import CuTileRetriever

    logger.info(f"Loading corpus from {corpus_path}")

    corpus = CuTileCorpus(corpus_path)
    corpus.load()

    if len(corpus) == 0:
        logger.error("Empty corpus! Run with --corpus-only first or check corpus file.")
        sys.exit(1)

    logger.info(f"Building index with {model_name}...")
    retriever = CuTileRetriever(model_name=model_name)
    retriever.build_index(corpus, batch_size=batch_size)

    logger.info(f"Saving index to {index_output}")
    retriever.save(index_output)


def test_retrieval(index_path: Path) -> None:
    """Run a quick test of the retrieval system."""
    from kernel_rl.rag.cutile_retriever import CuTileRetriever

    logger.info("Testing retrieval...")

    retriever = CuTileRetriever.load(index_path)

    test_queries = [
        "vector addition element-wise",
        "matrix multiplication GEMM",
        "softmax normalization",
        "RMS normalization layer",
        "attention mechanism",
    ]

    for query in test_queries:
        results = retriever.retrieve(query, k=2)
        logger.info(f"\nQuery: '{query}'")
        for score, example in results:
            logger.info(f"  [{score:.3f}] {example.title}")


def main():
    parser = argparse.ArgumentParser(
        description="Build cuTile RA-ICL corpus and RAG index",
    )
    parser.add_argument(
        "--cutile-ref",
        type=str,
        default="./cutile_ref",
        help="Path to cutile_ref directory with source materials",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="./cutile_rag_index",
        help="Output directory for the RAG index",
    )
    parser.add_argument(
        "--corpus",
        type=str,
        default="./cutile_ref/cutile_rag_examples.jsonl",
        help="Path for the corpus JSONL file",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="bge-small",
        help="Embedding model (MLX registry name or sentence-transformers name)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for embedding",
    )
    parser.add_argument(
        "--corpus-only",
        action="store_true",
        help="Only build corpus, skip index creation",
    )
    parser.add_argument(
        "--index-only",
        action="store_true",
        help="Only build index from existing corpus",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run retrieval test after building",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    cutile_ref_path = Path(args.cutile_ref)
    corpus_path = Path(args.corpus)
    index_path = Path(args.output)

    # Validate inputs
    if not args.index_only and not cutile_ref_path.exists():
        logger.error(f"cutile_ref directory not found: {cutile_ref_path}")
        sys.exit(1)

    if args.index_only and not corpus_path.exists():
        logger.error(f"Corpus file not found: {corpus_path}")
        logger.error("Run without --index-only first to build the corpus")
        sys.exit(1)

    # Build corpus
    if not args.index_only:
        num_examples = build_corpus(cutile_ref_path, corpus_path)
        if num_examples == 0:
            sys.exit(1)

    # Build index
    if not args.corpus_only:
        build_index(corpus_path, index_path, args.model, args.batch_size)

    # Test retrieval
    if args.test and not args.corpus_only:
        test_retrieval(index_path)

    logger.info("Done!")


if __name__ == "__main__":
    main()
