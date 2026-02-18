"""
Retrieval-Augmented In-Context Learning (RA-ICL) for kernel generation.

Supports multiple kernel backends:
- Triton: Uses KernelBook as retrieval corpus
- CUDA: Uses AI-CUDA-Engineer-Archive (Sakana) as retrieval corpus
- cuTile: Uses curated examples from NVIDIA cuTile documentation and repos

Supports multiple embedding backends:
- MLX (Apple Silicon) - fastest on Mac
- CUDA (NVIDIA GPUs) - fastest on Linux/Windows with GPU
- MPS (Apple Metal via PyTorch) - fallback for Mac
- CPU - universal fallback
"""

from kernel_rl.rag.corpus import KernelCorpus, KernelExample
from kernel_rl.rag.embeddings import (
    BaseEmbedder,
    EmbeddingBackend,
    MLXEmbedder,
    SentenceTransformerEmbedder,
    create_embedder,
    detect_best_backend,
)
from kernel_rl.rag.retriever import KernelRetriever
from kernel_rl.rag.prompt_builder import RAICLPromptBuilder

# cuTile-specific imports
from kernel_rl.rag.cutile_corpus import (
    CuTileExample,
    CuTileCorpus,
    CuTileCorpusBuilder,
)
from kernel_rl.rag.cutile_retriever import CuTileRetriever
from kernel_rl.rag.cutile_prompt_builder import (
    CuTilePromptBuilder,
    get_cutile_raicl_prompt,
)

__all__ = [
    # Original Triton/CUDA corpus
    "KernelCorpus",
    "KernelExample",
    "KernelRetriever",
    "RAICLPromptBuilder",
    # cuTile corpus
    "CuTileExample",
    "CuTileCorpus",
    "CuTileCorpusBuilder",
    "CuTileRetriever",
    "CuTilePromptBuilder",
    "get_cutile_raicl_prompt",
    # Embedding backends
    "BaseEmbedder",
    "EmbeddingBackend",
    "MLXEmbedder",
    "SentenceTransformerEmbedder",
    "create_embedder",
    "detect_best_backend",
]
