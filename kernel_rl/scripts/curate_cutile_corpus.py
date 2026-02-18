#!/usr/bin/env python3
"""
Manual curation script for the cuTile corpus.

This script:
1. Loads the raw corpus
2. Applies manual fixes for each example
3. Removes duplicates (keeps best version)
4. Cleans up problem_spec text
5. Fixes incorrect tags
6. Saves the curated corpus

Run with: uv run python -m kernel_rl.scripts.curate_cutile_corpus
"""

import json
import re
from pathlib import Path


def clean_sphinx_text(text: str) -> str:
    """Remove all Sphinx/Docutils/Pandoc markup artifacts."""
    if not text:
        return ""

    # Remove Sphinx role markers like {.docutils .literal .notranslate}
    text = re.sub(r"\{\.[\w\s\-\.]+\}", "", text)

    # Remove [text]{...} patterns (keep the text)
    text = re.sub(r"\[([^\]]+)\]\{[^}]*\}", r"\1", text)

    # Remove [text](url) markdown links (keep the text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)

    # Remove pandoc div markers ::: {...}
    text = re.sub(r":{2,}\s*\{[^}]*\}", "", text)
    text = re.sub(r":{2,}", "", text)

    # Remove header link markers like [\#] or [#...]
    text = re.sub(r'\[\\?#[^\]]*\]', "", text)
    text = re.sub(r'#[a-z\-]+\"[^\"]*\"', "", text)

    # Remove inline backticks leaving the code
    text = re.sub(r"`([^`]+)`", r"\1", text)

    # Remove "Link to this heading" and similar
    text = re.sub(r"Link to this (?:heading|definition)", "", text, flags=re.IGNORECASE)

    # Clean up nav-link and other CSS class references
    text = re.sub(r"\.nav-link|\.reference|\.internal|\.external", "", text)

    # Remove leftover brackets and braces
    text = re.sub(r"\[\s*\]|\{\s*\}", "", text)

    # Remove highlight markers
    text = re.sub(r"\bhighlight\b", "", text)

    # Normalize whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" +\n", "\n", text)
    text = re.sub(r"^\s+", "", text)

    return text.strip()


# Manual problem_spec fixes for doc examples
DOC_PROBLEM_SPECS = {
    "cutile_nv-docs_ae3b5fcfae73": "Demonstrates basic vector addition in cuTile: load two tiles from input vectors, add them element-wise, and store the result. Shows ct.load, ct.store, and ct.launch usage.",
    "cutile_nv-docs_e7f2bf7d1af3": "Shows how to configure architecture-specific settings using sm_config dictionary with keys like 'sm_90', 'sm_100'.",
    "cutile_nv-docs_9c4f2b6f2e2f": "Demonstrates setting a default sm_config value for all GPU architectures.",
    "cutile_nv-docs_05aa4ad61455": "Shows performance hints for ct.load and ct.store: latency hints (1-10 for DRAM traffic intensity) and allow_tma flag to control TMA usage.",
    "cutile_nv-docs_6eb6b1d8da15": "Shows @ct.kernel decorator options: num_ctas (active CTAs per SM, 1-32) and opt_level (0-3).",
    "cutile_nv-docs_3d13dc8b7a00": "Demonstrates ct.Constant[T] type hints for compile-time constant parameters in kernel signatures.",
    "cutile_nv-docs_acb54e05bf37": "Complete example showing kernel definition with @ct.kernel, tile operations, and ct.launch with grid configuration.",
    "cutile_nv-docs_36ea059ed7e5": "Shows ct.bid(axis) to get the block ID along a given axis (0, 1, or 2).",
    "cutile_nv-docs_f10a5f5ea5c1": "Demonstrates ct.store(array, index, tile) to store a tile at a given tile index in a global array.",
    "cutile_nv-docs_ef1de37f5d91": "Shows ct.store with latency hint and allow_tma flag for performance tuning.",
    "cutile_nv-docs_c92915d93c2a": "Demonstrates ct.scatter(array, indices, tile) for indirect stores using index tiles.",
    "cutile_nv-docs_eb41fb02dfe7": "Shows how ct.scatter computes storage locations from index tiles with broadcasting.",
    "cutile_nv-docs_4b16807d4b68": "Demonstrates ct.gather(array, indices) for indirect loads using index tiles.",
    "cutile_nv-docs_adcf20a6c25f": "Shows how ct.gather computes load locations from index tiles with broadcasting.",
    "cutile_nv-docs_c460a0b1bfd7": "Demonstrates ct.printf for debugging: printing scalar values and tiles from within kernels.",
    "cutile_nv-docs_1b23aa6eb9af": "Shows ct.mma(a, b, acc) for matrix multiply-accumulate using tensor cores. Lists supported dtype combinations (f16->f16, bf16->f16, etc.).",
    "cutile_nv-docs_8bf5ebc91a10": "Demonstrates ct.load(array, index, shape) to load a tile from a global array at a given tile index.",
    "cutile_nv-docs_a1b2d96af4a6": "Shows how ct.load computes element positions from tile index and shape.",
    "cutile_nv-docs_ece420b1b25f": "Shows ct.load with latency hint, allow_tma flag, and padding_mode for out-of-bounds handling.",
    "cutile_nv-docs_1dbde84c3bb7": "Demonstrates the Tile class: item() to extract scalar from single-element tile.",
}

# Manual title fixes for doc examples
DOC_TITLES = {
    "cutile_nv-docs_ae3b5fcfae73": "cuTile: Vector Addition Example",
    "cutile_nv-docs_e7f2bf7d1af3": "cuTile: Architecture-Specific sm_config",
    "cutile_nv-docs_9c4f2b6f2e2f": "cuTile: Default sm_config Value",
    "cutile_nv-docs_05aa4ad61455": "cuTile: Performance Hints (latency, TMA)",
    "cutile_nv-docs_6eb6b1d8da15": "cuTile: @ct.kernel Decorator Options",
    "cutile_nv-docs_3d13dc8b7a00": "cuTile: ct.Constant Type Hints",
    "cutile_nv-docs_acb54e05bf37": "cuTile: Complete Kernel Example",
    "cutile_nv-docs_36ea059ed7e5": "cuTile API: ct.bid()",
    "cutile_nv-docs_f10a5f5ea5c1": "cuTile API: ct.store()",
    "cutile_nv-docs_ef1de37f5d91": "cuTile API: ct.store() with Hints",
    "cutile_nv-docs_c92915d93c2a": "cuTile API: ct.scatter()",
    "cutile_nv-docs_eb41fb02dfe7": "cuTile API: ct.scatter() Indexing",
    "cutile_nv-docs_4b16807d4b68": "cuTile API: ct.gather()",
    "cutile_nv-docs_adcf20a6c25f": "cuTile API: ct.gather() Indexing",
    "cutile_nv-docs_c460a0b1bfd7": "cuTile API: ct.printf()",
    "cutile_nv-docs_1b23aa6eb9af": "cuTile API: ct.mma() Tensor Cores",
    "cutile_nv-docs_8bf5ebc91a10": "cuTile API: ct.load()",
    "cutile_nv-docs_a1b2d96af4a6": "cuTile API: ct.load() Indexing",
    "cutile_nv-docs_ece420b1b25f": "cuTile API: ct.load() with Hints",
    "cutile_nv-docs_1dbde84c3bb7": "cuTile API: Tile.item()",
}

# Tag fixes for doc examples
DOC_TAGS = {
    "cutile_nv-docs_ae3b5fcfae73": ["cutile", "api", "elementwise", "load", "store", "launch"],
    "cutile_nv-docs_e7f2bf7d1af3": ["cutile", "api", "config"],
    "cutile_nv-docs_9c4f2b6f2e2f": ["cutile", "api", "config"],
    "cutile_nv-docs_05aa4ad61455": ["cutile", "api", "performance", "load", "store"],
    "cutile_nv-docs_6eb6b1d8da15": ["cutile", "api", "kernel", "config"],
    "cutile_nv-docs_3d13dc8b7a00": ["cutile", "api", "kernel", "constant"],
    "cutile_nv-docs_acb54e05bf37": ["cutile", "api", "kernel", "launch"],
    "cutile_nv-docs_36ea059ed7e5": ["cutile", "api", "indexing"],
    "cutile_nv-docs_f10a5f5ea5c1": ["cutile", "api", "store", "memory"],
    "cutile_nv-docs_ef1de37f5d91": ["cutile", "api", "store", "memory", "performance"],
    "cutile_nv-docs_c92915d93c2a": ["cutile", "api", "scatter", "indirect_access"],
    "cutile_nv-docs_eb41fb02dfe7": ["cutile", "api", "scatter", "indirect_access"],
    "cutile_nv-docs_4b16807d4b68": ["cutile", "api", "gather", "indirect_access"],
    "cutile_nv-docs_adcf20a6c25f": ["cutile", "api", "gather", "indirect_access"],
    "cutile_nv-docs_c460a0b1bfd7": ["cutile", "api", "debug", "printf"],
    "cutile_nv-docs_1b23aa6eb9af": ["cutile", "api", "mma", "tensor_core", "matmul"],
    "cutile_nv-docs_8bf5ebc91a10": ["cutile", "api", "load", "memory"],
    "cutile_nv-docs_a1b2d96af4a6": ["cutile", "api", "load", "memory"],
    "cutile_nv-docs_ece420b1b25f": ["cutile", "api", "load", "memory", "performance"],
    "cutile_nv-docs_1dbde84c3bb7": ["cutile", "api", "tile"],
}

# IDs to REMOVE (duplicates - keep cutile-python version as canonical)
DUPLICATES_TO_REMOVE = {
    # cuda-python duplicates (entire directory is duplicate of cutile-python)
    # Keep cutile-python versions, remove cuda-python
    # Note: These will be detected by source="cuda-python"

    # tilegym duplicates where cutile-python has same/better version
    "cutile_tilegym_0f2b7bda8f7d",  # matmul - keep cutile-python
    "cutile_tilegym_eb3d2b7c9a0f",  # fmha - keep cutile-python
    "cutile_tilegym_5e8e9f1a7e3c",  # rms_norm_gather - keep cutile-python
    "cutile_tilegym_9c4f2b6f2e2f",  # rms_norm_static - keep cutile-python

    # cutile-python duplicates (samples vs test/kernels)
    "cutile_cutile-python_5a8e9f1a7e3c",  # BatchMatMul.py (sample) - keep test version
    "cutile_cutile-python_7d8e9f1a7e3c",  # Transpose.py (sample) - keep test version
}

# Tag corrections for kernel examples (remove incorrect "conv" tag)
TAG_FIXES = {
    # Matmul kernels incorrectly tagged with "conv"
    "cutile_cutile-python_13041de6b28d": {"remove": ["conv"]},  # matmul
    "cutile_cutile-python_7a1c8e3b5f9d": {"remove": ["conv"]},  # persistent matmul
    "cutile_cutile-python_3b5f9d7a1c8e": {"remove": ["conv"]},  # batch matmul
    "cutile_tilegym_0f2b7bda8f7d": {"remove": ["conv"]},  # matmul
    "cutile_tilegym_9d7a1c8e3b5f": {"remove": ["conv"]},  # static persistent matmul

    # RMSNorm incorrectly tagged with "conv"
    "cutile_cutile-python_8e3b5f9d7a1c": {"remove": ["conv"]},  # rms_norm_static
    "cutile_tilegym_9c4f2b6f2e2f": {"remove": ["conv"]},  # rms_norm_static

    # FFT incorrectly tagged with "conv"
    "cutile_cutile-python_1c8e3b5f9d7a": {"remove": ["conv"]},  # fft

    # MoE stage kernels incorrectly tagged with "conv"
    "cutile_tilegym_2d7a1c8e3b5f": {"remove": ["conv"]},  # moe_align stage1
    "cutile_tilegym_3e8b5f9d7a1c": {"remove": ["conv"]},  # moe_align stage3
    "cutile_tilegym_4f9c6e8d7a1b": {"remove": ["conv"]},  # moe_align stage4

    # Group GEMM incorrectly tagged with "conv"
    "cutile_tilegym_5a1b8c9d7e3f": {"remove": ["conv"]},  # group_gemm

    # Softmax incorrectly tagged with "conv"
    "cutile_tilegym_6b2c9d8e7f4a": {"remove": ["conv"]},  # softmax

    # FFT sample incorrectly tagged with "rope"
    "cutile_cutile-python_8d4e6f9a1b3c": {"remove": ["rope"]},  # FFT.py
}


def curate_corpus():
    """Main curation function."""
    # Get path relative to kernel_rl repo root
    repo_root = Path(__file__).parent.parent.parent.parent
    input_path = repo_root / "cutile_ref/cutile_rag_examples.jsonl"
    output_path = repo_root / "cutile_ref/cutile_rag_examples_curated.jsonl"

    if not input_path.exists():
        # Try from current directory
        input_path = Path("../cutile_ref/cutile_rag_examples.jsonl")
        output_path = Path("../cutile_ref/cutile_rag_examples_curated.jsonl")

    # Load raw corpus
    examples = []
    with open(input_path) as f:
        for line in f:
            if line.strip():
                examples.append(json.loads(line))

    print(f"Loaded {len(examples)} raw examples")

    curated = []
    removed_dupes = 0
    fixed_docs = 0
    fixed_tags = 0

    for ex in examples:
        ex_id = ex["id"]

        # Skip cuda-python source entirely (duplicates of cutile-python)
        if ex["source"] == "cuda-python":
            removed_dupes += 1
            continue

        # Skip known duplicates
        if ex_id in DUPLICATES_TO_REMOVE:
            removed_dupes += 1
            continue

        # Fix doc examples
        if ex["source"] == "nv-docs":
            if ex_id in DOC_PROBLEM_SPECS:
                ex["problem_spec"] = DOC_PROBLEM_SPECS[ex_id]
                fixed_docs += 1
            else:
                # Clean up any missed ones
                ex["problem_spec"] = clean_sphinx_text(ex["problem_spec"])
                ex["context_text"] = clean_sphinx_text(ex["context_text"])

            if ex_id in DOC_TITLES:
                ex["title"] = DOC_TITLES[ex_id]
            else:
                ex["title"] = clean_sphinx_text(ex["title"])

            if ex_id in DOC_TAGS:
                ex["tags"] = DOC_TAGS[ex_id]

            ex["example_type"] = "api_example"

        # Fix incorrect tags
        if ex_id in TAG_FIXES:
            fixes = TAG_FIXES[ex_id]
            if "remove" in fixes:
                for tag in fixes["remove"]:
                    if tag in ex["tags"]:
                        ex["tags"].remove(tag)
                        fixed_tags += 1
            if "add" in fixes:
                for tag in fixes["add"]:
                    if tag not in ex["tags"]:
                        ex["tags"].append(tag)

        # General tag cleanup: remove "conv" from non-conv kernels
        kernel_name = ex.get("title", "").lower()
        if "conv" in ex["tags"] and "conv" not in kernel_name:
            # Check if it's actually a conv kernel by looking at the code
            if "convolution" not in ex.get("code", "").lower():
                ex["tags"].remove("conv")
                fixed_tags += 1

        curated.append(ex)

    # Save curated corpus
    with open(output_path, "w") as f:
        for ex in curated:
            f.write(json.dumps(ex) + "\n")

    print(f"\nCuration complete:")
    print(f"  - Removed {removed_dupes} duplicates")
    print(f"  - Fixed {fixed_docs} doc examples")
    print(f"  - Fixed {fixed_tags} incorrect tags")
    print(f"  - Final corpus: {len(curated)} examples")
    print(f"\nSaved to: {output_path}")

    # Print summary by source
    sources = {}
    for ex in curated:
        sources[ex["source"]] = sources.get(ex["source"], 0) + 1
    print(f"\nBy source: {sources}")

    # Print tag distribution
    tags = {}
    for ex in curated:
        for tag in ex["tags"]:
            tags[tag] = tags.get(tag, 0) + 1
    print(f"\nTop tags: {dict(sorted(tags.items(), key=lambda x: -x[1])[:15])}")


if __name__ == "__main__":
    curate_corpus()
