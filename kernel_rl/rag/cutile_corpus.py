"""
cuTile RA-ICL corpus builder for extracting high-quality kernel examples.

This module mines cuTile examples from:
1. cutile-nv-docs/ - Official NVIDIA documentation
2. cutile-python/ - Official cuTile Python repository (samples & tests)
3. TileGym/ - NVIDIA's tile-based kernel examples
4. cutile-cuda-python/ - cuTile examples from CUDA Python meta-repo

The corpus is designed for retrieval-augmented in-context learning (RA-ICL)
to help LLMs generate cuTile kernels.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterator, Literal

logger = logging.getLogger(__name__)


@dataclass
class CuTileExample:
    """
    A single cuTile example for RA-ICL.

    This captures both the kernel implementation and the context needed
    to understand and reproduce it.
    """
    # Identifiers
    id: str
    backend: Literal["cutile"] = "cutile"
    source: str = ""  # e.g., "nv-docs", "cutile-python", "tilegym", "cuda-python"
    file_path: str = ""

    # Classification
    example_type: str = ""  # "kernel", "doc_example", "test_case", "benchmark"

    # Content
    title: str = ""  # Human-readable name
    problem_spec: str = ""  # Natural language description of task
    code: str = ""  # The cuTile kernel + minimal host launcher
    context_text: str = ""  # Additional docs/comments

    # Metadata
    tags: list[str] = field(default_factory=list)

    def __hash__(self) -> int:
        return hash(self.id)

    def __eq__(self, other) -> bool:
        if not isinstance(other, CuTileExample):
            return False
        return self.id == other.id

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "CuTileExample":
        """Create from dictionary."""
        return cls(**data)

    def get_embedding_text(self) -> str:
        """
        Get text for embedding.

        Combines problem_spec and code for semantic search.
        """
        parts = []
        if self.title:
            parts.append(f"Task: {self.title}")
        if self.problem_spec:
            parts.append(f"Description: {self.problem_spec}")
        if self.code:
            parts.append(f"Code:\n{self.code}")
        return "\n\n".join(parts)


def generate_id(content: str, source: str, file_path: str) -> str:
    """Generate a stable ID for an example."""
    h = hashlib.md5(f"{source}:{file_path}:{content[:500]}".encode()).hexdigest()[:12]
    return f"cutile_{source}_{h}"


class CuTileKernelExtractor:
    """
    Extract cuTile kernels and their context from Python files.
    """

    # Patterns to identify cuTile kernels
    KERNEL_DECORATORS = ["@ct.kernel", "@cuda.tile.kernel"]

    # Common operation patterns for tagging
    OPERATION_PATTERNS = {
        "matmul": r"(matmul|gemm|mma|matrix.?mult)",
        "attention": r"(attention|flash.?attn|self.?attn|mha|mla)",
        "softmax": r"softmax",
        "layernorm": r"(layer.?norm|ln)",
        "rmsnorm": r"(rms.?norm|rmsnorm)",
        "reduction": r"(ct\.sum|ct\.max|ct\.min|ct\.prod|reduction)",
        "elementwise": r"(elementwise|vec.?add|element.?wise)",
        "transpose": r"transpose",
        "fft": r"fft",
        "conv": r"conv",
        "activation": r"(silu|gelu|relu|sigmoid|tanh)",
        "normalization": r"(norm|normalize)",
        "moe": r"(moe|mixture.?of.?experts|fused.?moe)",
        "rope": r"rope|rotary",
        "scan": r"(scan|cumsum|cumprod)",
    }

    def __init__(self, source: str, base_path: Path):
        self.source = source
        self.base_path = base_path

    def extract_from_file(self, file_path: Path) -> list[CuTileExample]:
        """Extract all cuTile examples from a Python file."""
        try:
            content = file_path.read_text(encoding="utf-8")
        except Exception as e:
            logger.warning(f"Failed to read {file_path}: {e}")
            return []

        # Skip files without cuTile imports
        if "cuda.tile" not in content and "import ct" not in content:
            return []

        examples = []

        try:
            tree = ast.parse(content)
        except SyntaxError as e:
            logger.warning(f"Failed to parse {file_path}: {e}")
            return []

        # Find all kernel functions and their launchers
        kernels = self._find_kernels(tree, content)
        launchers = self._find_launchers(tree, content)

        rel_path = str(file_path.relative_to(self.base_path))

        for kernel_name, kernel_info in kernels.items():
            # Try to find a matching launcher
            launcher_code = ""
            for launcher_name, launcher_info in launchers.items():
                if kernel_name in launcher_info.get("kernel_refs", []):
                    launcher_code = launcher_info.get("code", "")
                    break

            # Extract the full example
            code = kernel_info["code"]
            if launcher_code:
                code = f"{code}\n\n# Host launcher:\n{launcher_code}"

            # Generate problem spec from docstring and context
            problem_spec = self._synthesize_problem_spec(
                kernel_name,
                kernel_info.get("docstring", ""),
                kernel_info.get("params", []),
            )

            # Infer tags from code and name
            tags = self._infer_tags(kernel_name, code)

            # Generate title
            title = self._generate_title(kernel_name, tags)

            example = CuTileExample(
                id=generate_id(code, self.source, rel_path),
                source=self.source,
                file_path=rel_path,
                example_type="kernel",
                title=title,
                problem_spec=problem_spec,
                code=code,
                context_text=kernel_info.get("docstring", ""),
                tags=tags,
            )
            examples.append(example)

        return examples

    def _find_kernels(self, tree: ast.AST, source: str) -> dict:
        """Find all @ct.kernel decorated functions."""
        kernels = {}

        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue

            # Check for kernel decorator
            is_kernel = False
            for decorator in node.decorator_list:
                dec_str = ast.unparse(decorator)
                if any(kd in dec_str for kd in ["ct.kernel", "cuda.tile.kernel"]):
                    is_kernel = True
                    break

            if not is_kernel:
                continue

            # Extract kernel info
            kernel_source = ast.get_source_segment(source, node)
            docstring = ast.get_docstring(node) or ""

            # Get parameters
            params = []
            for arg in node.args.args:
                param_name = arg.arg
                annotation = ""
                if arg.annotation:
                    annotation = ast.unparse(arg.annotation)
                params.append({"name": param_name, "annotation": annotation})

            kernels[node.name] = {
                "code": kernel_source,
                "docstring": docstring,
                "params": params,
                "lineno": node.lineno,
            }

        return kernels

    def _find_launchers(self, tree: ast.AST, source: str) -> dict:
        """Find functions that launch cuTile kernels."""
        launchers = {}

        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue

            # Skip kernel functions themselves
            is_kernel = any(
                "kernel" in ast.unparse(d).lower()
                for d in node.decorator_list
            )
            if is_kernel:
                continue

            # Check if function contains ct.launch call
            func_source = ast.get_source_segment(source, node)
            if not func_source or "ct.launch" not in func_source:
                continue

            # Find referenced kernel names
            kernel_refs = []
            for sub_node in ast.walk(node):
                if isinstance(sub_node, ast.Call):
                    call_str = ast.unparse(sub_node)
                    if "ct.launch" in call_str:
                        # Try to extract kernel name from launch args
                        for arg in sub_node.args:
                            arg_str = ast.unparse(arg)
                            if "_kernel" in arg_str or "kernel" in arg_str.lower():
                                kernel_refs.append(arg_str)

            launchers[node.name] = {
                "code": func_source,
                "kernel_refs": kernel_refs,
            }

        return launchers

    def _synthesize_problem_spec(
        self,
        kernel_name: str,
        docstring: str,
        params: list[dict],
    ) -> str:
        """Generate a problem specification from available info."""
        parts = []

        # Use docstring if available
        if docstring:
            # Take first paragraph as main description
            paragraphs = docstring.strip().split("\n\n")
            if paragraphs:
                main_desc = paragraphs[0].strip()
                # Clean up docstring formatting
                main_desc = re.sub(r"\s+", " ", main_desc)
                parts.append(main_desc)
        else:
            # Generate from kernel name
            readable_name = kernel_name.replace("_", " ").replace("kernel", "").strip()
            parts.append(f"Implement a cuTile kernel for {readable_name}.")

        # Add parameter info
        param_desc = []
        for p in params:
            if p["annotation"]:
                param_desc.append(f"{p['name']}: {p['annotation']}")

        if param_desc:
            parts.append(f"Parameters: {', '.join(param_desc)}")

        return " ".join(parts)

    def _infer_tags(self, kernel_name: str, code: str) -> list[str]:
        """Infer tags from kernel name and code."""
        tags = ["cutile"]

        text = f"{kernel_name} {code}".lower()

        for tag, pattern in self.OPERATION_PATTERNS.items():
            if re.search(pattern, text, re.IGNORECASE):
                tags.append(tag)

        # Add dimensionality tags
        if "1d" in text or "1_d" in text:
            tags.append("1d")
        if "2d" in text or "2_d" in text:
            tags.append("2d")
        if "3d" in text or "3_d" in text:
            tags.append("3d")
        if "batch" in text:
            tags.append("batched")

        # Add feature tags
        if "persistent" in text:
            tags.append("persistent")
        if "split_k" in text or "splitk" in text:
            tags.append("split_k")
        if "gather" in text or "scatter" in text:
            tags.append("indirect_access")
        if "ct.mma" in code:
            tags.append("tensor_core")
        if "atomic" in text:
            tags.append("atomic")

        return list(set(tags))

    def _generate_title(self, kernel_name: str, tags: list[str]) -> str:
        """Generate a human-readable title."""
        # Clean up kernel name
        name = kernel_name.replace("_kernel", "").replace("kernel_", "")
        name = name.replace("_", " ").title()

        # Add qualifier from tags
        qualifiers = []
        if "batched" in tags:
            qualifiers.append("Batched")
        if "persistent" in tags:
            qualifiers.append("Persistent")
        if "split_k" in tags:
            qualifiers.append("Split-K")

        if qualifiers:
            return f"{' '.join(qualifiers)} {name} in cuTile"
        return f"{name} in cuTile"


class CuTileDocExtractor:
    """
    Extract cuTile examples from markdown documentation.
    """

    def __init__(self, source: str, base_path: Path):
        self.source = source
        self.base_path = base_path

    def extract_from_file(self, file_path: Path) -> list[CuTileExample]:
        """Extract examples from a markdown documentation file."""
        try:
            content = file_path.read_text(encoding="utf-8")
        except Exception as e:
            logger.warning(f"Failed to read {file_path}: {e}")
            return []

        examples = []
        rel_path = str(file_path.relative_to(self.base_path))

        # Extract code blocks with surrounding context
        code_blocks = self._extract_code_blocks(content)

        for idx, block in enumerate(code_blocks):
            if not self._is_cutile_code(block["code"]):
                continue

            # Get title from filename or heading
            title = self._extract_title(file_path, block.get("heading", ""))

            example = CuTileExample(
                id=generate_id(block["code"], self.source, f"{rel_path}:{idx}"),
                source=self.source,
                file_path=rel_path,
                example_type="doc_example",
                title=title,
                problem_spec=block.get("context", ""),
                code=block["code"],
                context_text=block.get("context", ""),
                tags=["cutile", "documentation"],
            )
            examples.append(example)

        return examples

    def _extract_code_blocks(self, content: str) -> list[dict]:
        """Extract code blocks with their surrounding context."""
        blocks = []

        # Pattern for fenced code blocks
        code_pattern = r"```(?:python|py)?\n(.*?)```"

        # Also handle pandoc-style code blocks (indented or ::: highlight)
        highlight_pattern = r"::: highlight\n(.*?):::"

        for match in re.finditer(code_pattern, content, re.DOTALL):
            code = match.group(1).strip()
            start = match.start()

            # Get context (text before the code block)
            context_start = max(0, start - 500)
            context = content[context_start:start].strip()

            # Clean up pandoc artifacts from context
            context = self._clean_pandoc_text(context)

            # Find nearest heading
            heading = self._find_nearest_heading(content, start)

            blocks.append({
                "code": code,
                "context": context[-300:] if len(context) > 300 else context,  # Limit context size
                "heading": heading,
            })

        # Also try highlight pattern
        for match in re.finditer(highlight_pattern, content, re.DOTALL):
            code = match.group(1).strip()
            start = match.start()

            context_start = max(0, start - 500)
            context = content[context_start:start].strip()
            context = self._clean_pandoc_text(context)
            heading = self._find_nearest_heading(content, start)

            blocks.append({
                "code": code,
                "context": context[-300:] if len(context) > 300 else context,
                "heading": heading,
            })

        return blocks

    def _clean_pandoc_text(self, text: str) -> str:
        """Clean up pandoc/markdown artifacts."""
        # Remove pandoc div markers
        text = re.sub(r":{2,}\s*\{[^}]*\}", "", text)
        text = re.sub(r":{2,}", "", text)
        # Remove link formatting artifacts
        text = re.sub(r"\[([^\]]+)\]\{[^}]*\}", r"\1", text)
        text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
        # Clean up excessive whitespace
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        return text.strip()

    def _find_nearest_heading(self, content: str, pos: int) -> str:
        """Find the nearest heading before the given position."""
        # Look for markdown headings
        heading_pattern = r"^#+\s+(.+?)(?:\[#|$)"

        search_content = content[:pos]
        headings = list(re.finditer(heading_pattern, search_content, re.MULTILINE))

        if headings:
            return headings[-1].group(1).strip()
        return ""

    def _is_cutile_code(self, code: str) -> bool:
        """Check if code is cuTile-related."""
        cutile_markers = [
            "cuda.tile",
            "import ct",
            "@ct.kernel",
            "ct.load",
            "ct.store",
            "ct.launch",
            "ct.bid",
            "ct.gather",
            "ct.scatter",
            "ct.mma",
        ]
        return any(marker in code for marker in cutile_markers)

    def _extract_title(self, file_path: Path, heading: str) -> str:
        """Generate a title from file path or heading."""
        if heading:
            return f"cuTile: {heading}"

        # Use filename
        name = file_path.stem.replace("_", " ").replace(".", " ").title()
        return f"cuTile: {name}"


class CuTileCorpusBuilder:
    """
    Build a cuTile RA-ICL corpus from local reference materials.

    Usage:
        builder = CuTileCorpusBuilder("cutile_ref")
        corpus = builder.build()
        builder.save_jsonl("cutile_ref/cutile_rag_examples.jsonl")
    """

    # Source directory mappings
    SOURCE_DIRS = {
        "nv-docs": "cutile-nv-docs",
        "cutile-python": "cutile-python",
        "tilegym": "TileGym",
        "cuda-python": "cutile-cuda-python",
    }

    def __init__(self, base_path: str | Path):
        self.base_path = Path(base_path)
        self._examples: list[CuTileExample] = []

    def build(self) -> list[CuTileExample]:
        """Build the corpus from all sources."""
        self._examples = []

        # Process documentation
        self._process_docs()

        # Process code repositories
        self._process_code_repos()

        # Deduplicate
        self._deduplicate()

        logger.info(f"Built corpus with {len(self._examples)} cuTile examples")
        return self._examples

    def _process_docs(self) -> None:
        """Process markdown documentation."""
        docs_dir = self.base_path / self.SOURCE_DIRS["nv-docs"]
        if not docs_dir.exists():
            logger.warning(f"Documentation directory not found: {docs_dir}")
            return

        extractor = CuTileDocExtractor("nv-docs", self.base_path)

        for md_file in docs_dir.rglob("*.md"):
            examples = extractor.extract_from_file(md_file)
            self._examples.extend(examples)
            if examples:
                logger.debug(f"Extracted {len(examples)} examples from {md_file.name}")

        logger.info(f"Processed docs: {len([e for e in self._examples if e.source == 'nv-docs'])} examples")

    def _process_code_repos(self) -> None:
        """Process Python code repositories."""
        code_sources = {
            "cutile-python": ["test/kernels", "samples"],
            "tilegym": ["src/tilegym/ops/cutile", "tests"],
            "cuda-python": ["kernels", "samples"],
        }

        for source_name, subdirs in code_sources.items():
            source_dir = self.base_path / self.SOURCE_DIRS[source_name]
            if not source_dir.exists():
                logger.warning(f"Source directory not found: {source_dir}")
                continue

            extractor = CuTileKernelExtractor(source_name, self.base_path)

            # Process specified subdirectories
            for subdir in subdirs:
                target_dir = source_dir / subdir
                if not target_dir.exists():
                    continue

                for py_file in target_dir.rglob("*.py"):
                    # Skip test files that don't contain kernels
                    if py_file.name.startswith("test_") and "kernel" not in py_file.name:
                        # Still try to extract, but be more selective
                        pass

                    examples = extractor.extract_from_file(py_file)
                    self._examples.extend(examples)
                    if examples:
                        logger.debug(f"Extracted {len(examples)} examples from {py_file.name}")

            # Also scan root for kernel files
            for py_file in source_dir.glob("*.py"):
                examples = extractor.extract_from_file(py_file)
                self._examples.extend(examples)

            count = len([e for e in self._examples if e.source == source_name])
            logger.info(f"Processed {source_name}: {count} examples")

    def _deduplicate(self) -> None:
        """Remove duplicate examples based on code similarity."""
        seen_codes = set()
        unique_examples = []

        for example in self._examples:
            # Normalize code for comparison
            code_hash = hashlib.md5(
                re.sub(r"\s+", " ", example.code).encode()
            ).hexdigest()

            if code_hash not in seen_codes:
                seen_codes.add(code_hash)
                unique_examples.append(example)

        removed = len(self._examples) - len(unique_examples)
        if removed > 0:
            logger.info(f"Removed {removed} duplicate examples")

        self._examples = unique_examples

    def save_jsonl(self, output_path: str | Path) -> None:
        """Save corpus to JSONL file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            for example in self._examples:
                f.write(json.dumps(example.to_dict()) + "\n")

        logger.info(f"Saved {len(self._examples)} examples to {output_path}")

    @classmethod
    def load_jsonl(cls, input_path: str | Path) -> list[CuTileExample]:
        """Load corpus from JSONL file."""
        examples = []

        with open(input_path) as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    examples.append(CuTileExample.from_dict(data))

        logger.info(f"Loaded {len(examples)} examples from {input_path}")
        return examples


class CuTileCorpus:
    """
    Unified cuTile corpus compatible with KernelRetriever.

    Usage:
        corpus = CuTileCorpus()
        corpus.load("cutile_ref/cutile_rag_examples.jsonl")

        for example in corpus:
            print(example.title)
    """

    def __init__(self, jsonl_path: str | Path | None = None):
        self.jsonl_path = Path(jsonl_path) if jsonl_path else None
        self._examples: list[CuTileExample] = []
        self._loaded = False

    def load(self, jsonl_path: str | Path | None = None) -> None:
        """Load examples from JSONL file."""
        if jsonl_path:
            self.jsonl_path = Path(jsonl_path)

        if not self.jsonl_path or not self.jsonl_path.exists():
            raise FileNotFoundError(f"Corpus file not found: {self.jsonl_path}")

        self._examples = CuTileCorpusBuilder.load_jsonl(self.jsonl_path)
        self._loaded = True

    def __len__(self) -> int:
        return len(self._examples)

    def __iter__(self) -> Iterator[CuTileExample]:
        return iter(self._examples)

    def __getitem__(self, idx: int) -> CuTileExample:
        return self._examples[idx]

    def get_embedding_texts(self) -> list[str]:
        """Get texts for embedding (compatible with retriever)."""
        return [ex.get_embedding_text() for ex in self._examples]

    def filter_by_tags(self, tags: list[str]) -> list[CuTileExample]:
        """Filter examples that have any of the specified tags."""
        return [
            ex for ex in self._examples
            if any(tag in ex.tags for tag in tags)
        ]

    def get_stats(self) -> dict:
        """Get corpus statistics."""
        sources = {}
        tags = {}
        types = {}

        for ex in self._examples:
            sources[ex.source] = sources.get(ex.source, 0) + 1
            types[ex.example_type] = types.get(ex.example_type, 0) + 1
            for tag in ex.tags:
                tags[tag] = tags.get(tag, 0) + 1

        return {
            "total_examples": len(self._examples),
            "by_source": sources,
            "by_type": types,
            "top_tags": dict(sorted(tags.items(), key=lambda x: -x[1])[:20]),
        }
