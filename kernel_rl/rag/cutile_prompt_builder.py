"""
cuTile RA-ICL prompt builder for generating cuTile kernels.

Integrates retrieved cuTile examples into prompts for LLM-based kernel generation.
"""

from __future__ import annotations

import logging
from typing import Literal

from kernel_rl.rag.cutile_corpus import CuTileExample
from kernel_rl.rag.cutile_retriever import CuTileRetriever

logger = logging.getLogger(__name__)


CUTILE_SYSTEM_PROMPT = """You are an expert GPU kernel developer specializing in NVIDIA cuTile.

cuTile is NVIDIA's tile-based programming model for writing high-performance GPU kernels in Python.
Key concepts:
- Kernels are decorated with `@ct.kernel` and operate on tiles of data
- `ct.load()` and `ct.store()` for tile-based memory access
- `ct.gather()` and `ct.scatter()` for indirect/indexed access
- `ct.mma()` for matrix multiply-accumulate (tensor cores)
- `ct.bid(0)`, `ct.bid(1)`, etc. for block IDs
- `ct.launch()` to launch kernels with a grid
- `ct.Constant[int]` for compile-time constant parameters

Your task is to write efficient cuTile kernels based on the problem specification.

When given a task, you should:
1. Analyze the operation being performed
2. Study the provided examples for relevant cuTile patterns
3. Write an optimized cuTile implementation
4. Include both the kernel function and the host launcher

Your solution must:
- Use proper cuTile APIs (ct.load, ct.store, ct.kernel decorator, etc.)
- Handle tile boundaries correctly
- Use appropriate data types and tile sizes
- Include the launch code showing grid configuration

You MUST respond in exactly this format:

<think>
1-5 short bullet points describing:
- What cuTile operations you will use
- Key implementation details (tile sizes, memory access patterns)
- Any constraints or edge cases to handle

Keep this section under 150 tokens.
</think>

<KERNEL>
```python
import cuda.tile as ct
import torch

# Your complete cuTile implementation here
@ct.kernel
def my_kernel(...):
    ...

def launch_kernel(...):
    # Grid configuration and launch
    ...
```
</KERNEL>
"""


CUTILE_EXAMPLE_TEMPLATE = """
### Example {idx}: {title}

**Task:** {problem_spec}

**cuTile Implementation:**
```python
{code}
```
"""


CUTILE_PROBLEM_TEMPLATE = """
## Your Task

Write a cuTile kernel for the following operation:

**Operation:** {task_description}

{shape_info}

Write your cuTile implementation including both the kernel function and the launcher.

Remember to use the required format: <think>...</think> followed by <KERNEL>...</KERNEL>.
"""


class CuTilePromptBuilder:
    """
    Builds prompts with retrieved cuTile examples for RA-ICL.

    Usage:
        retriever = CuTileRetriever.load("cutile_rag_index")
        builder = CuTilePromptBuilder(retriever)

        prompt = builder.build_prompt(
            task_description="Element-wise vector addition of two float32 arrays",
            k=3,
        )
    """

    def __init__(
        self,
        retriever: CuTileRetriever,
        max_example_len: int = 12000,
    ):
        """
        Initialize prompt builder.

        Args:
            retriever: Loaded CuTileRetriever instance
            max_example_len: Max chars per example (truncate long ones)
        """
        self.retriever = retriever
        self.max_example_len = max_example_len

    def build_system_prompt(self) -> str:
        """Build the system prompt for cuTile generation."""
        return CUTILE_SYSTEM_PROMPT

    def build_prompt(
        self,
        task_description: str,
        k: int = 3,
        shape_info: str = "",
        include_system: bool = False,
        filter_tags: list[str] | None = None,
    ) -> str:
        """
        Build a prompt with retrieved cuTile examples.

        Args:
            task_description: Natural language description of the kernel to write
            k: Number of examples to retrieve
            shape_info: Optional additional shape/dimension information
            include_system: Whether to include system prompt
            filter_tags: Optional tags to filter examples by

        Returns:
            Complete prompt string
        """
        # Retrieve similar examples
        results = self.retriever.retrieve(task_description, k=k, tags=filter_tags)

        # Build prompt parts
        parts = []

        # Optional system prompt
        if include_system:
            parts.append(self.build_system_prompt())
            parts.append("\n---\n")

        # Add examples section
        if results:
            parts.append("## cuTile Examples for Reference\n")
            parts.append("Study these cuTile kernel examples:\n")

            for idx, (score, example) in enumerate(results, 1):
                example_text = self._format_example(example, idx)
                parts.append(example_text)

            parts.append("\n---\n")

        # Add the actual problem
        parts.append(CUTILE_PROBLEM_TEMPLATE.format(
            task_description=task_description,
            shape_info=f"\n**Shape Information:** {shape_info}\n" if shape_info else "",
        ))

        return "".join(parts)

    def _format_example(
        self,
        example: CuTileExample,
        idx: int,
    ) -> str:
        """Format a single cuTile example for the prompt."""
        code = example.code

        # Truncate long code
        if len(code) > self.max_example_len:
            code = code[: self.max_example_len] + "\n# ... (truncated)"

        return CUTILE_EXAMPLE_TEMPLATE.format(
            idx=idx,
            title=example.title,
            problem_spec=example.problem_spec[:500] if example.problem_spec else "N/A",
            code=code.strip(),
        )

    def get_messages(
        self,
        task_description: str,
        k: int = 3,
        shape_info: str = "",
        filter_tags: list[str] | None = None,
    ) -> list[dict[str, str]]:
        """
        Get prompt as message list (for chat models).

        Returns:
            List of {"role": ..., "content": ...} dicts
        """
        return [
            {"role": "system", "content": self.build_system_prompt()},
            {"role": "user", "content": self.build_prompt(
                task_description, k, shape_info, include_system=False, filter_tags=filter_tags
            )},
        ]


def get_cutile_raicl_prompt(
    task_description: str,
    retriever: CuTileRetriever,
    k: int = 3,
    shape_info: str = "",
) -> str:
    """
    Convenience function to get a cuTile RA-ICL prompt.

    Args:
        task_description: Natural language description of the kernel
        retriever: Loaded CuTileRetriever instance
        k: Number of examples
        shape_info: Optional shape information

    Returns:
        Complete prompt string
    """
    builder = CuTilePromptBuilder(retriever)
    return builder.build_prompt(task_description, k, shape_info)
