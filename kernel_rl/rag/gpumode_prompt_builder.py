"""
GPU Mode prompt builder.

Constructs prompts for GPU Mode tasks (custom_kernel function-based format).
Each task provides its own reference.py, task.py, and submission template,
so prompts are self-contained without needing external datasets.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kernel_rl.envs.gpumode_client import GPUModeProblem

logger = logging.getLogger(__name__)


GPUMODE_SYSTEM_PROMPT_WITH_THINK = """You are an expert GPU kernel developer. Your task is to optimize operations by writing efficient custom GPU kernels for GPU Mode competition tasks.

When given a task description, reference implementation, and type definitions, write an optimized kernel implementation as a `custom_kernel` function.

Your solution must:
- Implement `def custom_kernel(data: input_t) -> output_t`
- Produce correct results matching the reference implementation
- Use custom GPU kernels (Triton, CUDA, cuTile, etc.), not just PyTorch operations
- Handle all test cases defined in the task specification

You MUST respond in exactly this format:

<think>
1-5 short bullet points describing:
- What optimization strategy you will use
- Key implementation details (tiling, memory layout, etc.)
- Any constraints or edge cases to handle

Keep this section under 150 tokens.
</think>

<KERNEL>
```python
# Your complete optimized implementation here
def custom_kernel(data: input_t) -> output_t:
    ...
```
</KERNEL>"""

GPUMODE_SYSTEM_PROMPT_NO_THINK = """You are an expert GPU kernel developer. Your task is to optimize operations by writing efficient custom GPU kernels for GPU Mode competition tasks.

When given a task description, reference implementation, and type definitions, write an optimized kernel implementation as a `custom_kernel` function.

Your solution must:
- Implement `def custom_kernel(data: input_t) -> output_t`
- Produce correct results matching the reference implementation
- Use custom GPU kernels (Triton, CUDA, cuTile, etc.), not just PyTorch operations
- Handle all test cases defined in the task specification

You MUST respond in exactly this format:

<KERNEL>
```python
# Your complete optimized implementation here
def custom_kernel(data: input_t) -> output_t:
    ...
```
</KERNEL>"""

GPUMODE_PROBLEM_TEMPLATE = """## Task: {task_name}

{task_description}

## Input/Output Types
```python
{task_types}
```

## Reference Implementation
```python
{ref_code}
```

## Submission Format

Implement `def custom_kernel(data: input_t) -> output_t`.

Key rules:
- `data` is a tuple matching `input_t` from the type definitions above
- Load weights via `nn.Parameter(weights["key"])` - do NOT initialize weights in a constructor
- Return the result matching `output_t`
- Use custom GPU kernels (Triton, CUDA, etc.) for the core computation
- Do NOT use `torch.nn.functional` or high-level PyTorch ops for the main computation
- Do NOT import or call the reference implementation

## Your Implementation

{format_reminder}
"""

GPUMODE_REFINEMENT_TEMPLATE = """
## Previous Attempt (Turn {turn})

```python
{previous_kernel}
```

## Evaluation Feedback
- **Status**: {error_category}
- **Compiled**: {compiled}
- **Tests Passed**: {tests_passed}/{tests_total}
{speedup_line}

{error_section}

## Instructions

{guidance}

Keep what works. Do not change the function signature. Do not use PyTorch APIs for the core computation.
"""

GPUMODE_ERROR_SECTION_TEMPLATE = """### Error Details
```
{error_text}
```
"""


def build_gpumode_prompt(problem: "GPUModeProblem") -> str:
    """
    Build a zero-shot prompt for a GPU Mode task.

    Args:
        problem: GPUModeProblem instance

    Returns:
        Complete prompt string
    """
    format_reminder = "Respond using <think>...</think> followed by <KERNEL>...</KERNEL>."

    return GPUMODE_PROBLEM_TEMPLATE.format(
        task_name=problem.task_name,
        task_description=problem.task_description.strip() or "Optimize this operation.",
        task_types=problem.task_types_code.strip(),
        ref_code=_extract_ref_kernel(problem.ref_code),
        format_reminder=format_reminder,
    )


def _extract_ref_kernel(ref_code: str) -> str:
    """Extract the ref_kernel function and key helpers from reference.py."""
    # Include the full reference code but strip generate_input and check_implementation
    # which are evaluation infrastructure, not part of the problem definition
    lines = ref_code.split("\n")
    result_lines = []
    skip = False

    for line in lines:
        # Skip evaluation-only functions
        if line.startswith("def generate_input(") or line.startswith("check_implementation"):
            skip = True
            continue
        if skip and (line.startswith("def ") or line.startswith("class ")):
            skip = False
        if skip:
            continue
        result_lines.append(line)

    return "\n".join(result_lines).strip()


def get_gpumode_system_prompt(
    include_think: bool = True,
) -> str:
    """Get the system prompt for GPU Mode tasks."""
    if include_think:
        return GPUMODE_SYSTEM_PROMPT_WITH_THINK
    return GPUMODE_SYSTEM_PROMPT_NO_THINK
