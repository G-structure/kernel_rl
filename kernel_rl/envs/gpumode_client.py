"""
GPU Mode client for evaluating generated kernels.

This module provides the GPU Mode counterpart to kernelbench_client.py.
It handles parsing, validation, cheating detection, and evaluation of
GPU Mode submissions (custom_kernel function-based format).

GPU Mode uses:
- Function-based submissions: `def custom_kernel(data: input_t) -> output_t`
- Task definitions via task.yml files
- POPCORN evaluation protocol via Modal
- Per-task scoring (geometric mean of benchmark timings)
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import logging
import math
import os
import re
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    pass

from kernel_rl.envs.kernelbench_client import (
    KERNEL_BLOCK_PATTERN,
    KERNEL_BLOCK_SIMPLE_PATTERN,
    THINKING_PATTERN,
    KernelEvalResult,
    ParsedResponse,
    extract_code_block,
)

logger = logging.getLogger(__name__)

# GPU Mode root (ttt_discover/gpu_mode)
_GPUMODE_ROOT = os.environ.get(
    "GPUMODE_ROOT",
    str(Path(__file__).resolve().parents[3] / "ttt_discover" / "gpu_mode"),
)


def _ensure_gpumode_imported() -> None:
    """Ensure libkernelbot is importable (same pattern as _ensure_kernelbench_imported)."""
    gpumode_root = _GPUMODE_ROOT

    if not os.path.exists(gpumode_root):
        raise RuntimeError(
            f"GPU Mode code not found at {gpumode_root}. "
            "Set GPUMODE_ROOT environment variable or ensure ttt_discover/gpu_mode exists."
        )

    if gpumode_root not in sys.path:
        sys.path.insert(0, gpumode_root)


def parse_gpumode_response(text: str) -> ParsedResponse:
    """
    Parse model response for GPU Mode submissions.

    Same <KERNEL> tag extraction as KernelBench, but validates for
    `def custom_kernel` instead of `class ModelNew`.

    Args:
        text: Raw model output

    Returns:
        ParsedResponse with thought, kernel, raw text, and format_ok flag
    """
    raw = text
    thought = ""
    kernel = ""

    # Extract thinking block (optional)
    think_match = THINKING_PATTERN.search(text)
    if think_match:
        thought = think_match.group(1).strip()
        text = THINKING_PATTERN.sub("", text).strip()

    # Try <KERNEL>```...```</KERNEL>
    kernel_match = KERNEL_BLOCK_PATTERN.search(text)
    if kernel_match:
        kernel = kernel_match.group(1).strip()
    else:
        # Try simple <KERNEL>...</KERNEL>
        kernel_match = KERNEL_BLOCK_SIMPLE_PATTERN.search(text)
        if kernel_match:
            kernel = kernel_match.group(1).strip()
            inner_code = extract_code_block(kernel)
            if inner_code:
                kernel = inner_code

    # Fallback: generic code block extraction
    if not kernel:
        kernel = extract_code_block(text) or ""

    # GPU Mode format check: must have custom_kernel function
    format_ok = bool(kernel) and "def custom_kernel" in kernel

    return ParsedResponse(
        thought=thought,
        kernel=kernel,
        raw=raw,
        format_ok=format_ok,
    )


def check_gpumode_cheating(kernel_code: str) -> bool:
    """
    Check if GPU Mode kernel code is cheating.

    Adapted from check_for_cheating() for the custom_kernel format.
    Rules:
    1. Must not import reference module
    2. Must have actual kernel implementation (not just calling ref_kernel)
    3. Try-except fallback detection
    4. Pass statement detection (empty function body)
    """
    # Rule 1: Must not import or call reference implementation
    if "from reference" in kernel_code or "import reference" in kernel_code:
        return True
    if "ref_kernel(" in kernel_code:
        return True

    # Rule 2: Try-except fallback
    if "try:" in kernel_code or "except:" in kernel_code or "except " in kernel_code:
        return True

    # Rule 3: Pass statement (empty implementation)
    if re.search(r"\bpass\b", kernel_code):
        return True

    # Rule 4: Must have some custom implementation
    # Check for Triton, CUDA, cuTile, or TileLang kernels
    has_triton_kernel = "@triton.jit" in kernel_code or "@triton.autotune" in kernel_code
    has_cuda_kernel = "load_inline" in kernel_code or "cpp_extension" in kernel_code
    has_cute_kernel = "cute::" in kernel_code or "from cutlass" in kernel_code
    has_tilelang = "@T.prim_func" in kernel_code or "tvm.build" in kernel_code

    has_custom_implementation = any(
        [
            has_triton_kernel,
            has_cuda_kernel,
            has_cute_kernel,
            has_tilelang,
        ]
    )

    # If no custom implementation, check for direct torch ops that bypass the point
    if not has_custom_implementation:
        # GPU Mode tasks often involve complex ops; check for torch.nn usage
        pytorch_patterns = [
            "torch.nn.functional",
            "torch.nn.",
            "F.conv",
            "F.linear",
            "F.relu",
            "F.gelu",
            "F.softmax",
            "F.batch_norm",
            "F.layer_norm",
            "F.dropout",
            "nn.functional.",
        ]
        for pattern in pytorch_patterns:
            if pattern in kernel_code:
                return True

    return False


@dataclass
class GPUModeProblem:
    """Represents a single GPU Mode task."""

    task_name: str  # e.g. "trimul"
    task_dir: str  # Path to task directory (containing task.yml)
    gpu_type: str = "A100"
    prompt_option: str = "zero_shot"
    raicl_k: int = 3

    _task_definition: Any = field(default=None, repr=False)
    _ref_code: str | None = field(default=None, repr=False)
    _submission_template: str | None = field(default=None, repr=False)
    _task_description: str | None = field(default=None, repr=False)
    _task_types_code: str | None = field(default=None, repr=False)
    _prompt: str | None = field(default=None, repr=False)

    @property
    def task_definition(self) -> Any:
        """Get the LeaderboardDefinition (cached)."""
        if self._task_definition is None:
            _ensure_gpumode_imported()
            from libkernelbot.task import make_task_definition

            self._task_definition = make_task_definition(Path(self.task_dir) / "task.yml")
        return self._task_definition

    @property
    def ref_code(self) -> str:
        """Get reference.py source code (cached)."""
        if self._ref_code is None:
            ref_path = Path(self.task_dir) / "reference.py"
            self._ref_code = ref_path.read_text()
        return self._ref_code

    @property
    def submission_template(self) -> str:
        """Get submission.py template source code (cached)."""
        if self._submission_template is None:
            sub_path = Path(self.task_dir) / "submission.py"
            self._submission_template = sub_path.read_text()
        return self._submission_template

    @property
    def task_description(self) -> str:
        """Get task description from task.yml (cached)."""
        if self._task_description is None:
            self._task_description = self.task_definition.description or ""
        return self._task_description

    @property
    def task_types_code(self) -> str:
        """Get task.py type definitions (cached)."""
        if self._task_types_code is None:
            types_path = Path(self.task_dir) / "task.py"
            if types_path.exists():
                self._task_types_code = types_path.read_text()
            else:
                self._task_types_code = ""
        return self._task_types_code

    @property
    def prompt(self) -> str:
        """Get the prompt for this problem (cached)."""
        if self._prompt is None:
            from kernel_rl.rag.gpumode_prompt_builder import build_gpumode_prompt

            self._prompt = build_gpumode_prompt(self)
        return self._prompt


def discover_gpumode_tasks(
    root_dir: str,
    task_names: list[str] | None = None,
) -> list[GPUModeProblem]:
    """
    Discover GPU Mode tasks by scanning for task.yml files.

    Args:
        root_dir: Root directory containing task subdirectories
        task_names: Optional filter to specific task names

    Returns:
        List of GPUModeProblem instances
    """
    root = Path(root_dir)
    problems = []

    # Walk directory tree looking for task.yml files
    for task_yml in sorted(root.rglob("task.yml")):
        task_dir = task_yml.parent
        # Derive task name from directory name
        task_name = task_dir.name

        if task_names is not None and task_name not in task_names:
            continue

        problems.append(
            GPUModeProblem(
                task_name=task_name,
                task_dir=str(task_dir),
            )
        )

    if task_names is not None:
        found_names = {p.task_name for p in problems}
        missing = set(task_names) - found_names
        if missing:
            logger.warning("GPU Mode tasks not found: %s (searched %s)", missing, root_dir)

    return problems


# Baseline timing cache: (task_name, gpu_type) -> runtime_seconds
_baseline_cache: dict[tuple[str, str], float] = {}


def _get_or_set_baseline(
    task_name: str,
    gpu_type: str,
    runtime_seconds: float | None = None,
) -> float | None:
    """Get or set baseline timing for a (task, gpu) pair."""
    key = (task_name, gpu_type)
    if runtime_seconds is not None:
        _baseline_cache[key] = runtime_seconds
    return _baseline_cache.get(key)


async def evaluate_gpumode_kernel_async(
    task_name: str,
    task_dir: str,
    kernel_code: str,
    gpu_type: str = "A100",
    mode: str = "test",
    app_name: str = "discord-bot-runner",
    timeout: float = 300.0,
    cache_results: bool = True,
) -> KernelEvalResult:
    """
    Evaluate a GPU Mode kernel submission via Modal.

    This bridges between the kernel_rl reward system and the GPU Mode
    evaluation infrastructure. Results are mapped to KernelEvalResult
    for compatibility with the shared reward pipeline.

    Args:
        task_name: Task identifier (e.g. "trimul")
        task_dir: Path to task directory containing task.yml
        kernel_code: The generated custom_kernel submission code
        gpu_type: GPU type for evaluation (A100, H100, etc.)
        mode: Submission mode ("test" for correctness, "benchmark" for timing)
        app_name: Modal app name
        timeout: Timeout in seconds
        cache_results: Whether to cache results

    Returns:
        KernelEvalResult with evaluation results
    """
    t_total_start = time.perf_counter()
    timings: dict[str, float] = {}

    # LRU cache (same pattern as kernelbench_client)
    _eval_cache: OrderedDict[str, KernelEvalResult] = getattr(
        evaluate_gpumode_kernel_async, "_eval_cache", OrderedDict()
    )

    def _make_cache_key(code: str) -> str:
        h = hashlib.sha1(code.encode("utf-8"), usedforsecurity=False).hexdigest()
        return f"gpumode:{task_name}:{gpu_type}:{mode}:{h}"

    def _prune_cache(maxsize: int = 256) -> None:
        while len(_eval_cache) > maxsize:
            _eval_cache.popitem(last=False)

    default_result: KernelEvalResult = {
        "format_ok": False,
        "compiled": False,
        "correctness": False,
        "tests_passed": 0,
        "tests_total": 0,
        "speedup": None,
        "runtime_ms": None,
        "baseline_runtime_ms": None,
        "cheated": False,
        "error_message": None,
        "code_length": len(kernel_code),
        "metadata": {"task_name": task_name, "gpu_type": gpu_type},
    }

    # Format check
    extracted_code = extract_code_block(kernel_code)
    if extracted_code is not None:
        kernel_code = extracted_code
        default_result["format_ok"] = True
        default_result["code_length"] = len(kernel_code)
    elif "def custom_kernel" in kernel_code:
        default_result["format_ok"] = True
    else:
        default_result["error_message"] = (
            "Could not extract valid GPU Mode kernel code from response"
        )
        timings["total_eval_s"] = time.perf_counter() - t_total_start
        default_result["metadata"]["timings"] = timings
        return default_result

    # Cheating check
    cheated = check_gpumode_cheating(kernel_code)
    default_result["cheated"] = cheated
    if cheated:
        default_result["error_message"] = (
            "Kernel detected as cheating (uses reference/PyTorch ops directly)"
        )
        timings["total_eval_s"] = time.perf_counter() - t_total_start
        default_result["metadata"]["timings"] = timings
        return default_result

    # Cache lookup
    cache_key = _make_cache_key(kernel_code)
    if cache_results and cache_key in _eval_cache:
        cached = _eval_cache[cache_key].copy()
        cached["metadata"] = dict(cached.get("metadata", {}))
        cached["metadata"]["cache_hit"] = True
        cached["metadata"].setdefault("timings", timings)
        cached["metadata"]["timings"]["total_eval_s"] = time.perf_counter() - t_total_start
        _eval_cache.move_to_end(cache_key)
        return cached

    # Load task definition and submit via Modal
    _ensure_gpumode_imported()
    from libkernelbot.consts import ModalGPU, SubmissionMode
    from libkernelbot.launchers import ModalLauncher
    from libkernelbot.report import RunProgressReporter
    from libkernelbot.task import build_task_config, make_task_definition

    task_load_start = time.perf_counter()
    try:
        definition = make_task_definition(Path(task_dir) / "task.yml")
        task = definition.task
    except Exception as e:
        default_result["error_message"] = f"Failed to load task definition: {e}"
        timings["task_load_s"] = time.perf_counter() - task_load_start
        timings["total_eval_s"] = time.perf_counter() - t_total_start
        default_result["metadata"]["timings"] = timings
        return default_result
    timings["task_load_s"] = time.perf_counter() - task_load_start

    # Determine submission mode
    try:
        mode_enum = SubmissionMode(mode)
    except ValueError:
        mode_enum = SubmissionMode.TEST

    # Build task config
    config = build_task_config(
        task=task,
        submission_content=kernel_code,
        arch=None,  # Python tasks don't need arch
        mode=mode_enum,
    )

    # Set up Modal launcher
    launcher = ModalLauncher(add_include_dirs=[], app_name=app_name)
    gpu_enum = ModalGPU[gpu_type.upper()]

    class _SilentReporter(RunProgressReporter):
        """Reporter that doesn't print anything."""

        async def _update_message(self):
            pass

        async def display_report(self, title: str, report):
            pass

    reporter = _SilentReporter(f"{task_name} eval")

    # Submit to Modal
    modal_start = time.perf_counter()
    try:
        result = await launcher.run_submission(config, gpu_enum, reporter)
        timings["modal_eval_s"] = time.perf_counter() - modal_start

        # Parse FullResult into KernelEvalResult
        eval_result = _parse_fullresult_to_eval(
            result, task, task_name, gpu_type, cheated, len(kernel_code)
        )
        eval_result["metadata"].setdefault("timings", {}).update(timings)
        timings["total_eval_s"] = time.perf_counter() - t_total_start
        eval_result["metadata"]["timings"] = timings

        if cache_results:
            _eval_cache[cache_key] = eval_result.copy()
            _prune_cache()

        logger.debug(
            "GPU Mode eval timings task=%s gpu=%s task_load=%.3fs modal=%.3fs total=%.3fs",
            task_name,
            gpu_type,
            timings.get("task_load_s", 0.0),
            timings.get("modal_eval_s", 0.0),
            timings.get("total_eval_s", 0.0),
        )
        return eval_result

    except Exception as e:
        default_result["error_message"] = f"Modal evaluation failed: {e}"
        logger.exception("GPU Mode Modal evaluation failed")
        timings["modal_eval_s"] = time.perf_counter() - modal_start
        timings["total_eval_s"] = time.perf_counter() - t_total_start
        default_result["metadata"]["timings"] = timings
        if cache_results:
            _eval_cache[cache_key] = default_result.copy()
            _prune_cache()
        return default_result


# Attach cache container to function for reuse
evaluate_gpumode_kernel_async._eval_cache = OrderedDict()  # type: ignore[attr-defined]


def _parse_fullresult_to_eval(
    result: Any,  # FullResult
    task: Any,  # LeaderboardTask
    task_name: str,
    gpu_type: str,
    cheated: bool,
    code_length: int,
) -> KernelEvalResult:
    """
    Convert a GPU Mode FullResult into KernelEvalResult.

    Maps POPCORN protocol results to the common reward interface.
    """
    metadata: dict[str, Any] = {
        "task_name": task_name,
        "gpu_type": gpu_type,
        "gpumode": True,
    }

    # Check if the runner itself succeeded
    if not result.success:
        return {
            "format_ok": True,
            "compiled": False,
            "correctness": False,
            "tests_passed": 0,
            "tests_total": 0,
            "speedup": None,
            "runtime_ms": None,
            "baseline_runtime_ms": None,
            "cheated": cheated,
            "error_message": result.error or "Runner failed",
            "code_length": code_length,
            "metadata": metadata,
        }

    # Parse test results
    test_run = result.runs.get("test")
    compiled = True
    correctness = False
    tests_passed = 0
    tests_total = 0
    error_message = None

    if test_run is not None:
        # Check compilation
        if test_run.compilation is not None and not test_run.compilation.success:
            compiled = False
            error_message = test_run.compilation.stderr or "Compilation failed"
        elif test_run.run is not None:
            if not test_run.run.success:
                compiled = True
                error_message = test_run.run.stderr or "Runtime error"
            else:
                compiled = True
                correctness = test_run.run.passed

                # Count individual test results from POPCORN output
                data = test_run.run.result or {}
                tests_total = int(data.get("test-count", 0))
                for i in range(tests_total):
                    status = data.get(f"test.{i}.status", "")
                    if status == "pass":
                        tests_passed += 1

                if not correctness and not error_message:
                    # Gather test failure details
                    failures = []
                    for i in range(tests_total):
                        if data.get(f"test.{i}.status") == "fail":
                            err = data.get(f"test.{i}.error", "unknown")
                            failures.append(f"test.{i}: {err}")
                    if failures:
                        error_message = "; ".join(failures[:3])
                    else:
                        error_message = "Tests failed"
        else:
            error_message = "No test run result"

    # Parse benchmark results (if available)
    runtime_ms = None
    baseline_runtime_ms = None
    speedup = None

    benchmark_run = result.runs.get("benchmark") or result.runs.get("leaderboard")
    if benchmark_run is not None and benchmark_run.run is not None and benchmark_run.run.passed:
        data = benchmark_run.run.result or {}
        num_benchmarks = int(data.get("benchmark-count", 0))

        if num_benchmarks > 0:
            # Compute geometric mean of benchmark means (nanoseconds -> milliseconds)
            bench_means_ns = []
            for i in range(num_benchmarks):
                mean_ns = float(data.get(f"benchmark.{i}.mean", 0.0))
                if mean_ns > 0:
                    bench_means_ns.append(mean_ns)

            if bench_means_ns:
                geom_mean_ns = math.pow(math.prod(bench_means_ns), 1.0 / len(bench_means_ns))
                runtime_ms = geom_mean_ns / 1e6  # ns -> ms

                # Compute speedup from cached baseline
                baseline_s = _get_or_set_baseline(task_name, gpu_type)
                if baseline_s is not None:
                    baseline_runtime_ms = baseline_s * 1000  # s -> ms
                    if runtime_ms > 0:
                        speedup = baseline_runtime_ms / runtime_ms

            metadata["benchmark_means_ns"] = bench_means_ns
            metadata["num_benchmarks"] = num_benchmarks

    return {
        "format_ok": True,
        "compiled": compiled,
        "correctness": correctness,
        "tests_passed": tests_passed,
        "tests_total": tests_total,
        "speedup": speedup,
        "runtime_ms": runtime_ms,
        "baseline_runtime_ms": baseline_runtime_ms,
        "cheated": cheated,
        "error_message": error_message,
        "code_length": code_length,
        "metadata": metadata,
    }


async def evaluate_gpumode_baseline_async(
    task_name: str,
    task_dir: str,
    gpu_type: str = "A100",
    app_name: str = "discord-bot-runner",
) -> float | None:
    """
    Evaluate the reference/template submission to establish baseline timing.

    Caches the result for future speedup computations.

    Returns:
        Baseline timing in seconds (geometric mean), or None on failure
    """
    # Check cache first
    cached = _get_or_set_baseline(task_name, gpu_type)
    if cached is not None:
        return cached

    # Load the submission template (which is the baseline implementation)
    sub_path = Path(task_dir) / "submission.py"
    if not sub_path.exists():
        logger.warning("No submission.py found for baseline: %s", task_dir)
        return None

    submission_code = sub_path.read_text()

    # Run with benchmark mode
    result = await evaluate_gpumode_kernel_async(
        task_name=task_name,
        task_dir=task_dir,
        kernel_code=submission_code,
        gpu_type=gpu_type,
        mode="benchmark",
        app_name=app_name,
        cache_results=False,  # Don't cache baseline as regular result
    )

    if result["runtime_ms"] is not None:
        baseline_s = result["runtime_ms"] / 1000  # ms -> s
        _get_or_set_baseline(task_name, gpu_type, baseline_s)
        logger.info(
            "GPU Mode baseline for %s on %s: %.3f ms",
            task_name,
            gpu_type,
            result["runtime_ms"],
        )
        return baseline_s

    logger.warning("Failed to establish baseline for %s on %s", task_name, gpu_type)
    return None
