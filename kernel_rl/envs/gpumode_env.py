"""
Tinker RL Environment for GPU Mode.

This module implements the Env, EnvGroupBuilder, and RLDataset interfaces
from tinker_cookbook.rl.types for training models to write GPU Mode kernels.

GPU Mode uses function-based submissions (`def custom_kernel(data: input_t) -> output_t`)
evaluated via the POPCORN protocol on Modal.
"""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import chz
import tinker
from tinker_cookbook import renderers
from tinker_cookbook.completers import StopCondition
from tinker_cookbook.rl.types import (
    Action,
    Env,
    EnvGroupBuilder,
    Metrics,
    Observation,
    RLDataset,
    RLDatasetBuilder,
    StepResult,
    Trajectory,
)
from tinker_cookbook.utils import logtree

from kernel_rl.envs.gpumode_client import (
    GPUModeProblem,
    KernelEvalResult,
    ParsedResponse,
    discover_gpumode_tasks,
    evaluate_gpumode_baseline_async,
    evaluate_gpumode_kernel_async,
    parse_gpumode_response,
)
from kernel_rl.rag.gpumode_prompt_builder import (
    GPUMODE_ERROR_SECTION_TEMPLATE,
    GPUMODE_REFINEMENT_TEMPLATE,
    get_gpumode_system_prompt,
)
from kernel_rl.training.reward import RewardConfig, compute_reward, compute_reward_breakdown
from kernel_rl.training.trace_logger import get_trace_logger

logger = logging.getLogger(__name__)

# Maximum characters to include from previous kernel in history
MAX_KERNEL_HISTORY_LEN = 2000
MAX_ERROR_LEN = 800


def _truncate_kernel(kernel_code: str, max_len: int = MAX_KERNEL_HISTORY_LEN) -> str:
    """Truncate kernel code for history, keeping beginning and signature."""
    if len(kernel_code) <= max_len:
        return kernel_code
    return kernel_code[:max_len] + "\n# ... (truncated)"


def _categorize_gpumode_error(eval_result: KernelEvalResult) -> str:
    """Categorize the type of error for GPU Mode feedback."""
    if not eval_result["format_ok"]:
        return "format_error"
    if not eval_result["compiled"]:
        return "compilation_error"
    if not eval_result["correctness"]:
        error_msg = eval_result.get("error_message", "") or ""
        if "Error" in error_msg or "Exception" in error_msg:
            return "runtime_error"
        return "correctness_error"
    if eval_result.get("speedup") is not None and eval_result["speedup"] < 1.0:
        return "performance_warning"
    return "success"


def _get_gpumode_error_guidance(error_category: str) -> str:
    """Provide category-specific guidance for fixing GPU Mode errors."""
    guidance = {
        "format_error": (
            "Ensure your output is a valid `def custom_kernel(data: input_t) -> output_t` "
            "function wrapped in a code block."
        ),
        "compilation_error": (
            "Fix the compilation errors. Check that all kernel functions are correctly "
            "decorated and all imports are valid."
        ),
        "runtime_error": (
            "Fix the runtime error. Common issues: shape mismatches, "
            "incorrect tensor indexing, or invalid kernel launch configurations."
        ),
        "correctness_error": (
            "The kernel runs but produces incorrect output. Check your algorithm "
            "implementation, boundary conditions, and reduction operations."
        ),
        "performance_warning": (
            "The kernel is correct but slower than the reference. Consider optimizing "
            "memory access patterns, tiling, or parallelization strategy."
        ),
    }
    return guidance.get(error_category, "Fix the issues and try again.")


class GPUModeEnv(Env):
    """
    A single-turn RL environment for a GPU Mode task.

    Each episode consists of:
    1. Initial observation: The task prompt (reference code + type defs + instructions)
    2. Action: The model generates a custom_kernel implementation
    3. Step: Evaluate the kernel and compute reward
    """

    def __init__(
        self,
        problem: GPUModeProblem,
        renderer: renderers.Renderer,
        reward_config: RewardConfig | None = None,
        system_prompt: str | None = None,
        num_correct_trials: int = 5,
        measure_performance: bool = False,
        modal_timeout: float = 300.0,
        gpumode_modal_app: str = "discord-bot-runner",
    ):
        self.problem = problem
        self.renderer = renderer
        self.reward_config = reward_config or RewardConfig()
        self.system_prompt = system_prompt or get_gpumode_system_prompt(
            include_think=self.reward_config.thinking_weight > 0
        )
        self.num_correct_trials = num_correct_trials
        self.measure_performance = measure_performance
        self.modal_timeout = modal_timeout
        self.gpumode_modal_app = gpumode_modal_app

        self._turn = 0
        self._last_result: KernelEvalResult | None = None
        self._last_kernel: str | None = None
        self._current_prompt_messages: list[renderers.Message] | None = None

    @property
    def stop_condition(self) -> StopCondition:
        return self.renderer.get_stop_sequences()

    def _build_initial_messages(self) -> list[renderers.Message]:
        messages: list[renderers.Message] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": self.problem.prompt})
        return messages

    async def initial_observation(self) -> tuple[Observation, StopCondition]:
        messages = self._build_initial_messages()
        observation = self.renderer.build_generation_prompt(messages)
        self._current_prompt_messages = messages
        return observation, self.stop_condition

    async def step(self, action: Action) -> StepResult:
        step_start = time.perf_counter()
        self._turn += 1

        message, parse_success = self.renderer.parse_response(action)
        response_text = message.get("content", "")

        # Parse structured response for GPU Mode format
        parsed = parse_gpumode_response(response_text)
        kernel_code = parsed.kernel
        self._last_kernel = kernel_code

        if parsed.thought:
            logtree.log_text(f"Thought: {parsed.thought[:200]}...")

        format_ok = parsed.format_ok

        # Determine evaluation mode
        mode = "benchmark" if self.measure_performance else "test"

        # Evaluate via Modal
        eval_start = time.perf_counter()
        eval_result = await evaluate_gpumode_kernel_async(
            task_name=self.problem.task_name,
            task_dir=self.problem.task_dir,
            kernel_code=kernel_code,
            gpu_type=self.problem.gpu_type,
            mode=mode,
            app_name=self.gpumode_modal_app,
            timeout=self.modal_timeout,
        )
        self._last_result = eval_result
        eval_time = time.perf_counter() - eval_start

        # Compute reward (shared pipeline)
        reward = compute_reward(eval_result, self.reward_config, thought_length=len(parsed.thought))

        # Log
        logtree.log_text(f"GPU Mode: {self.problem.task_name}")
        logtree.log_text(f"Format OK: {'Yes' if format_ok else 'No'}")
        logtree.log_text(f"Compiled: {'Yes' if eval_result['compiled'] else 'No'}")
        logtree.log_text(f"Correctness: {eval_result['tests_passed']}/{eval_result['tests_total']}")
        if eval_result.get("speedup"):
            logtree.log_text(f"Speedup: {eval_result['speedup']:.2f}x")
        logtree.log_text(f"Reward: {reward:.3f}")
        if eval_result.get("error_message"):
            logtree.log_text(f"Error: {eval_result['error_message'][:200]}")

        # Build metrics
        metrics: Metrics = {
            "task_name": self.problem.task_name,
            "format_ok": float(format_ok),
            "compiled": float(eval_result["compiled"]),
            "correctness": float(eval_result["correctness"]),
            "tests_passed": eval_result["tests_passed"],
            "tests_total": eval_result["tests_total"],
            "cheated": float(eval_result["cheated"]),
            "thought_length": len(parsed.thought),
            "has_thought": float(bool(parsed.thought)),
        }
        if eval_result.get("speedup"):
            metrics["speedup"] = eval_result["speedup"]
        if eval_result.get("runtime_ms"):
            metrics["runtime_ms"] = eval_result["runtime_ms"]
        metrics["time/eval"] = eval_time
        timing_metadata = (eval_result.get("metadata") or {}).get("timings", {})
        if "task_load_s" in timing_metadata:
            metrics["time/task_load"] = timing_metadata["task_load_s"]
        if "modal_eval_s" in timing_metadata:
            metrics["time/modal_eval"] = timing_metadata["modal_eval_s"]
        metrics["time/step_total"] = time.perf_counter() - step_start

        # Trace logging
        await self._log_trace(parsed, eval_result, format_ok, reward, metrics)

        return StepResult(
            reward=reward,
            episode_done=True,
            next_observation=tinker.ModelInput.empty(),
            next_stop_condition=self.stop_condition,
            metrics=metrics,
        )

    async def _log_trace(
        self,
        parsed: ParsedResponse,
        eval_result: KernelEvalResult,
        format_ok: bool,
        reward: float,
        metrics: Metrics,
    ) -> None:
        trace_logger = get_trace_logger()
        if trace_logger is None:
            return

        trace_record = {
            "mode": "gpumode_single_turn",
            "task_name": self.problem.task_name,
            "task_dir": self.problem.task_dir,
            "gpu_type": self.problem.gpu_type,
            "prompt_option": self.problem.prompt_option,
            "turn": self._turn - 1,
            "prompt_messages": self._current_prompt_messages,
            "renderer": getattr(self.renderer, "name", type(self.renderer).__name__),
            "response": {
                "raw": parsed.raw,
                "thought": parsed.thought,
                "kernel": parsed.kernel,
                "format_ok": format_ok,
            },
            "eval_result": eval_result,
            "reward": reward,
            "reward_breakdown": compute_reward_breakdown(
                eval_result, self.reward_config, thought_length=len(parsed.thought)
            ),
            "metrics": metrics,
            "timestamp": time.time(),
        }
        await trace_logger.log(trace_record)


@dataclass
class MultiTurnGPUModeState:
    """State for multi-turn GPU Mode kernel refinement."""

    task_name: str
    task_dir: str
    gpu_type: str
    turn_idx: int
    max_turns: int
    prompt_base: str
    history: list[dict]
    last_kernel: str | None
    last_thought: str | None
    last_eval: KernelEvalResult | None
    step_scores: list[float]
    done: bool
    success: bool


class MultiTurnGPUModeEnv(Env):
    """
    Multi-turn RL environment for GPU Mode tasks (Kevin mode).

    Same refinement loop as MultiTurnKernelBenchEnv but adapted for
    the custom_kernel format and GPU Mode evaluation.
    """

    def __init__(
        self,
        problem: GPUModeProblem,
        renderer: renderers.Renderer,
        max_turns: int = 4,
        reward_config: RewardConfig | None = None,
        system_prompt: str | None = None,
        num_correct_trials: int = 5,
        measure_performance: bool = False,
        early_stop_on_correct: bool = True,
        speedup_threshold: float | None = None,
        modal_timeout: float = 300.0,
        gpumode_modal_app: str = "discord-bot-runner",
    ):
        self.problem = problem
        self.renderer = renderer
        self.max_turns = max_turns
        self.reward_config = reward_config or RewardConfig()
        self.num_correct_trials = num_correct_trials
        self.measure_performance = measure_performance
        self.early_stop_on_correct = early_stop_on_correct
        self.speedup_threshold = speedup_threshold
        self.modal_timeout = modal_timeout
        self.gpumode_modal_app = gpumode_modal_app

        self._include_think = self.reward_config.thinking_weight > 0
        self._system_prompt = system_prompt or get_gpumode_system_prompt(
            include_think=self._include_think
        )
        self._state: MultiTurnGPUModeState | None = None
        self._current_prompt_messages: list[renderers.Message] | None = None

    @property
    def stop_condition(self) -> StopCondition:
        return self.renderer.get_stop_sequences()

    @property
    def state(self) -> MultiTurnGPUModeState:
        if self._state is None:
            raise RuntimeError("Environment not initialized.")
        return self._state

    def _build_initial_messages(self) -> list[renderers.Message]:
        messages: list[renderers.Message] = []
        if self._system_prompt:
            messages.append({"role": "system", "content": self._system_prompt})
        messages.append({"role": "user", "content": self.problem.prompt})
        return messages

    def _build_refinement_messages(self) -> list[renderers.Message]:
        messages: list[renderers.Message] = []
        if self._system_prompt:
            messages.append({"role": "system", "content": self._system_prompt})

        user_content_parts = [self.problem.prompt]

        if self.state.last_eval is not None and self.state.last_kernel is not None:
            eval_result = self.state.last_eval
            error_category = _categorize_gpumode_error(eval_result)
            error_category_display = {
                "format_error": "FORMAT ERROR - Invalid code structure",
                "compilation_error": "COMPILATION ERROR - Build failed",
                "runtime_error": "RUNTIME ERROR - Crashed during execution",
                "correctness_error": "CORRECTNESS ERROR - Wrong output",
                "performance_warning": "CORRECT (but slower than baseline)",
                "success": "SUCCESS",
            }.get(error_category, error_category.upper())

            speedup_line = ""
            if eval_result.get("speedup") is not None:
                speedup_line = f"- **Speedup**: {eval_result['speedup']:.2f}x"

            error_section = ""
            error_msg = eval_result.get("error_message")
            if error_msg and error_category != "success":
                error_text = error_msg[:MAX_ERROR_LEN]
                error_section = GPUMODE_ERROR_SECTION_TEMPLATE.format(error_text=error_text)

            guidance = _get_gpumode_error_guidance(error_category)

            refinement_text = GPUMODE_REFINEMENT_TEMPLATE.format(
                turn=self.state.turn_idx,
                previous_kernel=_truncate_kernel(self.state.last_kernel),
                error_category=error_category_display,
                compiled="Yes" if eval_result["compiled"] else "No",
                tests_passed=eval_result["tests_passed"],
                tests_total=eval_result["tests_total"],
                speedup_line=speedup_line,
                error_section=error_section,
                guidance=guidance,
            )
            if self._include_think:
                refinement_text += (
                    "\nRemember: respond using <think>...</think> followed by <KERNEL>...</KERNEL>."
                )
            else:
                refinement_text += "\nRemember: respond using <KERNEL>...</KERNEL>."

            user_content_parts.append(refinement_text)

        messages.append({"role": "user", "content": "\n".join(user_content_parts)})
        return messages

    async def initial_observation(self) -> tuple[Observation, StopCondition]:
        self._state = MultiTurnGPUModeState(
            task_name=self.problem.task_name,
            task_dir=self.problem.task_dir,
            gpu_type=self.problem.gpu_type,
            turn_idx=0,
            max_turns=self.max_turns,
            prompt_base=self.problem.prompt,
            history=[],
            last_kernel=None,
            last_thought=None,
            last_eval=None,
            step_scores=[],
            done=False,
            success=False,
        )

        messages = self._build_initial_messages()
        observation = self.renderer.build_generation_prompt(messages)
        self._current_prompt_messages = messages
        return observation, self.stop_condition

    async def step(self, action: Action) -> StepResult:
        step_start = time.perf_counter()
        state = self.state

        message, parse_success = self.renderer.parse_response(action)
        response_text = message.get("content", "")

        parsed = parse_gpumode_response(response_text)
        kernel_code = parsed.kernel
        state.last_kernel = kernel_code
        state.last_thought = parsed.thought

        if parsed.thought:
            logtree.log_text(f"Thought (Turn {state.turn_idx}): {parsed.thought[:200]}...")

        format_ok = parsed.format_ok
        mode = "benchmark" if self.measure_performance else "test"

        eval_start = time.perf_counter()
        eval_result = await evaluate_gpumode_kernel_async(
            task_name=state.task_name,
            task_dir=state.task_dir,
            kernel_code=kernel_code,
            gpu_type=state.gpu_type,
            mode=mode,
            app_name=self.gpumode_modal_app,
            timeout=self.modal_timeout,
        )
        state.last_eval = eval_result
        eval_time = time.perf_counter() - eval_start

        step_score = compute_reward(
            eval_result, self.reward_config, thought_length=len(parsed.thought)
        )
        state.step_scores.append(step_score)

        state.history.append(
            {
                "turn": state.turn_idx,
                "kernel": kernel_code,
                "thought": parsed.thought,
                "eval_result": eval_result,
                "score": step_score,
            }
        )

        # Log
        logtree.log_text(f"GPU Mode Multi-turn: {state.task_name}, Turn {state.turn_idx}")
        logtree.log_text(f"Format OK: {'Yes' if format_ok else 'No'}")
        logtree.log_text(f"Compiled: {'Yes' if eval_result['compiled'] else 'No'}")
        logtree.log_text(f"Correctness: {eval_result['tests_passed']}/{eval_result['tests_total']}")
        if eval_result.get("speedup"):
            logtree.log_text(f"Speedup: {eval_result['speedup']:.2f}x")
        logtree.log_text(f"Step score: {step_score:.3f}")

        # Check early stop
        is_correct = eval_result["correctness"]
        meets_speedup = (
            self.speedup_threshold is None
            or (eval_result.get("speedup") or 0) >= self.speedup_threshold
        )

        if self.early_stop_on_correct and is_correct and meets_speedup:
            state.done = True
            state.success = True

        state.turn_idx += 1
        if state.turn_idx >= state.max_turns:
            state.done = True

        # Build metrics
        metrics: Metrics = {
            "task_name": state.task_name,
            "turn": state.turn_idx - 1,
            "format_ok": float(format_ok),
            "compiled": float(eval_result["compiled"]),
            "correctness": float(eval_result["correctness"]),
            "tests_passed": eval_result["tests_passed"],
            "tests_total": eval_result["tests_total"],
            "cheated": float(eval_result["cheated"]),
            "step_score": step_score,
            "episode_done": float(state.done),
            "episode_success": float(state.success),
            "thought_length": len(parsed.thought),
            "has_thought": float(bool(parsed.thought)),
        }
        if eval_result.get("speedup"):
            metrics["speedup"] = eval_result["speedup"]
        metrics["time/eval"] = eval_time
        timing_metadata = (eval_result.get("metadata") or {}).get("timings", {})
        if "task_load_s" in timing_metadata:
            metrics["time/task_load"] = timing_metadata["task_load_s"]
        if "modal_eval_s" in timing_metadata:
            metrics["time/modal_eval"] = timing_metadata["modal_eval_s"]
        metrics["time/step_total"] = time.perf_counter() - step_start

        # Trace logging
        await self._log_trace(parsed, eval_result, format_ok, step_score, metrics)

        # Build next observation
        if state.done:
            next_observation = tinker.ModelInput.empty()
        else:
            messages = self._build_refinement_messages()
            next_observation = self.renderer.build_generation_prompt(messages)
            self._current_prompt_messages = messages

        return StepResult(
            reward=step_score,
            episode_done=state.done,
            next_observation=next_observation,
            next_stop_condition=self.stop_condition,
            metrics=metrics,
        )

    async def _log_trace(
        self,
        parsed: ParsedResponse,
        eval_result: KernelEvalResult,
        format_ok: bool,
        reward: float,
        metrics: Metrics,
    ) -> None:
        trace_logger = get_trace_logger()
        if trace_logger is None:
            return

        trace_record = {
            "mode": "gpumode_multi_turn",
            "task_name": self.problem.task_name,
            "task_dir": self.problem.task_dir,
            "gpu_type": self.problem.gpu_type,
            "prompt_option": self.problem.prompt_option,
            "turn": self.state.turn_idx - 1,
            "max_turns": self.state.max_turns,
            "prompt_messages": self._current_prompt_messages,
            "renderer": getattr(self.renderer, "name", type(self.renderer).__name__),
            "response": {
                "raw": parsed.raw,
                "thought": parsed.thought,
                "kernel": parsed.kernel,
                "format_ok": format_ok,
            },
            "eval_result": eval_result,
            "reward": reward,
            "reward_breakdown": compute_reward_breakdown(
                eval_result, self.reward_config, thought_length=len(parsed.thought)
            ),
            "metrics": metrics,
            "state": {
                "turn_idx": self.state.turn_idx,
                "done": self.state.done,
                "success": self.state.success,
                "step_scores": list(self.state.step_scores),
            },
            "timestamp": time.time(),
        }
        await trace_logger.log(trace_record)

    def get_step_scores(self) -> list[float]:
        return list(self.state.step_scores)


@dataclass(frozen=True)
class GPUModeEnvGroupBuilder(EnvGroupBuilder):
    """Builder for creating groups of GPU Mode environments."""

    problem: GPUModeProblem
    renderer: renderers.Renderer
    group_size: int
    reward_config: RewardConfig = field(default_factory=RewardConfig)
    system_prompt: str | None = None
    num_correct_trials: int = 5
    measure_performance: bool = False
    modal_timeout: float = 300.0
    gpumode_modal_app: str = "discord-bot-runner"

    async def make_envs(self) -> Sequence[Env]:
        return [
            GPUModeEnv(
                problem=self.problem,
                renderer=self.renderer,
                reward_config=self.reward_config,
                system_prompt=self.system_prompt,
                num_correct_trials=self.num_correct_trials,
                measure_performance=self.measure_performance,
                modal_timeout=self.modal_timeout,
                gpumode_modal_app=self.gpumode_modal_app,
            )
            for _ in range(self.group_size)
        ]

    async def compute_group_rewards(
        self, trajectory_group: list[Trajectory], env_group: Sequence[Env]
    ) -> list[tuple[float, Metrics]]:
        return [(0.0, {}) for _ in trajectory_group]

    def logging_tags(self) -> list[str]:
        return [f"task_{self.problem.task_name}", "gpumode"]


@dataclass(frozen=True)
class MultiTurnGPUModeEnvGroupBuilder(EnvGroupBuilder):
    """Builder for creating groups of multi-turn GPU Mode environments."""

    problem: GPUModeProblem
    renderer: renderers.Renderer
    group_size: int
    max_turns: int = 4
    reward_config: RewardConfig = field(default_factory=RewardConfig)
    system_prompt: str | None = None
    num_correct_trials: int = 5
    measure_performance: bool = False
    early_stop_on_correct: bool = True
    speedup_threshold: float | None = None
    modal_timeout: float = 300.0
    gpumode_modal_app: str = "discord-bot-runner"

    async def make_envs(self) -> Sequence[Env]:
        return [
            MultiTurnGPUModeEnv(
                problem=self.problem,
                renderer=self.renderer,
                max_turns=self.max_turns,
                reward_config=self.reward_config,
                system_prompt=self.system_prompt,
                num_correct_trials=self.num_correct_trials,
                measure_performance=self.measure_performance,
                early_stop_on_correct=self.early_stop_on_correct,
                speedup_threshold=self.speedup_threshold,
                modal_timeout=self.modal_timeout,
                gpumode_modal_app=self.gpumode_modal_app,
            )
            for _ in range(self.group_size)
        ]

    async def compute_group_rewards(
        self, trajectory_group: list[Trajectory], env_group: Sequence[Env]
    ) -> list[tuple[float, Metrics]]:
        return [(0.0, {}) for _ in trajectory_group]

    def logging_tags(self) -> list[str]:
        return [f"task_{self.problem.task_name}", "gpumode", "multiturn"]


class GPUModeRLDataset(RLDataset):
    """RL Dataset for GPU Mode tasks (single-turn)."""

    def __init__(
        self,
        problems: list[GPUModeProblem],
        renderer: renderers.Renderer,
        batch_size: int,
        group_size: int,
        reward_config: RewardConfig | None = None,
        system_prompt: str | None = None,
        num_correct_trials: int = 5,
        measure_performance: bool = False,
        shuffle: bool = True,
        num_epochs: int = 1,
        modal_timeout: float = 300.0,
        gpumode_modal_app: str = "discord-bot-runner",
    ):
        self.problems = problems
        self.renderer = renderer
        self.batch_size = batch_size
        self.group_size = group_size
        self.reward_config = reward_config or RewardConfig()
        self.system_prompt = system_prompt
        self.num_correct_trials = num_correct_trials
        self.measure_performance = measure_performance
        self.shuffle = shuffle
        self.num_epochs = num_epochs
        self.modal_timeout = modal_timeout
        self.gpumode_modal_app = gpumode_modal_app

        self._problem_indices: list[int] = []
        for _ in range(num_epochs):
            epoch_indices = list(range(len(problems)))
            if shuffle:
                random.shuffle(epoch_indices)
            self._problem_indices.extend(epoch_indices)

    def __len__(self) -> int:
        total_problems = len(self.problems) * self.num_epochs
        return (total_problems + self.batch_size - 1) // self.batch_size

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        start_idx = index * self.batch_size
        end_idx = min(start_idx + self.batch_size, len(self._problem_indices))

        builders = []
        for i in range(start_idx, end_idx):
            problem_idx = self._problem_indices[i]
            problem = self.problems[problem_idx]

            builder = GPUModeEnvGroupBuilder(
                problem=problem,
                renderer=self.renderer,
                group_size=self.group_size,
                reward_config=self.reward_config,
                system_prompt=self.system_prompt,
                num_correct_trials=self.num_correct_trials,
                measure_performance=self.measure_performance,
                modal_timeout=self.modal_timeout,
                gpumode_modal_app=self.gpumode_modal_app,
            )
            builders.append(builder)

        return builders


class MultiTurnGPUModeRLDataset(RLDataset):
    """RL Dataset for multi-turn GPU Mode tasks."""

    def __init__(
        self,
        problems: list[GPUModeProblem],
        renderer: renderers.Renderer,
        batch_size: int,
        group_size: int,
        max_turns: int = 4,
        reward_config: RewardConfig | None = None,
        system_prompt: str | None = None,
        num_correct_trials: int = 5,
        measure_performance: bool = False,
        early_stop_on_correct: bool = True,
        speedup_threshold: float | None = None,
        shuffle: bool = True,
        num_epochs: int = 1,
        modal_timeout: float = 300.0,
        gpumode_modal_app: str = "discord-bot-runner",
    ):
        self.problems = problems
        self.renderer = renderer
        self.batch_size = batch_size
        self.group_size = group_size
        self.max_turns = max_turns
        self.reward_config = reward_config or RewardConfig()
        self.system_prompt = system_prompt
        self.num_correct_trials = num_correct_trials
        self.measure_performance = measure_performance
        self.early_stop_on_correct = early_stop_on_correct
        self.speedup_threshold = speedup_threshold
        self.shuffle = shuffle
        self.num_epochs = num_epochs
        self.modal_timeout = modal_timeout
        self.gpumode_modal_app = gpumode_modal_app

        self._problem_indices: list[int] = []
        for _ in range(num_epochs):
            epoch_indices = list(range(len(problems)))
            if shuffle:
                random.shuffle(epoch_indices)
            self._problem_indices.extend(epoch_indices)

    def __len__(self) -> int:
        total_problems = len(self.problems) * self.num_epochs
        return (total_problems + self.batch_size - 1) // self.batch_size

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        start_idx = index * self.batch_size
        end_idx = min(start_idx + self.batch_size, len(self._problem_indices))

        builders = []
        for i in range(start_idx, end_idx):
            problem_idx = self._problem_indices[i]
            problem = self.problems[problem_idx]

            builder = MultiTurnGPUModeEnvGroupBuilder(
                problem=problem,
                renderer=self.renderer,
                group_size=self.group_size,
                max_turns=self.max_turns,
                reward_config=self.reward_config,
                system_prompt=self.system_prompt,
                num_correct_trials=self.num_correct_trials,
                measure_performance=self.measure_performance,
                early_stop_on_correct=self.early_stop_on_correct,
                speedup_threshold=self.speedup_threshold,
                modal_timeout=self.modal_timeout,
                gpumode_modal_app=self.gpumode_modal_app,
            )
            builders.append(builder)

        return builders


@chz.chz
class GPUModeDatasetBuilder(RLDatasetBuilder):
    """
    Builder for creating GPU Mode RL datasets.

    chz-compatible configuration class for GPU Mode training.
    """

    # Task selection
    task_root: str = ""  # Root dir containing task subdirs
    task_names: list[str] | None = None  # Filter to specific tasks
    gpu_type: str = "A100"
    gpumode_modal_app: str = "discord-bot-runner"

    # Training configuration
    batch_size: int = 4
    group_size: int = 4
    num_epochs: int = 1
    shuffle: bool = True

    # Multi-turn configuration
    max_turns: int = 4
    early_stop_on_correct: bool = True
    speedup_threshold: float | None = None

    # Evaluation configuration
    num_correct_trials: int = 5
    measure_performance: bool = True

    # Reward configuration (Kevin defaults)
    reward_format_weight: float = 0.0
    reward_compile_weight: float = 0.0
    reward_correctness_weight: float = 0.3
    reward_speed_weight: float = 1.0
    reward_length_weight: float = 0.0
    reward_thinking_weight: float = 0.0

    # Renderer
    renderer_name: str = "qwen3"

    # Test split
    test_fraction: float = 0.1

    # Prompt configuration
    prompt_option: str = "zero_shot"
    rag_index_path: str | None = None
    raicl_k: int = 3

    # Modal configuration
    modal_timeout: float = 300.0  # GPU Mode tasks are typically longer

    # Establish baselines on startup
    compute_baselines: bool = True

    async def __call__(self, tokenizer=None) -> tuple[RLDataset, RLDataset | None]:
        """Build train and optional test datasets."""
        # Discover tasks
        if not self.task_root:
            raise ValueError("task_root is required for GPU Mode dataset builder")

        all_problems = discover_gpumode_tasks(self.task_root, self.task_names)
        if not all_problems:
            raise ValueError(
                f"No GPU Mode tasks found in {self.task_root} " f"(filter: {self.task_names})"
            )

        # Set GPU type and prompt option on all problems
        for p in all_problems:
            p.gpu_type = self.gpu_type
            p.prompt_option = self.prompt_option
            p.raicl_k = self.raicl_k

        logger.info(
            "Discovered %d GPU Mode tasks: %s",
            len(all_problems),
            [p.task_name for p in all_problems],
        )

        # Compute baselines for speedup reward
        if self.compute_baselines and self.measure_performance:
            logger.info("Computing GPU Mode baselines...")
            for problem in all_problems:
                await evaluate_gpumode_baseline_async(
                    task_name=problem.task_name,
                    task_dir=problem.task_dir,
                    gpu_type=self.gpu_type,
                    app_name=self.gpumode_modal_app,
                )

        # Split train/test
        if self.test_fraction > 0 and len(all_problems) > 1:
            n_test = max(1, int(len(all_problems) * self.test_fraction))
            train_problems = all_problems[:-n_test]
            test_problems = all_problems[-n_test:]
        else:
            train_problems = all_problems
            test_problems = None

        # Create renderer
        renderer = renderers.get_renderer(self.renderer_name, tokenizer)

        # Create reward config
        reward_config = RewardConfig(
            format_weight=self.reward_format_weight,
            compile_weight=self.reward_compile_weight,
            correctness_weight=self.reward_correctness_weight,
            speed_weight=self.reward_speed_weight,
            length_weight=self.reward_length_weight,
            thinking_weight=self.reward_thinking_weight,
        )

        # Create train dataset
        train_dataset = GPUModeRLDataset(
            problems=train_problems,
            renderer=renderer,
            batch_size=self.batch_size,
            group_size=self.group_size,
            reward_config=reward_config,
            num_correct_trials=self.num_correct_trials,
            measure_performance=self.measure_performance,
            shuffle=self.shuffle,
            num_epochs=self.num_epochs,
            modal_timeout=self.modal_timeout,
            gpumode_modal_app=self.gpumode_modal_app,
        )

        # Create test dataset
        test_dataset = None
        if test_problems:
            test_dataset = GPUModeRLDataset(
                problems=test_problems,
                renderer=renderer,
                batch_size=self.batch_size,
                group_size=self.group_size,
                reward_config=reward_config,
                num_correct_trials=self.num_correct_trials,
                measure_performance=self.measure_performance,
                shuffle=False,
                num_epochs=1,
                modal_timeout=self.modal_timeout,
                gpumode_modal_app=self.gpumode_modal_app,
            )

        return train_dataset, test_dataset


@chz.chz
class MultiTurnGPUModeDatasetBuilder(RLDatasetBuilder):
    """
    Builder for creating multi-turn GPU Mode RL datasets (Kevin mode).
    """

    # Task selection
    task_root: str = ""
    task_names: list[str] | None = None
    gpu_type: str = "A100"
    gpumode_modal_app: str = "discord-bot-runner"

    # Training configuration
    batch_size: int = 4
    group_size: int = 4
    num_epochs: int = 1
    shuffle: bool = True

    # Multi-turn configuration
    max_turns: int = 4
    early_stop_on_correct: bool = True
    speedup_threshold: float | None = None

    # Evaluation configuration
    num_correct_trials: int = 5
    measure_performance: bool = True

    # Reward configuration (Kevin defaults)
    reward_format_weight: float = 0.0
    reward_compile_weight: float = 0.0
    reward_correctness_weight: float = 0.3
    reward_speed_weight: float = 1.0
    reward_length_weight: float = 0.0
    reward_thinking_weight: float = 0.0

    # Renderer
    renderer_name: str = "qwen3"

    # Test split
    test_fraction: float = 0.1

    # Prompt configuration
    prompt_option: str = "zero_shot"
    rag_index_path: str | None = None
    raicl_k: int = 3

    # Modal configuration
    modal_timeout: float = 300.0

    # Baselines
    compute_baselines: bool = True

    async def __call__(self, tokenizer=None) -> tuple[RLDataset, RLDataset | None]:
        """Build train and optional test datasets."""
        if not self.task_root:
            raise ValueError("task_root is required for GPU Mode dataset builder")

        all_problems = discover_gpumode_tasks(self.task_root, self.task_names)
        if not all_problems:
            raise ValueError(
                f"No GPU Mode tasks found in {self.task_root} " f"(filter: {self.task_names})"
            )

        for p in all_problems:
            p.gpu_type = self.gpu_type
            p.prompt_option = self.prompt_option
            p.raicl_k = self.raicl_k

        logger.info(
            "Discovered %d GPU Mode tasks: %s",
            len(all_problems),
            [p.task_name for p in all_problems],
        )

        # Compute baselines
        if self.compute_baselines and self.measure_performance:
            logger.info("Computing GPU Mode baselines...")
            for problem in all_problems:
                await evaluate_gpumode_baseline_async(
                    task_name=problem.task_name,
                    task_dir=problem.task_dir,
                    gpu_type=self.gpu_type,
                    app_name=self.gpumode_modal_app,
                )

        # Split
        if self.test_fraction > 0 and len(all_problems) > 1:
            n_test = max(1, int(len(all_problems) * self.test_fraction))
            train_problems = all_problems[:-n_test]
            test_problems = all_problems[-n_test:]
        else:
            train_problems = all_problems
            test_problems = None

        renderer = renderers.get_renderer(self.renderer_name, tokenizer)

        reward_config = RewardConfig(
            format_weight=self.reward_format_weight,
            compile_weight=self.reward_compile_weight,
            correctness_weight=self.reward_correctness_weight,
            speed_weight=self.reward_speed_weight,
            length_weight=self.reward_length_weight,
            thinking_weight=self.reward_thinking_weight,
        )

        train_dataset = MultiTurnGPUModeRLDataset(
            problems=train_problems,
            renderer=renderer,
            batch_size=self.batch_size,
            group_size=self.group_size,
            max_turns=self.max_turns,
            reward_config=reward_config,
            num_correct_trials=self.num_correct_trials,
            measure_performance=self.measure_performance,
            early_stop_on_correct=self.early_stop_on_correct,
            speedup_threshold=self.speedup_threshold,
            shuffle=self.shuffle,
            num_epochs=self.num_epochs,
            modal_timeout=self.modal_timeout,
            gpumode_modal_app=self.gpumode_modal_app,
        )

        test_dataset = None
        if test_problems:
            test_dataset = MultiTurnGPUModeRLDataset(
                problems=test_problems,
                renderer=renderer,
                batch_size=self.batch_size,
                group_size=self.group_size,
                max_turns=self.max_turns,
                reward_config=reward_config,
                num_correct_trials=self.num_correct_trials,
                measure_performance=self.measure_performance,
                early_stop_on_correct=self.early_stop_on_correct,
                speedup_threshold=self.speedup_threshold,
                shuffle=False,
                num_epochs=1,
                modal_timeout=self.modal_timeout,
                gpumode_modal_app=self.gpumode_modal_app,
            )

        return train_dataset, test_dataset
