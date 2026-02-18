"""KernelBench and GPU Mode RL environments."""

from kernel_rl.envs.gpumode_client import (
    GPUModeProblem,
    discover_gpumode_tasks,
    evaluate_gpumode_kernel_async,
    parse_gpumode_response,
)
from kernel_rl.envs.gpumode_env import (
    GPUModeDatasetBuilder,
    GPUModeEnv,
    GPUModeEnvGroupBuilder,
    GPUModeRLDataset,
    MultiTurnGPUModeDatasetBuilder,
    MultiTurnGPUModeEnv,
    MultiTurnGPUModeEnvGroupBuilder,
    MultiTurnGPUModeRLDataset,
)
from kernel_rl.envs.kernelbench_client import (
    KernelBenchProblem,
    KernelEvalResult,
    evaluate_kernel,
    get_problem_ids,
    get_prompt_for_problem,
    get_reference_code,
)
from kernel_rl.envs.kernelbench_env import (
    KernelBenchDatasetBuilder,
    KernelBenchEnv,
    KernelBenchEnvGroupBuilder,
    KernelBenchRLDataset,
)
from kernel_rl.envs.multiturn_kernelbench_env import (
    MultiTurnKernelBenchDatasetBuilder,
    MultiTurnKernelBenchEnv,
    MultiTurnKernelBenchEnvGroupBuilder,
    MultiTurnKernelBenchRLDataset,
    MultiTurnState,
)

__all__ = [
    # Single-turn (KernelBench)
    "KernelBenchProblem",
    "KernelEvalResult",
    "evaluate_kernel",
    "get_problem_ids",
    "get_prompt_for_problem",
    "get_reference_code",
    "KernelBenchDatasetBuilder",
    "KernelBenchEnv",
    "KernelBenchEnvGroupBuilder",
    "KernelBenchRLDataset",
    # Multi-turn KernelBench (Kevin mode)
    "MultiTurnKernelBenchDatasetBuilder",
    "MultiTurnKernelBenchEnv",
    "MultiTurnKernelBenchEnvGroupBuilder",
    "MultiTurnKernelBenchRLDataset",
    "MultiTurnState",
    # GPU Mode
    "GPUModeProblem",
    "discover_gpumode_tasks",
    "evaluate_gpumode_kernel_async",
    "parse_gpumode_response",
    "GPUModeDatasetBuilder",
    "GPUModeEnv",
    "GPUModeEnvGroupBuilder",
    "GPUModeRLDataset",
    "MultiTurnGPUModeDatasetBuilder",
    "MultiTurnGPUModeEnv",
    "MultiTurnGPUModeEnvGroupBuilder",
    "MultiTurnGPUModeRLDataset",
]
