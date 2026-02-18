import pytest

from kernel_rl.training.reward import RewardConfig, compute_reward, length_reward, speed_reward


def _base_eval_result() -> dict:
    return {
        "format_ok": True,
        "compiled": True,
        "correctness": True,
        "tests_passed": 1,
        "tests_total": 1,
        "speedup": None,
        "runtime_ms": None,
        "baseline_runtime_ms": None,
        "cheated": False,
        "error_message": None,
        "code_length": 100,
        "metadata": {},
    }


def test_speed_reward_threshold():
    cfg = RewardConfig(speed_baseline=1.0, speed_scale=1.0)
    eval_result = _base_eval_result()
    eval_result["speedup"] = 0.9
    assert speed_reward(eval_result, cfg, use_speed=True) == 0.0

    eval_result["speedup"] = 1.0
    assert speed_reward(eval_result, cfg, use_speed=True) == 1.0


def test_compute_reward_includes_speedup():
    cfg = RewardConfig(
        correctness_weight=0.3,
        speed_weight=1.0,
        speed_baseline=1.0,
        speed_scale=1.0,
    )
    eval_result = _base_eval_result()
    eval_result["speedup"] = 2.0
    assert compute_reward(eval_result, cfg) == pytest.approx(2.3)


def test_length_reward_uses_code_length():
    cfg = RewardConfig(length_min=10, length_max=20)
    eval_result = _base_eval_result()

    eval_result["code_length"] = 5
    assert length_reward(eval_result, cfg) == 1.0

    eval_result["code_length"] = 25
    assert length_reward(eval_result, cfg) == 0.0

    eval_result["code_length"] = 15
    assert length_reward(eval_result, cfg) == pytest.approx(0.5)
