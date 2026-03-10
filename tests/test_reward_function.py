"""
Unit tests for meme_rl.reward_function (Phase 2).
"""

import pytest

from meme_rl.memory_environment import MemoryEnvironment
from meme_rl.reward_function import (
    RewardCalculator,
    RewardConfig,
    compute_p_forget,
    compute_r_compact,
    compute_r_task,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def env():
    return MemoryEnvironment(embedding_dim=32, alpha=0.5)


# ---------------------------------------------------------------------------
# compute_r_task
# ---------------------------------------------------------------------------

class TestComputeRTask:
    def test_perfect_match(self):
        r = compute_r_task("Paris is the capital of France", "Paris is the capital of France")
        assert r == pytest.approx(1.0)

    def test_no_overlap(self):
        r = compute_r_task("hello world", "foo bar baz")
        assert r == pytest.approx(0.0)

    def test_partial_overlap(self):
        r = compute_r_task("Paris is the capital", "Paris is the capital of France")
        assert 0.0 < r < 1.0

    def test_empty_ideal_response(self):
        r = compute_r_task("anything", "")
        assert r == pytest.approx(0.0)

    def test_score_clipped_to_one(self):
        # response has more words than ideal – should not exceed 1.0
        r = compute_r_task("a b c d e f", "a b")
        assert r <= 1.0

    def test_case_insensitive(self):
        r = compute_r_task("PARIS is the CAPITAL", "paris is the capital")
        assert r == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# compute_p_forget
# ---------------------------------------------------------------------------

class TestComputePForget:
    def test_p_forget_zero_when_in_stm(self, env):
        mem_id = env.add("critical fact")
        env.stm_ids.append(mem_id)
        assert compute_p_forget(env, mem_id) == pytest.approx(0.0)

    def test_p_forget_one_when_not_in_stm(self, env):
        mem_id = env.add("forgotten fact")
        # Do NOT add to stm_ids
        assert compute_p_forget(env, mem_id) == pytest.approx(1.0)

    def test_p_forget_one_after_stm_clear(self, env):
        mem_id = env.add("fact")
        env.stm_ids.append(mem_id)
        env.stm_ids.clear()
        assert compute_p_forget(env, mem_id) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# compute_r_compact
# ---------------------------------------------------------------------------

class TestComputeRCompact:
    def test_zero_when_within_limit(self):
        assert compute_r_compact(retrieved_count=2, max_useful=3) == pytest.approx(0.0)

    def test_zero_at_limit(self):
        assert compute_r_compact(retrieved_count=3, max_useful=3) == pytest.approx(0.0)

    def test_negative_when_over_limit(self):
        r = compute_r_compact(retrieved_count=6, max_useful=3)
        assert r < 0.0

    def test_capped_at_minus_one(self):
        r = compute_r_compact(retrieved_count=1000, max_useful=1)
        assert r >= -1.0

    def test_zero_retrievals(self):
        assert compute_r_compact(retrieved_count=0, max_useful=3) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# RewardConfig
# ---------------------------------------------------------------------------

class TestRewardConfig:
    def test_defaults(self):
        cfg = RewardConfig()
        assert cfg.lambda_f == pytest.approx(5.0)
        assert cfg.gamma == pytest.approx(0.1)
        assert cfg.max_useful_results == 3

    def test_custom_values(self):
        cfg = RewardConfig(lambda_f=10.0, gamma=0.5, max_useful_results=5)
        assert cfg.lambda_f == pytest.approx(10.0)
        assert cfg.gamma == pytest.approx(0.5)
        assert cfg.max_useful_results == 5


# ---------------------------------------------------------------------------
# RewardCalculator.evaluate
# ---------------------------------------------------------------------------

class TestRewardCalculator:
    def test_no_forget_good_task(self, env):
        """R_total should be high when the fact is recalled and answer matches."""
        mem_id = env.add("The capital of France is Paris")
        env.stm_ids.append(mem_id)  # simulate successful retrieval

        calc = RewardCalculator()
        out = calc.evaluate(
            response="The capital of France is Paris",
            ideal_response="The capital of France is Paris",
            env=env,
            required_memory_id=mem_id,
            retrieved_count=1,
        )

        assert out.r_task == pytest.approx(1.0)
        assert out.p_forget == pytest.approx(0.0)
        assert out.r_compact == pytest.approx(0.0)
        assert out.r_total == pytest.approx(1.0)
        assert out.missed_memory_id is None

    def test_forget_penalty_applied(self, env):
        """P_forget = 1 should heavily penalise R_total."""
        mem_id = env.add("Berlin is the capital of Germany")
        # Do not add to stm_ids – simulate forgetting

        calc = RewardCalculator(RewardConfig(lambda_f=5.0))
        out = calc.evaluate(
            response="I don't know",
            ideal_response="Berlin is the capital of Germany",
            env=env,
            required_memory_id=mem_id,
            retrieved_count=0,
        )

        assert out.p_forget == pytest.approx(1.0)
        assert out.missed_memory_id == mem_id
        # r_total = r_task - 5.0 * 1.0 + gamma * 0.0 = r_task - 5.0
        assert out.r_total == pytest.approx(out.r_task - 5.0, abs=1e-4)

    def test_compactness_penalty_applied(self, env):
        """Retrieving many useless facts should reduce R_total."""
        mem_id = env.add("Tokyo is the capital of Japan")
        env.stm_ids.append(mem_id)

        cfg = RewardConfig(lambda_f=5.0, gamma=0.1, max_useful_results=3)
        calc = RewardCalculator(cfg)
        out = calc.evaluate(
            response="Tokyo is the capital of Japan",
            ideal_response="Tokyo is the capital of Japan",
            env=env,
            required_memory_id=mem_id,
            retrieved_count=13,  # 10 excess
        )

        assert out.r_compact < 0.0
        assert out.r_total < out.r_task  # penalty was applied

    def test_r_total_formula_correct(self, env):
        """Verify the exact formula R_total = R_task - λ_f·P_forget + γ·R_compact."""
        mem_id = env.add("some fact")
        # Simulate forgetting (p_forget = 1)

        cfg = RewardConfig(lambda_f=3.0, gamma=0.2, max_useful_results=2)
        calc = RewardCalculator(cfg)
        out = calc.evaluate(
            response="partially correct answer",
            ideal_response="partially correct answer xyz",
            env=env,
            required_memory_id=mem_id,
            retrieved_count=4,  # 2 excess over max_useful=2
        )

        expected = out.r_task - 3.0 * out.p_forget + 0.2 * out.r_compact
        assert out.r_total == pytest.approx(expected, abs=1e-6)
