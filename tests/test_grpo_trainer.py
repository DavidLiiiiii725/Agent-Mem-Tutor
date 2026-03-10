"""
Unit tests for meme_rl.grpo_trainer (Phase 3).
"""

import pytest

from meme_rl.grpo_trainer import (
    GRPOConfig,
    GRPOTrainer,
    MistakeBook,
    Trajectory,
    compute_group_advantages,
)
from meme_rl.memory_environment import MemoryEnvironment
from meme_rl.reward_function import RewardConfig, RewardOutput


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def env():
    return MemoryEnvironment(embedding_dim=32, alpha=0.5)


def make_search_policy(env: MemoryEnvironment):
    """Policy that always searches and returns the top result."""
    def policy_fn(prompt: str) -> str:
        results = env.search(prompt, top_k=3)
        if results:
            _, top = results[0]
            return f"[SEARCH({prompt})]\n{top.text_content}"
        return "[SEARCH(query)]\nI don't know."
    return policy_fn


def make_no_search_policy():
    """Policy that never searches – causes P_forget = 1."""
    def policy_fn(prompt: str) -> str:
        return "I have no idea."
    return policy_fn


# ---------------------------------------------------------------------------
# compute_group_advantages
# ---------------------------------------------------------------------------

class TestComputeGroupAdvantages:
    def test_empty_input(self):
        assert compute_group_advantages([]) == []

    def test_single_element(self):
        # std = 0, mean = r, advantage = (r - r) / eps = 0
        adv = compute_group_advantages([5.0])
        assert len(adv) == 1
        assert adv[0] == pytest.approx(0.0, abs=1e-4)

    def test_normalised_mean_zero(self):
        rewards = [1.0, 2.0, 3.0, 4.0]
        advantages = compute_group_advantages(rewards)
        mean_adv = sum(advantages) / len(advantages)
        assert abs(mean_adv) < 1e-5

    def test_higher_reward_has_higher_advantage(self):
        rewards = [0.0, 1.0, 2.0, 10.0]
        advantages = compute_group_advantages(rewards)
        assert advantages[-1] > advantages[0]

    def test_identical_rewards(self):
        rewards = [3.0, 3.0, 3.0, 3.0]
        advantages = compute_group_advantages(rewards)
        # All advantages should be close to 0
        for adv in advantages:
            assert abs(adv) < 1e-4


# ---------------------------------------------------------------------------
# MistakeBook
# ---------------------------------------------------------------------------

class TestMistakeBook:
    def test_no_event_when_recall_succeeds(self, env):
        mem_id = env.add("key fact")
        env.stm_ids.append(mem_id)

        reward = RewardOutput(
            r_total=1.0, r_task=1.0, p_forget=0.0, r_compact=0.0,
            missed_memory_id=None,
        )
        traj = Trajectory(response="answer", reward=reward)

        book = MistakeBook(env)
        book.process_trajectory(traj)

        assert len(book.events) == 0
        assert env.get_entry(mem_id).access_weight == pytest.approx(1.0)

    def test_event_logged_on_forget(self, env):
        mem_id = env.add("forgotten fact")

        reward = RewardOutput(
            r_total=-4.0, r_task=0.0, p_forget=1.0, r_compact=0.0,
            missed_memory_id=mem_id,
        )
        traj = Trajectory(response="I don't know", reward=reward)

        book = MistakeBook(env)
        book.process_trajectory(traj)

        assert len(book.events) == 1
        assert book.events[0]["memory_id"] == mem_id

    def test_weight_increases_on_forget(self, env):
        mem_id = env.add("critical fact")
        initial_weight = env.get_entry(mem_id).access_weight

        reward = RewardOutput(
            r_total=-4.0, r_task=0.0, p_forget=1.0, r_compact=0.0,
            missed_memory_id=mem_id,
        )
        traj = Trajectory(response="wrong", reward=reward)

        book = MistakeBook(env)
        book.process_trajectory(traj)

        new_weight = env.get_entry(mem_id).access_weight
        assert new_weight > initial_weight

    def test_multiple_trajectories_accumulate_events(self, env):
        m1 = env.add("fact1")
        m2 = env.add("fact2")

        book = MistakeBook(env)
        for mem_id in [m1, m2]:
            r = RewardOutput(
                r_total=-4.0, r_task=0.0, p_forget=1.0, r_compact=0.0,
                missed_memory_id=mem_id,
            )
            book.process_trajectory(Trajectory(response="x", reward=r))

        assert len(book.events) == 2


# ---------------------------------------------------------------------------
# GRPOConfig
# ---------------------------------------------------------------------------

class TestGRPOConfig:
    def test_defaults(self):
        cfg = GRPOConfig()
        assert cfg.group_size == 4
        assert cfg.top_k_retrieve == 3

    def test_custom(self):
        cfg = GRPOConfig(group_size=8, top_k_retrieve=5)
        assert cfg.group_size == 8
        assert cfg.top_k_retrieve == 5


# ---------------------------------------------------------------------------
# GRPOTrainer
# ---------------------------------------------------------------------------

class TestGRPOTrainer:
    def test_requires_policy_fn_or_model(self, env):
        with pytest.raises(ValueError):
            GRPOTrainer(env=env)  # no policy_fn, no model

    def test_simulation_mode_step_returns_summary(self, env):
        mem_id = env.add("The capital of France is Paris")

        cfg = GRPOConfig(group_size=2)
        trainer = GRPOTrainer(
            env=env,
            config=cfg,
            policy_fn=make_search_policy(env),
        )

        summary = trainer.step(
            prompt="What is the capital of France?",
            required_memory_id=mem_id,
            ideal_response="The capital of France is Paris",
        )

        assert "mean_reward" in summary
        assert "forget_count" in summary
        assert len(summary["trajectories"]) == 2

    def test_advantages_length_equals_group_size(self, env):
        mem_id = env.add("some fact")

        cfg = GRPOConfig(group_size=4)
        trainer = GRPOTrainer(
            env=env, config=cfg, policy_fn=make_no_search_policy()
        )
        summary = trainer.step(
            prompt="some query",
            required_memory_id=mem_id,
            ideal_response="some fact",
        )
        assert len(summary["advantages"]) == 4

    def test_forget_events_trigger_mistake_book(self, env):
        """When no-search policy is used, P_forget=1 should trigger Mistake Book."""
        mem_id = env.add("key information")

        cfg = GRPOConfig(group_size=2)
        trainer = GRPOTrainer(
            env=env, config=cfg, policy_fn=make_no_search_policy()
        )
        trainer.step(
            prompt="what is the key information?",
            required_memory_id=mem_id,
            ideal_response="key information",
        )

        entry = env.get_entry(mem_id)
        assert entry.access_weight > 1.0, "Weight should have been boosted"

    def test_training_log_populated(self, env):
        mem_id = env.add("log test fact")

        cfg = GRPOConfig(group_size=2)
        trainer = GRPOTrainer(
            env=env, config=cfg, policy_fn=make_no_search_policy()
        )
        trainer.step("query", mem_id, "log test fact")
        trainer.step("query2", mem_id, "log test fact")

        assert len(trainer.training_log) == 2

    def test_train_method_runs_multiple_steps(self, env):
        dataset = [
            {
                "user_query": "What is A?",
                "required_memory_fact": "A is apple.",
                "ideal_response": "A is apple.",
            },
            {
                "user_query": "What is B?",
                "required_memory_fact": "B is banana.",
                "ideal_response": "B is banana.",
            },
        ]

        cfg = GRPOConfig(group_size=2)
        trainer = GRPOTrainer(
            env=env, config=cfg, policy_fn=make_no_search_policy()
        )
        log = trainer.train(dataset, epochs=1, verbose=False)
        assert len(log) == 2

    def test_train_multiple_epochs(self, env):
        dataset = [
            {
                "user_query": "What is X?",
                "required_memory_fact": "X is xenon.",
                "ideal_response": "X is xenon.",
            }
        ]

        cfg = GRPOConfig(group_size=2)
        trainer = GRPOTrainer(
            env=env, config=cfg, policy_fn=make_no_search_policy()
        )
        log = trainer.train(dataset, epochs=3, verbose=False)
        assert len(log) == 3

    def test_summary_contains_all_keys(self, env):
        mem_id = env.add("fact")
        cfg = GRPOConfig(group_size=2)
        trainer = GRPOTrainer(
            env=env, config=cfg, policy_fn=make_no_search_policy()
        )
        summary = trainer.step("query", mem_id, "fact")
        for key in ("mean_reward", "max_reward", "min_reward",
                    "advantages", "forget_count", "trajectories"):
            assert key in summary

    def test_search_policy_reduces_forget_events(self, env):
        """A policy that searches should have fewer forget events than one that doesn't."""
        mem_id_search = env.add("fact for search policy")
        mem_id_no_search = env.add("fact for no-search policy")

        cfg = GRPOConfig(group_size=4)

        trainer_search = GRPOTrainer(
            env=env, config=cfg, policy_fn=make_search_policy(env)
        )
        sum_search = trainer_search.step(
            "fact for search policy", mem_id_search, "fact for search policy"
        )

        env2 = MemoryEnvironment(embedding_dim=32, alpha=0.5)
        env2.add("fact for no-search policy")
        trainer_no_search = GRPOTrainer(
            env=env2, config=cfg, policy_fn=make_no_search_policy()
        )
        sum_no_search = trainer_no_search.step(
            "fact for no-search policy", 0, "fact for no-search policy"
        )

        assert sum_search["forget_count"] <= sum_no_search["forget_count"]
