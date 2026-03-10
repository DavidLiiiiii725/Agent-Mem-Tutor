"""
MemE-RL: Memory Error-Driven Reinforcement Learning
=====================================================
An agentic system that optimises Long-Term Memory (LTM) retrieval and
storage using Group Relative Policy Optimisation (GRPO).  The core
novelty is a "Forgetting Penalty & Dynamic Re-weighting" mechanism
(the Mistake Book), analogous to human spaced repetition.

Modules
-------
memory_environment : Phase 1 – LTM vector database with access_weight
reward_function    : Phase 2 – R_total reward calculator (P_forget, R_task, R_compact)
grpo_trainer       : Phase 3 – GRPO training loop + Mistake Book integration
data_generator     : Phase 4 – synthetic {user_query, required_memory_fact, ideal_response} data
"""

from .memory_environment import MemoryEnvironment, MemoryEntry
from .reward_function import RewardCalculator, RewardConfig, RewardOutput
from .grpo_trainer import GRPOTrainer, GRPOConfig, MistakeBook, compute_group_advantages
from .data_generator import generate_dataset, load_dataset

__all__ = [
    "MemoryEnvironment",
    "MemoryEntry",
    "RewardCalculator",
    "RewardConfig",
    "RewardOutput",
    "GRPOTrainer",
    "GRPOConfig",
    "MistakeBook",
    "compute_group_advantages",
    "generate_dataset",
    "load_dataset",
]
