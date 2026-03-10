"""
Phase 2: Reward Function & Judge
==================================
Computes the total per-trajectory reward for MemE-RL::

    R_total = R_task - λ_f · P_forget + γ · R_compact

Components
----------
R_task ∈ [0, 1]
    Task completion score.  Evaluated by keyword-overlap against the
    ideal response (lightweight proxy for an LLM-as-a-Judge call).
    Replace :func:`compute_r_task` with a real judge for production use.

P_forget ∈ {0, 1}
    Forgetting penalty.  Equals ``1`` when the critical ground-truth
    memory :math:`m^*` was *not* loaded into STM during generation,
    ``0`` otherwise.  Scaled by ``lambda_f`` (default 5.0) in R_total.

R_compact ∈ [-1, 0]
    Compactness penalty.  A minor deduction for retrieving too many
    useless facts, encouraging retrieval precision.  Scaled by ``gamma``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from .memory_environment import MemoryEnvironment


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class RewardConfig:
    """Hyper-parameters for the reward function.

    Attributes
    ----------
    lambda_f:
        Forgetting-penalty scalar (default ``5.0``).
    gamma:
        Compactness-penalty scalar (default ``0.1``).
    max_useful_results:
        Maximum number of retrieved memories considered "useful" before
        the compactness penalty activates (default ``3``).
    """

    lambda_f: float = 5.0
    gamma: float = 0.1
    max_useful_results: int = 3


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


@dataclass
class RewardOutput:
    """All reward components for one trajectory.

    Attributes
    ----------
    r_total:
        Composite reward ``R_task - lambda_f·P_forget + gamma·R_compact``.
    r_task:
        Task completion score ∈ [0, 1].
    p_forget:
        Forgetting penalty ∈ {0, 1}.
    r_compact:
        Compactness penalty ∈ [-1, 0].
    missed_memory_id:
        Id of the critical memory that was missed (set when
        ``p_forget == 1``), or ``None`` when recall succeeded.
    """

    r_total: float
    r_task: float
    p_forget: float
    r_compact: float
    missed_memory_id: Optional[int] = None


# ---------------------------------------------------------------------------
# Component computations
# ---------------------------------------------------------------------------


def compute_r_task(response: str, ideal_response: str) -> float:
    """Compute *R_task* ∈ [0, 1] via word-level recall against *ideal_response*.

    This is a lightweight keyword-overlap proxy.  In production replace this
    function with an LLM-as-a-Judge call or an exact-match check against
    annotated ground-truth.

    Parameters
    ----------
    response:
        The agent's generated answer.
    ideal_response:
        The reference answer.

    Returns
    -------
    float
        Fraction of *ideal_response* tokens that appear in *response*,
        clipped to ``[0.0, 1.0]``.
    """

    def _tokenize(text: str) -> set:
        return set(re.findall(r"\b\w+\b", text.lower()))

    ideal_tokens = _tokenize(ideal_response)
    if not ideal_tokens:
        return 0.0

    response_tokens = _tokenize(response)
    overlap = len(response_tokens & ideal_tokens)
    return min(overlap / len(ideal_tokens), 1.0)


def compute_p_forget(env: MemoryEnvironment, required_memory_id: int) -> float:
    """Compute *P_forget* ∈ {0, 1}.

    Returns ``1.0`` when the critical memory *required_memory_id* was **not**
    loaded into STM during the rollout, ``0.0`` when it was recalled.

    Parameters
    ----------
    env:
        The :class:`~meme_rl.memory_environment.MemoryEnvironment` instance
        (STM is inspected *after* all SEARCH actions have been executed).
    required_memory_id:
        The integer id of the critical memory :math:`m^*`.
    """
    return 0.0 if env.stm_contains(required_memory_id) else 1.0


def compute_r_compact(retrieved_count: int, max_useful: int) -> float:
    """Compute *R_compact* ∈ [-1, 0].

    No penalty when ``retrieved_count <= max_useful``; scales linearly
    towards ``-1.0`` as excess retrievals grow.

    Parameters
    ----------
    retrieved_count:
        Number of memory entries retrieved during this rollout.
    max_useful:
        The threshold below which retrieval is considered precise.
    """
    if retrieved_count <= max_useful:
        return 0.0
    excess = retrieved_count - max_useful
    return max(-1.0, -excess / max(max_useful, 1))


# ---------------------------------------------------------------------------
# RewardCalculator
# ---------------------------------------------------------------------------


class RewardCalculator:
    """Evaluates a single trajectory and returns a :class:`RewardOutput`.

    Parameters
    ----------
    config:
        Hyper-parameter configuration; defaults to :class:`RewardConfig`
        with its default values.
    """

    def __init__(self, config: Optional[RewardConfig] = None) -> None:
        self.config: RewardConfig = config or RewardConfig()

    def evaluate(
        self,
        response: str,
        ideal_response: str,
        env: MemoryEnvironment,
        required_memory_id: int,
        retrieved_count: int,
    ) -> RewardOutput:
        """Compute the full reward for one trajectory.

        Parameters
        ----------
        response:
            The agent's generated response text.
        ideal_response:
            The ground-truth ideal answer.
        env:
            The :class:`~meme_rl.memory_environment.MemoryEnvironment`
            instance.  Its ``stm_ids`` list must already reflect the
            SEARCH calls executed during this rollout.
        required_memory_id:
            The id of the critical memory :math:`m^*` that the agent
            *must* retrieve to answer correctly.
        retrieved_count:
            Total number of memory entries retrieved during this rollout
            (used for the compactness penalty).

        Returns
        -------
        RewardOutput
            A dataclass containing ``r_total`` and all component scores.
        """
        cfg = self.config

        r_task = compute_r_task(response, ideal_response)
        p_forget = compute_p_forget(env, required_memory_id)
        r_compact = compute_r_compact(retrieved_count, cfg.max_useful_results)

        r_total = r_task - cfg.lambda_f * p_forget + cfg.gamma * r_compact

        return RewardOutput(
            r_total=r_total,
            r_task=r_task,
            p_forget=p_forget,
            r_compact=r_compact,
            missed_memory_id=required_memory_id if p_forget > 0 else None,
        )
