"""
MemE-RL: End-to-End Demo
=========================
Demonstrates all four phases of the MemE-RL framework using a lightweight
simulation policy (no GPU / large model required).

Run with::

    python main.py

The script:
1. Generates a small synthetic dataset (Phase 4).
2. Populates the MemoryEnvironment with the critical facts (Phase 1).
3. Runs a GRPO training loop with a simulation policy (Phase 3).
4. Prints per-step reward statistics and Mistake Book events.
"""

from __future__ import annotations

import json

from meme_rl import (
    GRPOConfig,
    GRPOTrainer,
    MemoryEnvironment,
    RewardConfig,
    generate_dataset,
)


# ---------------------------------------------------------------------------
# Simulation policy
# ---------------------------------------------------------------------------

def make_simulation_policy(env: MemoryEnvironment):
    """Return a policy_fn that always emits a SEARCH action.

    In a real system the LLM would generate this text.  Here we produce a
    minimal response that:
    * Searches the LTM with the prompt as the query.
    * Includes the top retrieved fact in the answer.
    """

    def policy_fn(prompt: str) -> str:
        search_tag = f"[SEARCH({prompt})]"
        results = env.search(prompt, top_k=3)
        if results:
            _, top_entry = results[0]
            answer = top_entry.text_content
        else:
            answer = "I don't have information about that."
        return f"{search_tag}\n{answer}"

    return policy_fn


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("MemE-RL Demo – Memory Error-Driven Reinforcement Learning")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Phase 4: Generate synthetic dataset
    # ------------------------------------------------------------------
    print("\n[Phase 4] Generating synthetic dataset …")
    dataset = generate_dataset(n=10, seed=42)
    print(f"  Generated {len(dataset)} samples.")
    print(f"  Example sample:\n  {json.dumps(dataset[0], indent=4)}")

    # ------------------------------------------------------------------
    # Phase 1: Initialise the MemoryEnvironment
    # ------------------------------------------------------------------
    print("\n[Phase 1] Initialising MemoryEnvironment …")
    env = MemoryEnvironment(embedding_dim=64, alpha=0.5)
    print(f"  {env}")

    # ------------------------------------------------------------------
    # Simulation policy (wraps the env so it can call search)
    # ------------------------------------------------------------------
    policy_fn = make_simulation_policy(env)

    # ------------------------------------------------------------------
    # Phase 2 + 3: GRPO Trainer with Reward Calculator
    # ------------------------------------------------------------------
    print("\n[Phase 3] Setting up GRPOTrainer …")
    reward_cfg = RewardConfig(lambda_f=5.0, gamma=0.1, max_useful_results=3)
    grpo_cfg = GRPOConfig(
        group_size=4,
        reward_config=reward_cfg,
        top_k_retrieve=3,
    )
    trainer = GRPOTrainer(env=env, config=grpo_cfg, policy_fn=policy_fn)

    print("\n[Training] Running GRPO loop …\n")
    log = trainer.train(dataset=dataset, epochs=1, verbose=True)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Training complete.")
    total_forget = sum(s["forget_count"] for s in log)
    mean_final_reward = sum(s["mean_reward"] for s in log) / len(log)
    print(f"  Steps:               {len(log)}")
    print(f"  Total forget events: {total_forget}")
    print(f"  Mean reward (avg):   {mean_final_reward:.3f}")
    print(f"  Mistake Book events: {len(trainer.mistake_book.events)}")

    if trainer.mistake_book.events:
        print("\n  Last Mistake Book event:")
        print(f"  {json.dumps(trainer.mistake_book.events[-1], indent=4)}")

    print("\nDone.")


if __name__ == "__main__":
    main()
