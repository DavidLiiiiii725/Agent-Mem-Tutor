"""
Unit tests for meme_rl.memory_environment.MemoryEnvironment (Phase 1).
"""

import pytest
import torch

from meme_rl.memory_environment import MemoryEntry, MemoryEnvironment


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def env():
    """A small MemoryEnvironment with 64-dimensional embeddings."""
    return MemoryEnvironment(embedding_dim=64, alpha=0.5)


# ---------------------------------------------------------------------------
# MemoryEntry
# ---------------------------------------------------------------------------

class TestMemoryEntry:
    def test_default_access_weight(self):
        vec = torch.zeros(4)
        entry = MemoryEntry(id=0, embedding=vec, text_content="hello")
        assert entry.access_weight == 1.0

    def test_custom_access_weight(self):
        vec = torch.zeros(4)
        entry = MemoryEntry(id=1, embedding=vec, text_content="world", access_weight=2.5)
        assert entry.access_weight == 2.5


# ---------------------------------------------------------------------------
# MemoryEnvironment – basic CRUD
# ---------------------------------------------------------------------------

class TestCRUD:
    def test_add_increments_length(self, env):
        assert len(env) == 0
        env.add("fact one")
        assert len(env) == 1
        env.add("fact two")
        assert len(env) == 2

    def test_add_returns_sequential_ids(self, env):
        id0 = env.add("first")
        id1 = env.add("second")
        id2 = env.add("third")
        assert id0 == 0
        assert id1 == 1
        assert id2 == 2

    def test_delete_removes_entry(self, env):
        mem_id = env.add("to be deleted")
        assert env.delete(mem_id) is True
        assert len(env) == 0

    def test_delete_returns_false_for_missing(self, env):
        assert env.delete(999) is False

    def test_delete_removes_from_stm(self, env):
        mem_id = env.add("important fact")
        env.stm_ids.append(mem_id)
        env.delete(mem_id)
        assert mem_id not in env.stm_ids

    def test_get_entry_found(self, env):
        mem_id = env.add("a fact")
        entry = env.get_entry(mem_id)
        assert entry is not None
        assert entry.text_content == "a fact"

    def test_get_entry_missing(self, env):
        assert env.get_entry(42) is None

    def test_clear_resets_all(self, env):
        env.add("x")
        env.add("y")
        env.stm_ids = [0, 1]
        env.clear()
        assert len(env) == 0
        assert env.stm_ids == []


# ---------------------------------------------------------------------------
# MemoryEnvironment – embeddings
# ---------------------------------------------------------------------------

class TestEmbedding:
    def test_embed_returns_unit_vector(self, env):
        vec = env.embed("some text")
        norm = torch.norm(vec).item()
        assert abs(norm - 1.0) < 1e-5

    def test_embed_is_deterministic(self, env):
        v1 = env.embed("hello world")
        v2 = env.embed("hello world")
        assert torch.allclose(v1, v2)

    def test_embed_differs_per_text(self, env):
        v1 = env.embed("apple")
        v2 = env.embed("orange")
        # Very unlikely to be equal for different texts
        assert not torch.allclose(v1, v2)

    def test_custom_embed_fn(self):
        """Custom embed_fn is normalised before use."""
        def constant_embed(text: str) -> torch.Tensor:
            return torch.ones(8) * 3.0

        env = MemoryEnvironment(embedding_dim=8, embed_fn=constant_embed)
        vec = env.embed("anything")
        assert abs(torch.norm(vec).item() - 1.0) < 1e-5


# ---------------------------------------------------------------------------
# MemoryEnvironment – search
# ---------------------------------------------------------------------------

class TestSearch:
    def test_search_empty_returns_empty(self, env):
        assert env.search("query") == []

    def test_search_updates_stm(self, env):
        env.add("France capital is Paris")
        env.add("Germany capital is Berlin")
        env.search("capital of France", top_k=1)
        assert len(env.stm_ids) == 1

    def test_search_top_k_respected(self, env):
        for i in range(10):
            env.add(f"fact number {i}")
        results = env.search("fact", top_k=3)
        assert len(results) == 3

    def test_search_respects_access_weight(self, env):
        """A boosted entry should rank higher than a closer-in-text entry."""
        # Add two entries and boost one significantly
        id_weak = env.add("Paris is the capital of France")
        id_strong = env.add("Berlin is the capital of Germany")

        # Strongly boost the 'Germany' entry
        entry_strong = env.get_entry(id_strong)
        entry_strong.access_weight = 100.0

        results = env.search("capital city", top_k=2)
        top_id = results[0][1].id
        assert top_id == id_strong, "Boosted entry should rank first"

    def test_search_returns_sorted_descending(self, env):
        for i in range(5):
            env.add(f"memory {i}")
        results = env.search("memory", top_k=5)
        scores = [s for s, _ in results]
        assert scores == sorted(scores, reverse=True)


# ---------------------------------------------------------------------------
# MemoryEnvironment – Mistake Book weight update
# ---------------------------------------------------------------------------

class TestMistakeBook:
    def test_update_weight_increases(self, env):
        mem_id = env.add("critical fact")
        initial_weight = env.get_entry(mem_id).access_weight
        env.update_weight(mem_id, p_forget=1.0)
        new_weight = env.get_entry(mem_id).access_weight
        assert new_weight == pytest.approx(initial_weight + env.alpha)

    def test_update_weight_no_change_on_recall(self, env):
        mem_id = env.add("recalled fact")
        initial_weight = env.get_entry(mem_id).access_weight
        env.update_weight(mem_id, p_forget=0.0)
        assert env.get_entry(mem_id).access_weight == pytest.approx(initial_weight)

    def test_update_weight_missing_id_is_noop(self, env):
        # Should not raise; missing ids are silently ignored
        env.update_weight(999, p_forget=1.0)


# ---------------------------------------------------------------------------
# MemoryEnvironment – STM helpers
# ---------------------------------------------------------------------------

class TestSTM:
    def test_stm_contains_true(self, env):
        mem_id = env.add("stm fact")
        env.stm_ids.append(mem_id)
        assert env.stm_contains(mem_id) is True

    def test_stm_contains_false(self, env):
        mem_id = env.add("not in stm")
        assert env.stm_contains(mem_id) is False


# ---------------------------------------------------------------------------
# MemoryEnvironment – action parser
# ---------------------------------------------------------------------------

class TestExecuteAction:
    def test_search_action_parsed(self, env):
        env.add("Paris is the capital of France")
        text = "[SEARCH(capital of France)] Let me look that up."
        result = env.execute_action(text, top_k=1)
        assert len(result["search_results"]) >= 1

    def test_add_action_parsed(self, env):
        text = "[ADD(The speed of light is 299,792,458 m/s)]"
        result = env.execute_action(text)
        assert len(result["added_ids"]) == 1
        assert len(env) == 1

    def test_delete_action_parsed(self, env):
        mem_id = env.add("temporary fact")
        text = f"[DELETE({mem_id})]"
        result = env.execute_action(text)
        assert mem_id in result["deleted_ids"]
        assert len(env) == 0

    def test_multiple_actions_in_one_text(self, env):
        env.add("existing fact")
        text = "[ADD(new fact)] [SEARCH(query)] some text"
        result = env.execute_action(text, top_k=2)
        assert len(result["added_ids"]) == 1
        assert len(result["search_results"]) >= 1

    def test_no_actions_returns_empty_lists(self, env):
        result = env.execute_action("Just a plain response with no tool calls.")
        assert result == {"search_results": [], "added_ids": [], "deleted_ids": []}


# ---------------------------------------------------------------------------
# MemoryEnvironment – repr and length
# ---------------------------------------------------------------------------

class TestMisc:
    def test_repr_contains_key_info(self, env):
        r = repr(env)
        assert "MemoryEnvironment" in r
        assert "64" in r

    def test_len_after_add_delete(self, env):
        id0 = env.add("a")
        id1 = env.add("b")
        assert len(env) == 2
        env.delete(id0)
        assert len(env) == 1
        env.delete(id1)
        assert len(env) == 0
