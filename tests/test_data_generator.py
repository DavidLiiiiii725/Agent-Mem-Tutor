"""
Unit tests for meme_rl.data_generator (Phase 4).
"""

import json
import os
import tempfile

import pytest

from meme_rl.data_generator import (
    generate_dataset,
    load_dataset,
)


# ---------------------------------------------------------------------------
# generate_dataset
# ---------------------------------------------------------------------------

class TestGenerateDataset:
    def test_returns_correct_length(self):
        dataset = generate_dataset(n=20, seed=0)
        assert len(dataset) == 20

    def test_each_sample_has_required_keys(self):
        dataset = generate_dataset(n=10, seed=1)
        required_keys = {"user_query", "required_memory_fact", "ideal_response"}
        for sample in dataset:
            assert set(sample.keys()) == required_keys

    def test_values_are_strings(self):
        dataset = generate_dataset(n=5, seed=2)
        for sample in dataset:
            for v in sample.values():
                assert isinstance(v, str)
                assert len(v) > 0

    def test_reproducible_with_same_seed(self):
        d1 = generate_dataset(n=10, seed=42)
        d2 = generate_dataset(n=10, seed=42)
        assert d1 == d2

    def test_different_seeds_produce_different_data(self):
        d1 = generate_dataset(n=10, seed=0)
        d2 = generate_dataset(n=10, seed=99)
        # Allow for occasional coincidental equality but very unlikely for 10 samples
        assert d1 != d2

    def test_n_zero_returns_empty(self):
        dataset = generate_dataset(n=0)
        assert dataset == []

    def test_large_n(self):
        dataset = generate_dataset(n=500, seed=7)
        assert len(dataset) == 500

    def test_no_unfilled_placeholders(self):
        """All {placeholder} tokens should be replaced in every field."""
        dataset = generate_dataset(n=50, seed=3)
        for sample in dataset:
            for field, value in sample.items():
                assert "{" not in value, (
                    f"Unfilled placeholder in field '{field}': {value!r}"
                )

    def test_user_query_ends_with_question_mark_or_period(self):
        """User queries should be real questions (end with ? or period)."""
        dataset = generate_dataset(n=20, seed=5)
        for sample in dataset:
            q = sample["user_query"].strip()
            assert q.endswith("?") or q.endswith("."), (
                f"Unexpected query format: {q!r}"
            )

    def test_required_fact_is_plausible_answer(self):
        """required_memory_fact should share content with ideal_response."""
        dataset = generate_dataset(n=20, seed=6)
        for sample in dataset:
            fact_words = set(sample["required_memory_fact"].lower().split())
            resp_words = set(sample["ideal_response"].lower().split())
            # They share the vast majority of words (same template)
            assert len(fact_words & resp_words) > 0


# ---------------------------------------------------------------------------
# Output file writing
# ---------------------------------------------------------------------------

class TestOutputPath:
    def test_writes_json_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "data", "train.json")
            generate_dataset(n=5, seed=10, output_path=path)
            assert os.path.isfile(path)

    def test_written_file_is_valid_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "out.json")
            generate_dataset(n=5, seed=11, output_path=path)
            with open(path) as fh:
                data = json.load(fh)
            assert isinstance(data, list)
            assert len(data) == 5

    def test_written_file_matches_returned_dataset(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "check.json")
            returned = generate_dataset(n=8, seed=12, output_path=path)
            loaded = load_dataset(path)
            assert returned == loaded

    def test_creates_parent_directories(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            deep_path = os.path.join(tmpdir, "a", "b", "c", "deep.json")
            generate_dataset(n=3, seed=13, output_path=deep_path)
            assert os.path.isfile(deep_path)


# ---------------------------------------------------------------------------
# load_dataset
# ---------------------------------------------------------------------------

class TestLoadDataset:
    def test_load_returns_list_of_dicts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "load_test.json")
            generate_dataset(n=4, seed=14, output_path=path)
            data = load_dataset(path)
            assert isinstance(data, list)
            assert len(data) == 4

    def test_load_file_not_found_raises(self):
        with pytest.raises(FileNotFoundError):
            load_dataset("/nonexistent/path/data.json")
