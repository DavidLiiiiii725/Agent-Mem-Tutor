"""
Phase 4: Synthetic Dummy Data Generator
=========================================
Generates a JSON dataset of samples::

    {
        "user_query":            "What is the capital of France?",
        "required_memory_fact":  "The capital of France is Paris.",
        "ideal_response":        "The capital of France is Paris."
    }

The dataset tests the full MemE-RL pipeline end-to-end without requiring
real user data.  Samples are created by filling slot-based templates with
values sampled from curated entity pools.

Usage
-----
::

    from meme_rl.data_generator import generate_dataset

    dataset = generate_dataset(n=100, seed=42, output_path="data/train.json")
"""

from __future__ import annotations

import json
import re
import random
from pathlib import Path
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Template definitions
# ---------------------------------------------------------------------------

_TEMPLATES: List[Dict[str, str]] = [
    {
        "user_query": "What is the capital of {country}?",
        "required_memory_fact": "The capital of {country} is {capital}.",
        "ideal_response": "The capital of {country} is {capital}.",
    },
    {
        "user_query": "Who wrote {book}?",
        "required_memory_fact": "{book} was written by {author}.",
        "ideal_response": "{book} was written by {author}.",
    },
    {
        "user_query": "What year was {invention} invented?",
        "required_memory_fact": "{invention} was invented in {year}.",
        "ideal_response": "{invention} was invented in {year}.",
    },
    {
        "user_query": "What is {person}'s favorite {category}?",
        "required_memory_fact": "{person}'s favorite {category} is {preference}.",
        "ideal_response": "{person}'s favorite {category} is {preference}.",
    },
    {
        "user_query": "What is the boiling point of {substance}?",
        "required_memory_fact": "The boiling point of {substance} is {temperature}.",
        "ideal_response": "The boiling point of {substance} is {temperature}.",
    },
    {
        "user_query": "What programming language was {software} written in?",
        "required_memory_fact": "{software} was written in {language}.",
        "ideal_response": "{software} was written in {language}.",
    },
    {
        "user_query": "What is the population of {city}?",
        "required_memory_fact": "The population of {city} is approximately {population}.",
        "ideal_response": "The population of {city} is approximately {population}.",
    },
]

# ---------------------------------------------------------------------------
# Entity pools (aligned by index for template slots that must co-occur)
# ---------------------------------------------------------------------------

_FILL_POOLS: Dict[str, List[str]] = {
    "country": ["France", "Germany", "Japan", "Brazil", "Australia",
                "Canada", "India", "South Korea", "Mexico", "Egypt"],
    "capital": ["Paris", "Berlin", "Tokyo", "Brasília", "Canberra",
                "Ottawa", "New Delhi", "Seoul", "Mexico City", "Cairo"],
    "book":    ["Hamlet", "1984", "Dune", "The Alchemist", "Sapiens",
                "Crime and Punishment", "The Great Gatsby", "To Kill a Mockingbird",
                "Pride and Prejudice", "Don Quixote"],
    "author":  ["Shakespeare", "Orwell", "Herbert", "Coelho", "Harari",
                "Dostoevsky", "Fitzgerald", "Lee", "Austen", "Cervantes"],
    "invention": ["the telephone", "the lightbulb", "penicillin",
                  "the printing press", "the steam engine",
                  "the aeroplane", "the transistor", "the internet",
                  "the X-ray", "the automobile"],
    "year":    ["1876", "1879", "1928", "1440", "1769",
                "1903", "1947", "1991", "1895", "1885"],
    "person":  ["Alice", "Bob", "Charlie", "Diana", "Eve",
                "Frank", "Grace", "Hank", "Iris", "Jack"],
    "category": ["color", "food", "sport", "book", "music",
                 "animal", "season", "movie", "city", "language"],
    "preference": ["blue", "pizza", "tennis", "Hamlet", "jazz",
                   "dolphin", "autumn", "Inception", "Tokyo", "Python"],
    "substance":   ["water", "ethanol", "mercury", "nitrogen", "acetone",
                    "chloroform", "sulfuric acid", "benzene", "methane", "helium"],
    "temperature": ["100°C", "78.4°C", "356.7°C", "-195.8°C", "56.1°C",
                    "61.2°C", "337°C", "80.1°C", "-161.5°C", "-268.9°C"],
    "software":  ["Linux", "Python", "Git", "PostgreSQL", "Redis",
                  "TensorFlow", "React", "Rust", "SQLite", "NumPy"],
    "language":  ["C", "C", "C", "C", "C",
                  "C++", "JavaScript", "Rust", "C", "C"],
    "city":       ["Tokyo", "Delhi", "Shanghai", "São Paulo", "Mexico City",
                   "Cairo", "Mumbai", "Beijing", "Osaka", "Karachi"],
    "population": ["13.96 million", "32.9 million", "24.87 million",
                   "12.33 million", "9.21 million",
                   "21.32 million", "20.67 million", "21.54 million",
                   "2.69 million", "16.09 million"],
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _extract_placeholders(template: Dict[str, str]) -> List[str]:
    """Return all ``{placeholder}`` names appearing in *template*."""
    placeholders: set = set()
    for text in template.values():
        placeholders.update(re.findall(r"\{(\w+)\}", text))
    return sorted(placeholders)


def _fill_template(
    template: Dict[str, str], rng: random.Random
) -> Dict[str, str]:
    """Fill *template* by sampling a value for each placeholder.

    For each placeholder a value is drawn uniformly from
    ``_FILL_POOLS[placeholder]``.  Placeholders not found in the pools
    are left as-is (fallback).
    """
    placeholders = _extract_placeholders(template)
    values: Dict[str, str] = {}
    for ph in placeholders:
        pool = _FILL_POOLS.get(ph)
        values[ph] = rng.choice(pool) if pool else ph
    return {k: v.format(**values) for k, v in template.items()}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_dataset(
    n: int = 100,
    seed: int = 42,
    output_path: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Generate a synthetic MemE-RL training dataset.

    Each sample is a dict with three keys:

    * ``user_query``           – the question the agent must answer.
    * ``required_memory_fact`` – the critical fact that must be retrieved.
    * ``ideal_response``       – the expected answer (used for R_task scoring).

    Parameters
    ----------
    n:
        Number of samples to generate (default ``100``).
    seed:
        Random seed for reproducibility (default ``42``).
    output_path:
        If provided, the dataset is written as a JSON file to this path.
        Parent directories are created automatically.

    Returns
    -------
    list of dict
        The generated dataset.

    Examples
    --------
    >>> from meme_rl.data_generator import generate_dataset
    >>> data = generate_dataset(n=5, seed=0)
    >>> list(data[0].keys())
    ['user_query', 'required_memory_fact', 'ideal_response']
    """
    rng = random.Random(seed)
    dataset: List[Dict[str, str]] = []

    for _ in range(n):
        template = rng.choice(_TEMPLATES)
        sample = _fill_template(template, rng)
        dataset.append(sample)

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(dataset, fh, indent=2, ensure_ascii=False)

    return dataset


def load_dataset(path: str) -> List[Dict[str, str]]:
    """Load a previously saved dataset from a JSON file.

    Parameters
    ----------
    path:
        Path to a JSON file produced by :func:`generate_dataset`.

    Returns
    -------
    list of dict
        The loaded dataset.
    """
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)
