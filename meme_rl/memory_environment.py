"""
Phase 1: Memory Environment Definition
=======================================
Implements the Long-Term Memory (LTM) vector database with dynamic
access weights (the "Mistake Book" re-weighting surface).

Each memory entry is stored as the tuple::

    (embedding: Tensor, text_content: str, access_weight: float)

Retrieval uses a weighted cosine-similarity score::

    FinalScore(query, m) = cosine_similarity(query, m) * m.access_weight

Supported tool-call tokens (parsed from generated text):
    [SEARCH(query)]   – retrieve top-k memories
    [ADD(fact)]       – insert a new memory
    [DELETE(id)]      – remove a memory by integer id
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class MemoryEntry:
    """A single record in the LTM vector database.

    Attributes
    ----------
    id:
        Monotonically increasing integer identifier.
    embedding:
        Unit-normed float tensor of shape ``(embedding_dim,)``.
    text_content:
        The raw text stored in this memory slot.
    access_weight:
        Retrieval weight initialised at ``1.0``; increases when the
        Mistake Book update fires for this entry.
    """

    id: int
    embedding: torch.Tensor
    text_content: str
    access_weight: float = 1.0


# ---------------------------------------------------------------------------
# Core environment
# ---------------------------------------------------------------------------


class MemoryEnvironment:
    """Long-Term Memory environment backed by pure PyTorch tensors.

    Parameters
    ----------
    embedding_dim:
        Dimensionality of the embedding vectors.
    embed_fn:
        A callable ``(text: str) -> Tensor`` that returns a raw
        (possibly non-unit) embedding.  If ``None``, a hash-based
        random projection is used (deterministic per text, suitable
        for testing).
    alpha:
        Mistake Book learning rate – step size for the weight update
        ``w += alpha * P_forget``.
    """

    _SEARCH_RE = re.compile(r"\[SEARCH\((.+?)\)\]")
    _ADD_RE = re.compile(r"\[ADD\((.+?)\)\]")
    _DELETE_RE = re.compile(r"\[DELETE\((\d+)\)\]")

    def __init__(
        self,
        embedding_dim: int = 768,
        embed_fn: Optional[Callable[[str], torch.Tensor]] = None,
        alpha: float = 0.5,
    ) -> None:
        self.embedding_dim = embedding_dim
        self.alpha = alpha
        self._embed_fn: Callable[[str], torch.Tensor] = embed_fn or self._default_embed

        self._entries: List[MemoryEntry] = []
        self._next_id: int = 0

        # Short-Term Memory: ids of entries present in the active context
        self.stm_ids: List[int] = []

    # ------------------------------------------------------------------
    # Embedding helpers
    # ------------------------------------------------------------------

    def _default_embed(self, text: str) -> torch.Tensor:
        """Deterministic hash-based random-projection embedding.

        Uses ``torch.manual_seed(hash(text))`` to produce a repeatable
        vector for each unique text string – convenient for unit tests
        without a real encoder.
        """
        generator = torch.Generator()
        generator.manual_seed(abs(hash(text)) % (2**31))
        vec = torch.randn(self.embedding_dim, generator=generator)
        return vec

    def embed(self, text: str) -> torch.Tensor:
        """Embed *text* and return a unit-normed vector of shape ``(embedding_dim,)``."""
        vec = self._embed_fn(text)
        return F.normalize(vec.float(), dim=0)

    # ------------------------------------------------------------------
    # CRUD operations
    # ------------------------------------------------------------------

    def add(self, text: str) -> int:
        """Insert a new memory entry and return its assigned id.

        Corresponds to the ``[ADD(fact)]`` tool-call action.
        """
        embedding = self.embed(text)
        entry = MemoryEntry(id=self._next_id, embedding=embedding, text_content=text)
        self._entries.append(entry)
        self._next_id += 1
        return entry.id

    def delete(self, memory_id: int) -> bool:
        """Remove the entry with the given id.

        Corresponds to the ``[DELETE(id)]`` tool-call action.

        Returns
        -------
        bool
            ``True`` if the entry existed and was deleted, ``False`` otherwise.
        """
        for idx, entry in enumerate(self._entries):
            if entry.id == memory_id:
                self._entries.pop(idx)
                if memory_id in self.stm_ids:
                    self.stm_ids.remove(memory_id)
                return True
        return False

    def search(
        self, query: str, top_k: int = 5
    ) -> List[Tuple[float, MemoryEntry]]:
        """Retrieve the top-*k* memories by weighted cosine similarity.

        The retrieval score is::

            FinalScore(q, m) = cosine_similarity(q, m) * m.access_weight

        Corresponds to the ``[SEARCH(query)]`` tool-call action.

        Side-effect
        -----------
        Updates ``self.stm_ids`` to the ids of the returned entries,
        simulating the "loading into Short-Term Memory" operation.

        Returns
        -------
        list of (score, MemoryEntry)
            Sorted in descending order of ``FinalScore``.
        """
        if not self._entries:
            return []

        query_vec = self.embed(query)
        scored: List[Tuple[float, MemoryEntry]] = []

        for entry in self._entries:
            cos_sim = float(
                F.cosine_similarity(
                    query_vec.unsqueeze(0), entry.embedding.unsqueeze(0)
                ).item()
            )
            weighted_score = cos_sim * entry.access_weight
            scored.append((weighted_score, entry))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = scored[:top_k]

        # Promote retrieved entries into the Short-Term Memory context
        self.stm_ids = [entry.id for _, entry in results]
        return results

    # ------------------------------------------------------------------
    # Mistake Book: dynamic re-weighting
    # ------------------------------------------------------------------

    def update_weight(self, memory_id: int, p_forget: float) -> None:
        """Apply the Mistake Book weight update for a forgetting event.

        .. math::

            w_{m^*}^{(t+1)} = w_{m^*}^{(t)} + \\alpha \\cdot P_{\\text{forget}}

        Parameters
        ----------
        memory_id:
            The id of the missed critical memory :math:`m^*`.
        p_forget:
            The forgetting penalty value (:math:`0` or :math:`1`).
        """
        for entry in self._entries:
            if entry.id == memory_id:
                entry.access_weight += self.alpha * p_forget
                return

    # ------------------------------------------------------------------
    # Action parser
    # ------------------------------------------------------------------

    def execute_action(
        self, text: str, top_k: int = 5
    ) -> Dict[str, list]:
        """Parse tool-call tokens from *text* and execute them.

        Recognised tokens::

            [SEARCH(query)]   -> calls self.search(query, top_k)
            [ADD(fact)]       -> calls self.add(fact)
            [DELETE(id)]      -> calls self.delete(id)

        Parameters
        ----------
        text:
            The raw text generated by the policy (may contain multiple
            tool-call tokens alongside natural language).
        top_k:
            Number of results to return per ``SEARCH`` action.

        Returns
        -------
        dict with keys:
            - ``search_results``: list of ``(score, MemoryEntry)`` tuples
            - ``added_ids``:      list of integer ids created by ADD calls
            - ``deleted_ids``:    list of integer ids removed by DELETE calls
        """
        out: Dict[str, list] = {
            "search_results": [],
            "added_ids": [],
            "deleted_ids": [],
        }

        for m in self._SEARCH_RE.finditer(text):
            query = m.group(1).strip()
            out["search_results"].extend(self.search(query, top_k=top_k))

        for m in self._ADD_RE.finditer(text):
            fact = m.group(1).strip()
            new_id = self.add(fact)
            out["added_ids"].append(new_id)

        for m in self._DELETE_RE.finditer(text):
            mem_id = int(m.group(1))
            if self.delete(mem_id):
                out["deleted_ids"].append(mem_id)

        return out

    # ------------------------------------------------------------------
    # Utility accessors
    # ------------------------------------------------------------------

    def get_entry(self, memory_id: int) -> Optional[MemoryEntry]:
        """Return the entry with *memory_id*, or ``None`` if not found."""
        for entry in self._entries:
            if entry.id == memory_id:
                return entry
        return None

    def stm_contains(self, memory_id: int) -> bool:
        """Return ``True`` if *memory_id* is currently in Short-Term Memory."""
        return memory_id in self.stm_ids

    def clear(self) -> None:
        """Reset the environment, removing all entries and clearing the STM."""
        self._entries.clear()
        self.stm_ids.clear()
        self._next_id = 0

    def __len__(self) -> int:
        return len(self._entries)

    def __repr__(self) -> str:
        return (
            f"MemoryEnvironment(entries={len(self._entries)}, "
            f"embedding_dim={self.embedding_dim}, alpha={self.alpha})"
        )
