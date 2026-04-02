"""
Episodic Memory — stores and retrieves past experiences.

Implements a time-indexed memory of past reasoning episodes
with similarity-based retrieval.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np

from neurosymbol.neural.encoder import ConceptEncoder
from neurosymbol.neural.embedding import EmbeddingSpace


@dataclass
class Episode:
    """A single episode in episodic memory."""

    episode_id: str
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    context: dict[str, Any] = field(default_factory=dict)
    outcome: str = ""
    reward: float = 0.0
    tags: list[str] = field(default_factory=list)
    embedding: np.ndarray | None = None


class EpisodicMemory:
    """Time-indexed memory of past reasoning experiences.

    Stores episodes with their context, outcome, and learned
    lessons. Supports similarity-based retrieval for experience
    reuse and few-shot reasoning.
    """

    def __init__(
        self, encoder: ConceptEncoder | None = None, max_episodes: int = 10000
    ):
        self.encoder = encoder or ConceptEncoder()
        self.embeddings = EmbeddingSpace(dimension=self.encoder.dimension)
        self._episodes: list[Episode] = []
        self._max_episodes = max_episodes
        self._id_counter = 0

    def store(
        self,
        content: str,
        context: dict[str, Any] | None = None,
        outcome: str = "",
        reward: float = 0.0,
        tags: list[str] | None = None,
    ) -> str:
        """Store a new episode."""
        self._id_counter += 1
        episode_id = f"ep_{self._id_counter:06d}"

        vec = self.encoder.encode_token(content)
        metadata = {
            "outcome": outcome,
            "reward": reward,
            "tags": ",".join(tags) if tags else "",
        }
        self.embeddings.add(episode_id, vec, metadata)

        episode = Episode(
            episode_id=episode_id,
            content=content,
            context=context or {},
            outcome=outcome,
            reward=reward,
            tags=tags or [],
            embedding=vec,
        )

        self._episodes.append(episode)

        if len(self._episodes) > self._max_episodes:
            oldest = self._episodes.pop(0)
            self.embeddings.remove(oldest.episode_id)

        return episode_id

    def recall(
        self,
        query: str,
        top_k: int = 5,
        min_reward: float = -float("inf"),
        tags: list[str] | None = None,
    ) -> list[Episode]:
        """Retrieve episodes similar to a query."""
        query_vec = self.encoder.encode_token(query)
        results = self.embeddings.search(query_vec, top_k=top_k * 3)

        episodes = []
        for ep_id, score, meta in results:
            episode = self._get_episode(ep_id)
            if episode is None:
                continue
            if episode.reward < min_reward:
                continue
            if tags and not any(t in episode.tags for t in tags):
                continue
            episodes.append(episode)

        episodes.sort(key=lambda e: e.reward, reverse=True)
        return episodes[:top_k]

    def recall_recent(self, n: int = 10) -> list[Episode]:
        return list(self._episodes[-n:])

    def recall_by_tag(self, tag: str, top_k: int = 10) -> list[Episode]:
        tagged = [e for e in self._episodes if tag in e.tags]
        tagged.sort(key=lambda e: e.reward, reverse=True)
        return tagged[:top_k]

    def get_best_episodes(self, n: int = 10) -> list[Episode]:
        sorted_eps = sorted(self._episodes, key=lambda e: e.reward, reverse=True)
        return sorted_eps[:n]

    def get_worst_episodes(self, n: int = 10) -> list[Episode]:
        sorted_eps = sorted(self._episodes, key=lambda e: e.reward)
        return sorted_eps[:n]

    def lesson_learned(self, query: str) -> str:
        """Retrieve the best lesson learned for a similar past experience."""
        best = self.recall(query, top_k=1, min_reward=0.0)
        if best:
            return best[0].outcome
        return ""

    def stats(self) -> dict[str, Any]:
        if not self._episodes:
            return {"count": 0, "avg_reward": 0.0}
        rewards = [e.reward for e in self._episodes]
        return {
            "count": len(self._episodes),
            "avg_reward": float(np.mean(rewards)),
            "best_reward": float(np.max(rewards)),
            "worst_reward": float(np.min(rewards)),
            "tags": len(set(t for e in self._episodes for t in e.tags)),
        }

    def clear(self) -> None:
        self._episodes.clear()
        self.embeddings = EmbeddingSpace(dimension=self.encoder.dimension)
        self._id_counter = 0

    def _get_episode(self, episode_id: str) -> Episode | None:
        for ep in self._episodes:
            if ep.episode_id == episode_id:
                return ep
        return None
