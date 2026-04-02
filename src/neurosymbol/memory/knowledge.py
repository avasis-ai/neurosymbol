"""
Knowledge Graph — persistent graph-based knowledge storage.

Stores entities and relations as a directed graph with
support for queries, traversal, and inference.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator

import networkx as nx

from neurosymbol.neural.encoder import ConceptEncoder
from neurosymbol.neural.embedding import EmbeddingSpace


@dataclass
class Entity:
    name: str
    entity_type: str = "concept"
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class Relation:
    subject: str
    predicate: str
    obj: str
    weight: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


class KnowledgeGraph:
    """Graph-based knowledge storage with neural embedding support.

    Stores entities as nodes and relations as directed edges.
    Supports graph traversal, shortest path, and similarity search.
    """

    def __init__(self, encoder: ConceptEncoder | None = None):
        self.graph = nx.DiGraph()
        self.encoder = encoder or ConceptEncoder()
        self.embeddings = EmbeddingSpace(dimension=self.encoder.dimension)
        self._entities: dict[str, Entity] = {}

    def add_entity(self, entity: Entity) -> None:
        self._entities[entity.name] = entity
        self.graph.add_node(
            entity.name,
            type=entity.entity_type,
            **entity.properties,
        )
        vec = self.encoder.encode_token(entity.name)
        self.embeddings.add(entity.name, vec, {"type": entity.entity_type})

    def add_relation(self, relation: Relation) -> None:
        if relation.subject not in self.graph:
            self.add_entity(Entity(relation.subject))
        if relation.obj not in self.graph:
            self.add_entity(Entity(relation.obj))

        self.graph.add_edge(
            relation.subject,
            relation.obj,
            predicate=relation.predicate,
            weight=relation.weight,
            **relation.metadata,
        )

    def add_triple(
        self, subject: str, predicate: str, obj: str, weight: float = 1.0
    ) -> None:
        self.add_relation(Relation(subject, predicate, obj, weight=weight))

    def query_relations(
        self,
        subject: str | None = None,
        predicate: str | None = None,
        obj: str | None = None,
    ) -> list[Relation]:
        results = []
        for u, v, data in self.graph.edges(data=True):
            if subject and u != subject:
                continue
            if predicate and data.get("predicate") != predicate:
                continue
            if obj and v != obj:
                continue
            results.append(
                Relation(
                    subject=u,
                    predicate=data.get("predicate", ""),
                    obj=v,
                    weight=data.get("weight", 1.0),
                    metadata={
                        k: v
                        for k, v in data.items()
                        if k not in ("predicate", "weight")
                    },
                )
            )
        return results

    def get_neighbors(self, entity: str, direction: str = "both") -> list[str]:
        if direction == "out":
            return list(self.graph.successors(entity))
        elif direction == "in":
            return list(self.graph.predecessors(entity))
        return list(self.graph.successors(entity)) + list(
            self.graph.predecessors(entity)
        )

    def shortest_path(self, source: str, target: str) -> list[str] | None:
        try:
            path = nx.shortest_path(self.graph, source, target)
            return path
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None

    def find_similar(self, entity: str, top_k: int = 5) -> list[tuple[str, float]]:
        vec = self.embeddings.get(entity)
        if vec is None:
            return []
        return self.embeddings.search(vec, top_k=top_k)

    def traverse(self, start: str, max_depth: int = 3) -> dict[str, Any]:
        """BFS traversal from a starting entity."""
        visited = {start}
        queue = [(start, 0)]
        result = {"entity": start, "relations": [], "children": []}

        for node, depth in queue:
            if depth >= max_depth:
                continue
            for neighbor in self.graph.successors(node):
                if neighbor not in visited:
                    visited.add(neighbor)
                    edge_data = self.graph.edges[node, neighbor]
                    child = {
                        "entity": neighbor,
                        "predicate": edge_data.get("predicate", ""),
                        "children": [],
                    }
                    result["children"].append(child)
                    queue.append((neighbor, depth + 1))

        return result

    def entities(self) -> list[str]:
        return list(self.graph.nodes())

    def relations(self) -> list[Relation]:
        return self.query_relations()

    def entity_count(self) -> int:
        return self.graph.number_of_nodes()

    def relation_count(self) -> int:
        return self.graph.number_of_edges()

    def to_triples(self) -> list[tuple[str, str, str]]:
        return [
            (u, data.get("predicate", ""), v)
            for u, v, data in self.graph.edges(data=True)
        ]

    def stats(self) -> dict[str, Any]:
        return {
            "entities": self.entity_count(),
            "relations": self.relation_count(),
            "avg_degree": float(np.mean([d for _, d in self.graph.degree()]))
            if self.graph.nodes()
            else 0,
            "components": nx.number_weakly_connected_components(self.graph),
            "embeddings": len(self.embeddings),
        }
