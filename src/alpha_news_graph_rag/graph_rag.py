from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import networkx as nx


@dataclass(frozen=True)
class GraphRagConfig:
    max_hops: int = 2
    decay: float = 0.7
    lambda_neighbor: float = 0.5


class GraphRAGPropagator:
    def __init__(self, cfg: GraphRagConfig):
        if cfg.max_hops < 0:
            raise ValueError("max_hops must be >= 0")
        if cfg.decay <= 0 or cfg.decay > 1:
            # Keep it bounded for stable propagation.
            raise ValueError("decay should be in (0, 1]")
        if cfg.lambda_neighbor < 0:
            raise ValueError("lambda_neighbor must be >= 0")
        self.cfg = cfg

    def _allowed_edge_types(self, event_type: str) -> set[str] | None:
        # Restrict propagation for certain event families when possible.
        et = (event_type or "unknown").lower().strip()
        if et in {"supply_chain", "supply_disruption"}:
            return {"supplier_customer", "competitors", "in_sector", "sector_impacts"}
        if et in {"earnings", "guidance", "merger", "lawsuit", "product", "macro"}:
            return {"competitors", "in_sector", "sector_impacts"}
        return None  # Allow all

    def propagate_event(
        self,
        graph: nx.DiGraph,
        source_entities: Iterable[str],
        base_signal: float,
        event_type: str,
    ) -> dict[str, float]:
        """
        Multi-hop directed propagation with decay and neighbor scaling.
        Returns scores for company nodes only.
        """
        sources = [s for s in source_entities if s in graph.nodes and graph.nodes[s].get("node_type") == "company"]
        if not sources:
            return {}

        allowed = self._allowed_edge_types(event_type)
        max_hops = self.cfg.max_hops

        results: dict[str, float] = {}
        frontier: dict[str, float] = {}
        for s in sources:
            frontier[s] = frontier.get(s, 0.0) + float(base_signal)
            results[s] = results.get(s, 0.0) + float(base_signal)

        # BFS-like expansion by hop distance.
        for _hop in range(1, max_hops + 1):
            next_frontier: dict[str, float] = {}
            for node, node_score in frontier.items():
                for nbr in graph.successors(node):
                    edge_data = graph.get_edge_data(node, nbr) or {}
                    rel = str(edge_data.get("relation_type", "")).strip()
                    if allowed is not None and rel not in allowed:
                        continue
                    if not graph.nodes[nbr].get("node_type") == "company" and graph.nodes[nbr].get("node_type") != "sector":
                        # Defensive: skip unknown node types.
                        continue
                    step_score = node_score * self.cfg.lambda_neighbor * self.cfg.decay
                    # Accumulate even if nbr is a sector node; results only returned for companies.
                    next_frontier[nbr] = next_frontier.get(nbr, 0.0) + step_score
                    if graph.nodes[nbr].get("node_type") == "company":
                        results[nbr] = results.get(nbr, 0.0) + step_score
            frontier = next_frontier
            if not frontier:
                break

        return results

