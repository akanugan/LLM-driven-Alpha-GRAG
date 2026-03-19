from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import networkx as nx

from .data_providers import GraphEdge, load_graph_relations


@dataclass(frozen=True)
class KGConfig:
    directed: bool = True


class KnowledgeGraphBuilder:
    def __init__(
        self,
        universe_tickers: list[str],
        ticker_to_sector: dict[str, str],
        graph_relations: list[GraphEdge],
    ):
        self.universe_tickers = [t.upper() for t in universe_tickers]
        self.ticker_to_sector = {k.upper(): v for k, v in ticker_to_sector.items()}
        self.graph_relations = graph_relations

    def build(self) -> nx.DiGraph:
        g = nx.DiGraph()

        sectors = sorted({self.ticker_to_sector.get(t, "Unknown") for t in self.universe_tickers})

        # Company nodes
        for t in self.universe_tickers:
            sector = self.ticker_to_sector.get(t, "Unknown")
            g.add_node(t, node_type="company", sector=sector)

        # Sector nodes
        for s in sectors:
            g.add_node(f"SECTOR:{s}", node_type="sector", sector=s)

        # Static edges
        for e in self.graph_relations:
            src = e.src
            dst = e.dst
            rel = e.relation_type
            if src not in g.nodes or dst not in g.nodes:
                # Ignore edges outside the universe
                continue

            if rel == "competitors":
                g.add_edge(src, dst, relation_type=rel)
                g.add_edge(dst, src, relation_type=rel)
            elif rel == "supplier_customer":
                g.add_edge(src, dst, relation_type=rel)
            else:
                # Keep extensibility for future edge types.
                g.add_edge(src, dst, relation_type=rel)

        # Sector membership edges
        for t in self.universe_tickers:
            sector = self.ticker_to_sector.get(t, "Unknown")
            sector_node = f"SECTOR:{sector}"
            # Company impacts its sector and sector informs companies in the same sector.
            g.add_edge(t, sector_node, relation_type="in_sector")
            g.add_edge(sector_node, t, relation_type="sector_impacts")

        return g

    def affected_company_nodes(self, entities: Iterable[str], graph: nx.DiGraph) -> list[str]:
        companies: list[str] = []
        for ent in entities:
            sym = ent.upper().strip()
            if sym in graph.nodes and graph.nodes[sym].get("node_type") == "company":
                companies.append(sym)
        return companies

    def subgraph_around(
        self, graph: nx.DiGraph, sources: list[str], radius: int = 2
    ) -> nx.DiGraph:
        # Build a directed neighborhood subgraph for visualization.
        nodes = set(sources)
        frontier = set(sources)
        for _ in range(radius):
            next_frontier: set[str] = set()
            for n in frontier:
                # Successors (directed)
                next_frontier.update(graph.successors(n))
                # Predecessors (helpful for competitor/supply visuals)
                next_frontier.update(graph.predecessors(n))
            nodes |= next_frontier
            frontier = next_frontier

        return graph.subgraph(nodes).copy()


def build_knowledge_graph(
    universe_tickers: list[str],
    ticker_to_sector: dict[str, str],
    graph_relations_path: str | Path,
) -> nx.DiGraph:
    rels = load_graph_relations(graph_relations_path)
    builder = KnowledgeGraphBuilder(
        universe_tickers=universe_tickers,
        ticker_to_sector=ticker_to_sector,
        graph_relations=rels,
    )
    return builder.build()

