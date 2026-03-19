from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd


def plot_equity_curve(equity_curve: pd.Series, out_path: str | Path) -> None:
    out_path = Path(out_path)
    plt.figure(figsize=(10, 4))
    plt.plot(equity_curve.index, equity_curve.values, linewidth=2)
    plt.title("Equity Curve")
    plt.xlabel("Date")
    plt.ylabel("Equity")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_ic_series(ic_series: pd.Series, out_path: str | Path) -> None:
    out_path = Path(out_path)
    plt.figure(figsize=(10, 4))
    plt.plot(ic_series.index, ic_series.values, linewidth=1.5)
    plt.axhline(0.0, color="black", linewidth=1)
    plt.title("Information Coefficient (IC) Over Time")
    plt.xlabel("Date")
    plt.ylabel("IC (Spearman)")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_signal_distribution(alpha_matrix: pd.DataFrame, out_path: str | Path) -> None:
    out_path = Path(out_path)
    values = alpha_matrix.values.flatten()
    values = values[np.isfinite(values)]
    plt.figure(figsize=(8, 4))
    plt.hist(values, bins=40, alpha=0.85)
    plt.title("Signal Distribution (alpha values)")
    plt.xlabel("Alpha")
    plt.ylabel("Count")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_graph_subgraph(graph: nx.DiGraph, sources: list[str], out_path: str | Path) -> None:
    out_path = Path(out_path)
    sub_nodes = set(sources)
    # Include 2-hop neighborhood for readability.
    frontier = set(sources)
    for _ in range(2):
        next_frontier: set[str] = set()
        for n in frontier:
            next_frontier.update(graph.successors(n))
            next_frontier.update(graph.predecessors(n))
        sub_nodes |= next_frontier
        frontier = next_frontier

    sub = graph.subgraph(sub_nodes).copy()
    plt.figure(figsize=(10, 8))
    # Spring layout for stable-ish visualization on small graphs.
    pos = nx.spring_layout(sub, seed=42, k=0.9)
    colors = []
    for n in sub.nodes:
        typ = sub.nodes[n].get("node_type", "")
        colors.append("#4C78A8" if typ == "company" else "#F58518")

    nx.draw_networkx_edges(sub, pos, arrows=True, arrowstyle="-|>", width=1.2, alpha=0.35)
    nx.draw_networkx_nodes(sub, pos, node_color=colors, node_size=750, linewidths=0.8, edgecolors="black")
    nx.draw_networkx_labels(sub, pos, font_size=8)
    plt.title("Knowledge Graph Neighborhood (2 hops)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def save_case_studies(case_studies: list[dict[str, Any]], out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.write_text(json.dumps(case_studies, ensure_ascii=True, indent=2), encoding="utf-8")

