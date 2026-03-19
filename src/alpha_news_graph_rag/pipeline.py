from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd

from .alpha_engine import AlphaEngineConfig, AlphaSignalEngine
from .backtest.backtester import BacktestConfig, Backtester
from .config import AppConfig
from .data_providers import (
    fetch_yfinance_ohlc,
    fetch_gdelt_articles,
    fetch_newsapi_articles,
    generate_synthetic_ohlc,
    load_graph_relations,
    load_ticker_sectors,
    load_universe_tickers,
    read_sample_news_jsonl,
)
from .graph_rag import GraphRagConfig, GraphRAGPropagator
from .knowledge_graph import KnowledgeGraphBuilder
from .llm_extraction import LLMExtractor
from .schemas import ExtractedEvent, NewsArticle
from .visualization import (
    plot_equity_curve,
    plot_graph_subgraph,
    plot_ic_series,
    plot_signal_distribution,
    save_case_studies,
)


def _safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _event_importance(ev: ExtractedEvent, event_type_weights: dict[str, float]) -> float:
    et = (ev.event_type or "unknown").lower().strip()
    w = float(event_type_weights.get(et, event_type_weights.get("unknown", 0.5)))
    return abs(float(ev.sentiment) * float(ev.confidence) * w)


def run_pipeline(config_path: str) -> dict[str, Any]:
    cfg = AppConfig.from_path(config_path)
    out_dir = Path(cfg.output_dir)
    _safe_mkdir(out_dir)
    (out_dir / "cache").mkdir(parents=True, exist_ok=True)

    # Universe and graph inputs
    universe_tickers = load_universe_tickers(cfg.universe_path)
    ticker_to_sector = load_ticker_sectors(cfg.tickers_sector_path)

    # Ingestion
    if cfg.data_mode == "sample":
        articles: list[NewsArticle] = read_sample_news_jsonl(cfg.sample_news_path, universe_tickers)
    elif cfg.data_mode == "newsapi":
        api_key = os.environ.get("NEWSAPI_API_KEY", "") or str(cfg.newsapi.get("api_key", ""))
        if not api_key:
            raise RuntimeError("NEWSAPI_API_KEY is not set; provide it in environment or config.data.newsapi.api_key")
        from_date = str(cfg.newsapi.get("from_date", cfg.price_start))
        to_date = str(cfg.newsapi.get("to_date", cfg.price_end))
        query = str(cfg.newsapi.get("query", "stock market"))
        page_size = int(cfg.newsapi.get("page_size", 100))
        max_articles = cfg.newsapi.get("max_articles", None)
        articles = fetch_newsapi_articles(
            api_key=api_key,
            query=query,
            from_date=from_date,
            to_date=to_date,
            page_size=page_size,
            universe=universe_tickers,
            max_articles=int(max_articles) if max_articles is not None else None,
        )
    elif cfg.data_mode == "gdelt":
        from_date = str(cfg.gdelt.get("from_date", cfg.price_start))
        to_date = str(cfg.gdelt.get("to_date", cfg.price_end))
        # If query isn't specified, seed it with universe tickers so the text contains ticker strings.
        # This is a best-effort way to keep the heuristic entity extraction aligned.
        query = str(cfg.gdelt.get("query", " OR ".join(str(t) for t in universe_tickers[:80])))
        # GDELT requires OR'd terms to be wrapped in parentheses.
        if " OR " in query and not (query.strip().startswith("(") and query.strip().endswith(")")):
            query = f"({query})"
        max_records = int(cfg.gdelt.get("max_records", 200))
        max_articles = cfg.gdelt.get("max_articles", None)
        articles = fetch_gdelt_articles(
            query=query,
            from_date=from_date,
            to_date=to_date,
            universe=universe_tickers,
            max_records=max_records,
            max_articles=int(max_articles) if max_articles is not None else None,
        )
    else:
        raise ValueError(f"Unsupported data.mode in this scaffold: {cfg.data_mode}")

    # LLM Extraction (offline heuristic by default)
    extractor = LLMExtractor(cfg=cfg, universe_tickers=universe_tickers, cache_dir=out_dir / "cache")
    extraction = extractor.extract_events(articles)

    events = extraction.events
    events_path = out_dir / "events_extracted.json"
    events_path.write_text(json.dumps([e.model_dump() for e in events], ensure_ascii=True, indent=2), encoding="utf-8")

    # Knowledge Graph
    graph_relations = load_graph_relations(cfg.graph_relations_path)
    kg_builder = KnowledgeGraphBuilder(universe_tickers=universe_tickers, ticker_to_sector=ticker_to_sector, graph_relations=graph_relations)
    graph = kg_builder.build()
    # Persist graph edges for reproducibility
    nx_path = out_dir / "knowledge_graph_edges.csv"
    pd.DataFrame(
        [
            {"src": u, "dst": v, **(d or {})}
            for u, v, d in graph.edges(data=True)
        ]
    ).to_csv(nx_path, index=False)

    # Graph RAG
    rag_cfg = GraphRagConfig(
        max_hops=cfg.graph_rag_max_hops,
        decay=cfg.graph_rag_decay,
        lambda_neighbor=cfg.graph_rag_lambda_neighbor,
    )
    propagator = GraphRAGPropagator(rag_cfg)

    alpha_cfg = AlphaEngineConfig(
        w1_sentiment=cfg.alpha_w1,
        w2_graph_propagation=cfg.alpha_w2,
        w3_event_weight=cfg.alpha_w3,
        tau_days=cfg.alpha_tau_days,
        event_type_weights=cfg.event_type_weights,
        aggregation_eps=float(cfg.raw["alpha"].get("aggregation", {}).get("eps", 1e-9)),
    )
    alpha_engine = AlphaSignalEngine(alpha_cfg, propagator=propagator)

    # Prices
    tickers = universe_tickers
    if cfg.price_mode == "synthetic":
        prices = generate_synthetic_ohlc(
            tickers=tickers,
            price_start=cfg.price_start,
            price_end=cfg.price_end,
            seed=cfg.seed,
        )
    elif cfg.price_mode == "yfinance":
        prices = fetch_yfinance_ohlc(tickers=tickers, price_start=cfg.price_start, price_end=cfg.price_end)
    else:
        raise ValueError(f"Unsupported data.price_mode in this scaffold: {cfg.price_mode}")

    backtest_cfg = BacktestConfig(
        top_frac=cfg.top_frac,
        bottom_frac=cfg.bottom_frac,
        execution_delay_days=cfg.execution_delay_days,
        holding_period_days=cfg.holding_period_days,
        rebalance_frequency=cfg.rebalance_frequency,
        allow_short=cfg.allow_short,
        risk_free_rate_annual=cfg.risk_free_rate_annual,
    )
    backtester = Backtester(backtest_cfg, alpha_engine=alpha_engine)

    bt_result = backtester.run(
        events=events,
        graph=graph,
        tickers=tickers,
        prices=prices,
        out_dir=out_dir,
    )

    # Save alpha matrix for analysis
    alpha_matrix = bt_result["alpha_matrix"]
    alpha_path = out_dir / "alpha_matrix.csv"
    alpha_matrix.to_csv(alpha_path)

    # Plots
    plot_equity_curve(bt_result["equity_curve"], out_dir / "equity_curve.png")
    plot_ic_series(bt_result["ic_over_time"], out_dir / "ic_over_time.png")

    # Signal distribution: alpha cross-sectional distribution (stacked)
    plot_signal_distribution(alpha_matrix, out_dir / "signal_distribution.png")

    aligned_events: list[ExtractedEvent] = bt_result["events_aligned"]
    # Case studies: top 3 events by importance
    top_events = sorted(aligned_events, key=lambda ev: _event_importance(ev, cfg.event_type_weights), reverse=True)[:3]
    case_studies: list[dict[str, Any]] = []
    for ev in top_events:
        base_signal = float(ev.sentiment) * float(ev.confidence)
        et_w = float(cfg.event_type_weights.get((ev.event_type or "unknown").lower().strip(), cfg.event_type_weights.get("unknown", 0.5)))
        prop_scores = propagator.propagate_event(graph, ev.entities, base_signal=base_signal, event_type=ev.event_type)
        affected_sorted = sorted(prop_scores.items(), key=lambda kv: abs(kv[1]), reverse=True)[:8]
        case_studies.append(
            {
                "article_id": ev.article_id,
                "timestamp_utc": ev.publication_dt_utc,
                "event_type": ev.event_type,
                "sentiment": ev.sentiment,
                "confidence": ev.confidence,
                "entities": ev.entities,
                "event_type_weight": et_w,
                "direct_entities": [x for x in ev.entities if x in tickers],
                "propagated_impacts_top": [{"ticker": t, "graph_score": s} for t, s in affected_sorted],
                "trade_day": ev.trade_day,
            }
        )

    save_case_studies(case_studies, out_dir / "case_studies.json")

    # Graph visualization for highest-importance event
    if top_events:
        ev0 = top_events[0]
        sources = [s for s in ev0.entities if s in graph.nodes and graph.nodes[s].get("node_type") == "company"]
        if sources:
            plot_graph_subgraph(graph, sources, out_dir / "knowledge_graph_neighborhood.png")

    return {"out_dir": str(out_dir), "metrics": bt_result["metrics"]}

