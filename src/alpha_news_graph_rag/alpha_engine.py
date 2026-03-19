from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import networkx as nx
import numpy as np
import pandas as pd

from .graph_rag import GraphRAGPropagator
from .schemas import AlphaSignal, ExtractedEvent


@dataclass(frozen=True)
class AlphaEngineConfig:
    w1_sentiment: float
    w2_graph_propagation: float
    w3_event_weight: float
    tau_days: float
    event_type_weights: dict[str, float]
    aggregation_eps: float = 1e-9


class AlphaSignalEngine:
    def __init__(self, cfg: AlphaEngineConfig, propagator: GraphRAGPropagator):
        self.cfg = cfg
        self.propagator = propagator

    def _event_type_weight(self, event_type: str) -> float:
        et = (event_type or "unknown").strip().lower()
        return float(self.cfg.event_type_weights.get(et, self.cfg.event_type_weights.get("unknown", 0.5)))

    def compute_daily_alpha(
        self,
        *,
        events: list[ExtractedEvent],
        graph: nx.DiGraph,
        tickers: list[str],
        trading_days: pd.DatetimeIndex,
    ) -> pd.DataFrame:
        """
        Returns DataFrame indexed by date with columns tickers, representing alpha signals.
        """
        if len(trading_days) == 0:
            raise ValueError("trading_days must be non-empty")
        if self.cfg.tau_days <= 0:
            raise ValueError("tau_days must be > 0")

        tickers = [t.upper() for t in tickers]
        for t in tickers:
            if t not in graph.nodes:
                # Still allow; alpha will just remain sparse.
                pass

        date_to_i: dict[pd.Timestamp, int] = {pd.Timestamp(d): i for i, d in enumerate(trading_days)}
        n_days = len(trading_days)
        n_tickers = len(tickers)

        sentiment_comp = np.zeros((n_days, n_tickers), dtype=float)
        graph_comp = np.zeros((n_days, n_tickers), dtype=float)
        event_weight_comp = np.zeros((n_days, n_tickers), dtype=float)

        ticker_to_j = {t: j for j, t in enumerate(tickers)}

        # Pre-bucket events by their trade_day index.
        events_by_day: dict[int, list[ExtractedEvent]] = {}
        for ev in events:
            if not ev.trade_day:
                continue
            trade_dt = pd.to_datetime(ev.trade_day).normalize()
            if trade_dt not in date_to_i:
                continue
            i = date_to_i[trade_dt]
            events_by_day.setdefault(i, []).append(ev)

        lookback_days = int(max(5, min(60, math.ceil(self.cfg.tau_days * 10))))
        alpha = np.zeros((n_days, n_tickers), dtype=float)

        # Process events chronologically so we reuse deltas naturally.
        all_event_days = sorted(events_by_day.keys())
        for i0 in all_event_days:
            evs = events_by_day[i0]
            for ev in evs:
                base_signal = float(ev.sentiment) * float(ev.confidence)
                et_w = self._event_type_weight(ev.event_type)
                time_decay_start_i = i0
                # Determine propagation scores once.
                prop_scores = self.propagator.propagate_event(
                    graph=graph,
                    source_entities=ev.entities,
                    base_signal=base_signal,
                    event_type=ev.event_type,
                )

                # Direct sentiment and event weight only for direct entities.
                direct_entities = [e for e in ev.entities if e in ticker_to_j]

                max_i = min(n_days, i0 + lookback_days + 1)
                for i in range(time_decay_start_i, max_i):
                    delta = i - i0
                    time_w = math.exp(-delta / self.cfg.tau_days)
                    if not direct_entities and not prop_scores:
                        continue
                    # Sentiment + event weight for direct entities.
                    for ent in direct_entities:
                        j = ticker_to_j[ent]
                        sentiment_comp[i, j] += base_signal * et_w * time_w
                        event_weight_comp[i, j] += float(ev.confidence) * et_w * time_w

                    # Graph propagation for all affected company nodes.
                    for ent, score in prop_scores.items():
                        if ent not in ticker_to_j:
                            continue
                        j = ticker_to_j[ent]
                        graph_comp[i, j] += float(score) * et_w * time_w

        alpha = (
            self.cfg.w1_sentiment * sentiment_comp
            + self.cfg.w2_graph_propagation * graph_comp
            + self.cfg.w3_event_weight * event_weight_comp
        )

        # Rank per day for trading decisions.
        alpha_df = pd.DataFrame(alpha, index=trading_days, columns=tickers)
        # Replace NaNs if any.
        alpha_df = alpha_df.fillna(0.0)

        # Store ranks for downstream reporting.
        ranks_df = alpha_df.rank(axis=1, pct=True)

        # Convert to long format (date,ticker,alpha,alpha_rank)
        out = (
            alpha_df.stack()
            .rename("alpha")
            .to_frame()
            .join(ranks_df.stack().rename("alpha_rank"))
            .reset_index()
        )
        out.rename(columns={"level_0": "date", "level_1": "ticker"}, inplace=True)
        out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
        out["ticker"] = out["ticker"].astype(str)
        return out

    def to_alpha_signals(self, df: pd.DataFrame) -> list[AlphaSignal]:
        signals: list[AlphaSignal] = []
        for row in df.itertuples(index=False):
            signals.append(
                AlphaSignal(
                    date=str(row.date),
                    ticker=str(row.ticker),
                    alpha=float(row.alpha),
                    alpha_rank=float(row.alpha_rank),
                )
            )
        return signals

