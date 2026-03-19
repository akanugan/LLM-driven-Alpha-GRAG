from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import yaml
from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class AppConfig:
    raw: dict[str, Any]

    @property
    def output_dir(self) -> str:
        return str(self.raw["run"]["output_dir"])

    @property
    def seed(self) -> int:
        return int(self.raw["run"].get("seed", 42))

    @property
    def data_mode(self) -> str:
        return str(self.raw["data"]["mode"])

    @property
    def newsapi(self) -> dict[str, Any]:
        return dict(self.raw.get("data", {}).get("newsapi", {}))

    @property
    def gdelt(self) -> dict[str, Any]:
        return dict(self.raw.get("data", {}).get("gdelt", {}))

    @property
    def llm_mode(self) -> str:
        return str(self.raw["llm"]["mode"])

    @property
    def sample_news_path(self) -> str:
        return str(self.raw["data"]["sample_news_path"])

    @property
    def universe_path(self) -> str:
        return str(self.raw["data"]["universe_path"])

    @property
    def tickers_sector_path(self) -> str:
        return str(self.raw["data"]["tickers_sector_path"])

    @property
    def graph_relations_path(self) -> str:
        return str(self.raw["data"]["graph_relations_path"])

    @property
    def price_mode(self) -> str:
        return str(self.raw["data"]["price_mode"])

    @property
    def price_start(self) -> str:
        return str(self.raw["data"]["price_start"])

    @property
    def price_end(self) -> str:
        return str(self.raw["data"]["price_end"])

    @property
    def graph_rag_max_hops(self) -> int:
        return int(self.raw["graph_rag"]["max_hops"])

    @property
    def graph_rag_decay(self) -> float:
        return float(self.raw["graph_rag"]["decay"])

    @property
    def graph_rag_lambda_neighbor(self) -> float:
        return float(self.raw["graph_rag"]["lambda_neighbor"])

    @property
    def alpha_w1(self) -> float:
        return float(self.raw["alpha"]["w1_sentiment"])

    @property
    def alpha_w2(self) -> float:
        return float(self.raw["alpha"]["w2_graph_propagation"])

    @property
    def alpha_w3(self) -> float:
        return float(self.raw["alpha"]["w3_event_weight"])

    @property
    def alpha_tau_days(self) -> float:
        return float(self.raw["alpha"]["time_decay_tau_days"])

    @property
    def event_type_weights(self) -> dict[str, float]:
        return dict(self.raw["alpha"]["event_type_weights"])

    @property
    def top_frac(self) -> float:
        return float(self.raw["backtest"]["top_frac"])

    @property
    def bottom_frac(self) -> float:
        return float(self.raw["backtest"]["bottom_frac"])

    @property
    def execution_delay_days(self) -> int:
        return int(self.raw["backtest"]["execution_delay_days"])

    @property
    def holding_period_days(self) -> int:
        return int(self.raw["backtest"]["holding_period_days"])

    @property
    def allow_short(self) -> bool:
        return bool(self.raw["backtest"].get("allow_short", True))

    @property
    def rebalance_frequency(self) -> str:
        return str(self.raw["backtest"].get("rebalance_frequency", "daily"))

    @property
    def risk_free_rate_annual(self) -> float:
        return float(self.raw["backtest"].get("risk_free_rate_annual", 0.0))

    @staticmethod
    def from_path(path: str) -> "AppConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        if not isinstance(raw, dict):
            raise ValueError("Config root must be a mapping")
        return AppConfig(raw=raw)

