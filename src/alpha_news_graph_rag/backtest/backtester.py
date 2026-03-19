from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..alpha_engine import AlphaEngineConfig, AlphaSignalEngine
from ..schemas import ExtractedEvent
from .metrics import hit_rate, ic_over_time, max_drawdown, sharpe_ratio


@dataclass(frozen=True)
class BacktestConfig:
    top_frac: float
    bottom_frac: float
    execution_delay_days: int
    holding_period_days: int
    rebalance_frequency: str
    allow_short: bool
    risk_free_rate_annual: float


class Backtester:
    def __init__(self, cfg: BacktestConfig, alpha_engine: AlphaSignalEngine):
        self.cfg = cfg
        self.alpha_engine = alpha_engine

    def _compute_trading_days(self, prices: pd.DataFrame) -> pd.DatetimeIndex:
        # prices index expected MultiIndex (date, ticker)
        if not isinstance(prices.index, pd.MultiIndex):
            raise ValueError("prices must be MultiIndex (date, ticker)")
        dates = prices.index.get_level_values(0)
        return pd.DatetimeIndex(pd.to_datetime(dates).unique()).sort_values()

    def _align_event_trade_day(
        self,
        *,
        events: list[ExtractedEvent],
        trading_days: pd.DatetimeIndex,
    ) -> list[ExtractedEvent]:
        """
        Convert each event's timestamp into a trade day index with strict no-lookahead:
        - event affects only from the first trading day strictly after the event timestamp date.
        - execution_delay_days shifts the trade day forward by (delay - 1).
        """
        td = trading_days
        if len(td) < 2:
            raise ValueError("Need at least two trading days to align event trade day")

        td_dates = pd.to_datetime(td.date)

        aligned: list[ExtractedEvent] = []
        for ev in events:
            # Parse event timestamp (UTC string) if available; else fall back to publication_dt_utc.
            pub = ev.publication_dt_utc or ev.article_id
            try:
                pub_dt = pd.to_datetime(pub, utc=True)
            except Exception:
                continue

            event_date = pub_dt.normalize().tz_convert(None)
            # First trading day strictly after event_date
            after_mask = td_dates > event_date
            if not np.any(after_mask):
                continue
            base_trade_i = int(np.argmax(after_mask))
            trade_i = base_trade_i + max(0, self.cfg.execution_delay_days - 1)
            if trade_i >= len(td):
                continue

            trade_day = td[trade_i].strftime("%Y-%m-%d")
            # Update derived fields via model_copy semantics (pydantic v2)
            ev2 = ev.model_copy(update={"trading_effective_day": td[base_trade_i].strftime("%Y-%m-%d"), "trade_day": trade_day})
            aligned.append(ev2)
        return aligned

    def _pivot_prices(self, prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Returns (open_df, close_df) with index=dates and columns=tickers.
        """
        if not isinstance(prices.index, pd.MultiIndex):
            raise ValueError("prices index must be MultiIndex (date, ticker)")
        df = prices.reset_index()
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df["ticker"] = df["ticker"].astype(str)
        open_df = df.pivot(index="date", columns="ticker", values="open").sort_index()
        close_df = df.pivot(index="date", columns="ticker", values="close").sort_index()
        return open_df, close_df

    def run(
        self,
        *,
        events: list[ExtractedEvent],
        graph,  # nx.DiGraph
        tickers: list[str],
        prices: pd.DataFrame,
        out_dir: str | Path,
    ) -> dict[str, Any]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        trading_days = self._compute_trading_days(prices)
        if len(trading_days) < 5:
            raise ValueError("Not enough trading days for backtest")

        tickers = [t.upper() for t in tickers]

        events_aligned = self._align_event_trade_day(events=events, trading_days=trading_days)
        if not events_aligned:
            raise RuntimeError("No events could be aligned to the trading calendar; check timestamps and date range.")

        # Compute synthetic/real trading bars.
        open_df, close_df = self._pivot_prices(prices)
        # Use ffill for robustness across missing tickers/dates in sample providers.
        open_df = open_df.reindex(columns=tickers).ffill()
        close_df = close_df.reindex(columns=tickers).ffill()

        # Forward returns for IC/hit-rate evaluation.
        # holding_period_days=1 => open-to-close for the same day.
        # We execute at open on day t, and realize at close on day t+holding-1.
        hold = int(self.cfg.holding_period_days)
        delay = 0  # Already accounted in trade_day alignment.

        # For each day t, realized return = close[t+hold-1]/open[t] - 1
        ret = pd.DataFrame(index=trading_days, columns=tickers, dtype=float)
        for i, dt in enumerate(trading_days):
            j = i + hold - 1
            if j >= len(trading_days):
                continue
            open_row = open_df.iloc[i]
            close_row = close_df.iloc[j]
            ret.iloc[i] = (close_row / open_row) - 1.0

        # Compute alpha signals (daily) using the alpha engine.
        alpha_cfg = self.alpha_engine.cfg
        alpha_df_long = self.alpha_engine.compute_daily_alpha(
            events=events_aligned,
            graph=graph,
            tickers=tickers,
            trading_days=trading_days,
        )
        # pivot to daily matrix for strategy selection & metrics.
        alpha_df = alpha_df_long.pivot(index="date", columns="ticker", values="alpha")
        alpha_df.index = pd.to_datetime(alpha_df.index)
        alpha_df = alpha_df.reindex(trading_days).fillna(0.0)

        # Strategy portfolio: market-neutral long top / short bottom by alpha ranks.
        top_frac = float(self.cfg.top_frac)
        bot_frac = float(self.cfg.bottom_frac)
        if top_frac <= 0 or bot_frac <= 0 or top_frac + bot_frac > 1:
            raise ValueError("top_frac and bottom_frac must be >0 and sum to <=1")

        equity = []
        eq = 1.0
        prev_day_alpha = alpha_df.copy()
        daily_returns = []

        for i, dt in enumerate(trading_days):
            if i >= len(trading_days):
                break
            alpha_row = alpha_df.iloc[i]
            # Rank cross-section by alpha.
            ranks = alpha_row.rank(method="first", pct=True)

            n_tickers = len(tickers)
            longs = ranks[ranks >= (1.0 - top_frac)].index.tolist()
            shorts = ranks[ranks <= bot_frac].index.tolist()

            # If no tradables, skip.
            if len(longs) == 0 and len(shorts) == 0:
                equity.append(eq)
                daily_returns.append(0.0)
                continue

            w = pd.Series(0.0, index=tickers)
            if len(longs) > 0:
                w.loc[longs] = 1.0 / len(longs)
            if self.cfg.allow_short and len(shorts) > 0:
                w.loc[shorts] = -1.0 / len(shorts)
            else:
                w.loc[shorts] = 0.0

            # Realized portfolio return at day i.
            r_row = ret.loc[dt]
            port_r = float((w * r_row).sum())
            eq *= (1.0 + port_r)
            equity.append(eq)
            daily_returns.append(port_r)

        equity_series = pd.Series(daily_returns, index=trading_days).to_frame(name="daily_return")["daily_return"]
        eq_curve = pd.Series(equity, index=trading_days, name="equity")

        # Metrics
        sharpe = sharpe_ratio(pd.Series(daily_returns, index=trading_days), risk_free_rate_annual=self.cfg.risk_free_rate_annual)
        mdd = max_drawdown(eq_curve)

        # IC and hit rate computed on forward returns aligned with alpha day.
        ic_vals = []
        hit_vals = []
        # Use only days where forward returns exist.
        valid_days = [dt for dt in trading_days if np.isfinite(ret.loc[dt]).sum() >= max(3, len(tickers) // 4)]
        for dt in valid_days:
            a_row = alpha_df.loc[dt].to_frame().T
            r_row = ret.loc[dt].to_frame().T
            ic_vals.append(ic_over_time(a_row, r_row))
        ic_series = pd.Series(ic_vals, index=valid_days, dtype=float)

        # For hit rate, use whole matrices (flattened).
        hit = hit_rate(alpha_df, ret)

        metrics: dict[str, Any] = {
            "sharpe_ratio": sharpe,
            "max_drawdown": mdd,
            "ic_mean": float(np.nanmean(ic_series.values)) if len(ic_series) else float("nan"),
            "hit_rate": hit,
            "n_events_used": len(events_aligned),
            "n_days": len(trading_days),
        }

        # Save intermediate outputs
        metrics_path = out_dir / "backtest_metrics.json"
        metrics_path.write_text(json.dumps(metrics, ensure_ascii=True, indent=2), encoding="utf-8")

        # Save equity curve & IC series
        pd.DataFrame({"equity": eq_curve}).to_csv(out_dir / "equity_curve.csv", index=True)
        pd.DataFrame({"ic": ic_series}).to_csv(out_dir / "ic_over_time.csv", index=True)

        return {
            "metrics": metrics,
            "equity_curve": eq_curve,
            "ic_over_time": ic_series,
            "alpha_matrix": alpha_df,
            "forward_returns": ret,
            "daily_returns": pd.Series(daily_returns, index=trading_days),
            "events_aligned": events_aligned,
        }

