from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import yfinance as yf
import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from .schemas import NewsArticle


UTC = timezone.utc


def _parse_ts_utc(ts: str) -> datetime:
    # Handles ISO timestamps like 2026-03-03T14:15:00Z
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def load_universe_tickers(path: str | Path) -> list[str]:
    df = pd.read_csv(path)
    if "ticker" not in df.columns:
        raise ValueError("Universe CSV must contain a 'ticker' column")
    tickers = df["ticker"].astype(str).str.upper().str.strip()
    tickers = tickers[tickers != ""].dropna().unique().tolist()
    return tickers


def load_ticker_sectors(path: str | Path) -> dict[str, str]:
    df = pd.read_csv(path)
    for col in ("ticker", "sector"):
        if col not in df.columns:
            raise ValueError(f"Ticker-sector CSV must contain '{col}'")
    out = {}
    for row in df.itertuples(index=False):
        out[str(row.ticker).upper().strip()] = str(row.sector).strip()
    return out


@dataclass(frozen=True)
class GraphEdge:
    src: str
    dst: str
    relation_type: str


def load_graph_relations(path: str | Path) -> list[GraphEdge]:
    df = pd.read_csv(path)
    for col in ("from", "to", "relation_type"):
        if col not in df.columns:
            raise ValueError("graph_relations CSV must contain 'from','to','relation_type'")
    edges: list[GraphEdge] = []
    # Use iterrows for robust handling of reserved column names like "from".
    for _, row in df.iterrows():
        src = str(row["from"]).upper().strip()
        dst = str(row["to"]).upper().strip()
        rel = str(row["relation_type"]).strip()
        if not src or not dst or not rel:
            continue
        edges.append(GraphEdge(src=src, dst=dst, relation_type=rel))
    return edges


def read_sample_news_jsonl(
    path: str | Path,
    universe: Iterable[str],
    max_articles: int | None = None,
) -> list[NewsArticle]:
    universe_set = set(t.upper() for t in universe)
    articles: list[NewsArticle] = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            obj = json.loads(line)
            art = NewsArticle(**obj)
            # Keep only sample articles that mention at least one universe ticker (best-effort).
            text_upper = art.text.upper()
            related = [t for t in universe_set if t in text_upper]
            if any(related):
                # Populate derived metadata for downstream reporting.
                art = art.model_copy(update={"related_tickers": sorted(set(related))})
                articles.append(art)
            if max_articles is not None and len(articles) >= max_articles:
                break
    return articles


def fetch_newsapi_articles(
    *,
    api_key: str,
    query: str,
    from_date: str,
    to_date: str,
    universe: Iterable[str] | None = None,
    page_size: int = 100,
    language: str = "en",
    sort_by: str = "publishedAt",
    max_articles: int | None = None,
) -> list[NewsArticle]:
    """
    Fetch articles from NewsAPI (everything endpoint).

    Note: This is intended as a scaffold. For production, add:
    - pagination + rate limit handling
    - content deduplication
    - better ticker/entity mapping
    """
    url = "https://newsapi.org/v2/everything"
    params = {
        "q": query,
        "from": from_date,
        "to": to_date,
        "language": language,
        "pageSize": int(page_size),
        "sortBy": sort_by,
        "apiKey": api_key,
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    articles = data.get("articles", []) or []
    universe_set = set(t.upper() for t in universe) if universe else None
    out: list[NewsArticle] = []
    for idx, a in enumerate(articles):
        ts = a.get("publishedAt") or a.get("source", {}).get("name")
        text = a.get("content") or a.get("description") or ""
        if not ts or not text:
            continue
        related: list[str] = []
        if universe_set:
            upper = str(text).upper()
            related = [t for t in universe_set if t in upper]
            if not related:
                continue
        out.append(
            NewsArticle(
                id=f"newsapi:{idx}:{ts}",
                timestamp=str(ts),
                source=str(a.get("source", {}).get("name", "NewsAPI")),
                text=str(text),
                related_tickers=sorted(set(related)),
            )
        )
        if max_articles is not None and len(out) >= max_articles:
            break
    return out


@retry(
    retry=retry_if_exception_type((requests.exceptions.HTTPError, ValueError)),
    wait=wait_exponential(min=3.0, max=120.0),
    stop=stop_after_attempt(8),
    reraise=True,
)
def fetch_gdelt_articles(
    *,
    query: str,
    from_date: str,
    to_date: str,
    universe: Iterable[str] | None = None,
    max_records: int = 200,
    max_articles: int | None = None,
) -> list[NewsArticle]:
    """
    Fetch articles from GDELT 2.1 (Doc API).

    Note: This is intended as a scaffold. For production, add:
    - query expansion
    - pagination
    - more robust mapping of doc fields -> article text
    """
    # GDELT expects YYYYMMDD
    from_d = pd.to_datetime(from_date).strftime("%Y%m%d")
    to_d = pd.to_datetime(to_date).strftime("%Y%m%d")
    url = "https://api.gdeltproject.org/api/v2/doc/doc"
    params = {
        "query": query,
        "mode": "ArtList",
        "format": "json",
        "fromdate": from_d,
        "todate": to_d,
        "maxrecords": int(max_records),
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    try:
        data = resp.json()
    except Exception as e:
        # Some error payloads (e.g., rate limiting) may not be valid JSON.
        # Make it retryable by raising ValueError.
        raise ValueError(f"GDELT response was not JSON (first 200 chars): {resp.text[:200]!r}") from e
    docs = data.get("articles") or data.get("docs") or []
    universe_set = set(t.upper() for t in universe) if universe else None
    out: list[NewsArticle] = []
    for idx, d in enumerate(docs):
        ts = d.get("seendate") or d.get("datetime") or d.get("publishdate")
        # GDELT returns many fields; "title" + "description" is a reasonable fallback.
        text = d.get("description") or d.get("title") or ""
        if not ts or not text:
            continue
        # Normalize timestamps when possible.
        # seendate often looks like 20240315000000
        if isinstance(ts, str) and ts.isdigit() and len(ts) >= 8:
            ts_norm = f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}T00:00:00Z"
        else:
            ts_norm = str(ts)
        related: list[str] = []
        if universe_set:
            upper = str(text).upper()
            related = [t for t in universe_set if t in upper]
            if not related:
                continue
        out.append(
            NewsArticle(
                id=f"gdelt:{idx}:{ts_norm}",
                timestamp=ts_norm,
                source="GDELT",
                text=str(text),
                related_tickers=sorted(set(related)),
            )
        )
        if max_articles is not None and len(out) >= max_articles:
            break
    return out


def generate_trading_days(price_start: str, price_end: str) -> pd.DatetimeIndex:
    start_dt = pd.to_datetime(price_start)
    end_dt = pd.to_datetime(price_end)
    # For research-grade backtests use real trading calendars; in sample mode BDay is acceptable.
    return pd.bdate_range(start=start_dt, end=end_dt)


def generate_synthetic_ohlc(
    tickers: list[str],
    price_start: str,
    price_end: str,
    seed: int = 42,
    start_price: float = 100.0,
) -> pd.DataFrame:
    """
    Returns a MultiIndex DataFrame: (date, ticker) with columns: open, close.
    Synthetic prices are deterministic given seed and intended only for demonstration.
    """
    trading_days = generate_trading_days(price_start, price_end)
    rng = np.random.default_rng(seed)

    rows = []
    for j, ticker in enumerate(tickers):
        # Different vol per ticker for more realistic dispersion.
        vol = 0.012 + 0.003 * (j % 5)
        drift = 0.0003 + 0.0001 * (j % 3)
        price = start_price * (0.7 + 0.15 * (j % 7))
        for t_i, dt in enumerate(trading_days):
            if t_i == 0:
                prev_close = price
            else:
                prev_close = price
            # Gap from yesterday close to today's open.
            gap = rng.normal(0.0, vol / 2)
            open_px = prev_close * (1.0 + gap)
            # Intra-day movement.
            ret = rng.normal(drift, vol)
            close_px = open_px * (1.0 + ret)
            price = close_px
            rows.append((dt, ticker, float(open_px), float(close_px)))

    df = pd.DataFrame(rows, columns=["date", "ticker", "open", "close"])
    df = df.set_index(["date", "ticker"]).sort_index()
    return df


def fetch_yfinance_ohlc(
    tickers: list[str],
    price_start: str,
    price_end: str,
) -> pd.DataFrame:
    """
    Fetch open/close from yfinance. Intended for interactive experimentation.
    """
    tickers_str = " ".join(tickers)
    data = yf.download(
        tickers_str,
        start=price_start,
        end=pd.to_datetime(price_end) + timedelta(days=1),
        progress=False,
        group_by="ticker",
        auto_adjust=False,
        actions=False,
    )
    # Normalize shape into MultiIndex (date, ticker)
    if isinstance(data.columns, pd.MultiIndex):
        frames = []
        for t in tickers:
            if (t, "Open") in data.columns:
                tmp = data[(t, ["Open", "Close"])].copy()
                tmp.columns = ["open", "close"]
                tmp["ticker"] = t
                frames.append(tmp.reset_index().set_index(["Date", "ticker"]).rename_axis(index={"Date": "date"}))
        out = pd.concat(frames).sort_index()
        return out

    # Single ticker fallback
    if "Open" in data.columns and "Close" in data.columns:
        t = tickers[0]
        tmp = data[["Open", "Close"]].copy()
        tmp.columns = ["open", "close"]
        tmp["ticker"] = t
        return tmp.reset_index().set_index(["Date", "ticker"]).rename_axis(index={"Date": "date"}).sort_index()

    raise RuntimeError("Unexpected yfinance response shape")

