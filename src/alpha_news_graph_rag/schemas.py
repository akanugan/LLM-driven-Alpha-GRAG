from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


EventType = Literal[
    "earnings",
    "guidance",
    "merger",
    "lawsuit",
    "supply_chain",
    "supply_disruption",
    "product",
    "macro",
    "unknown",
]


class NewsArticle(BaseModel):
    id: str
    timestamp: str
    source: str
    text: str
    # Best-effort ticker mentions extracted during ingestion (optional).
    related_tickers: list[str] = Field(default_factory=list)


class ExtractedEvent(BaseModel):
    article_id: str
    event_type: EventType = "unknown"
    entities: list[str] = Field(default_factory=list)
    sentiment: float = Field(..., ge=-1.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)

    # Populated later in pipeline
    publication_dt_utc: str | None = None
    trading_effective_day: str | None = None
    trade_day: str | None = None

    @field_validator("entities")
    @classmethod
    def validate_entities(cls, v: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in v:
            sym = item.strip().upper()
            if sym and sym.isalnum():
                cleaned.append(sym)
        # Keep ordering stable but de-duplicate.
        seen: set[str] = set()
        out: list[str] = []
        for sym in cleaned:
            if sym not in seen:
                seen.add(sym)
                out.append(sym)
        return out


class LLMExtractionResult(BaseModel):
    events: list[ExtractedEvent]


class AlphaSignal(BaseModel):
    date: str
    ticker: str
    alpha: float
    alpha_rank: float

