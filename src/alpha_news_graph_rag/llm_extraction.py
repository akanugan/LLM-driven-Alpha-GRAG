from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tenacity import retry, stop_after_attempt, wait_exponential

from .schemas import ExtractedEvent, LLMExtractionResult, NewsArticle
from .config import AppConfig


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


EVENT_KEYWORDS: dict[str, list[str]] = {
    "earnings": ["earnings", "beat", "miss", "reported", "results"],
    "guidance": ["guidance", "raised guidance", "outlook", "forecast"],
    "merger": ["acquisition", "acquire", "merger", "deal"],
    "lawsuit": ["lawsuit", "antitrust", "regulatory", "investigation", "fine"],
    "supply_disruption": ["export restriction", "disrupt", "disruption", "supply disruption", "restricted"],
    "supply_chain": ["supply chain", "supply agreement", "chip availability", "availability", "stabilizes"],
    "product": ["launched", "product", "advertising", "platform", "feature"],
    "macro": ["oil prices", "oil", "macro", "inflation", "rates"],
}


SENTIMENT_KEYWORDS: list[tuple[str, float]] = [
    ("beat", 0.55),
    ("raised guidance", 0.40),
    ("ahead of expectations", 0.35),
    ("strong", 0.25),
    ("improved", 0.20),
    ("stabilizes", 0.25),
    ("stronger", 0.20),
    ("demand strengthened", 0.25),
    ("miss", -0.55),
    ("below forecasts", -0.45),
    ("weaker demand", -0.35),
    ("weaker", -0.20),
    ("weaker demand", -0.35),
    ("margin pressures", -0.25),
    ("disrupt", -0.55),
    ("export restrictions", -0.60),
    ("export restriction", -0.55),
    ("lawsuit", -0.35),
    ("antitrust", -0.40),
    ("investigation", -0.25),
    ("uncertainty", -0.20),
    ("financial penalty", -0.20),
    ("no major business impact", 0.10),
]


@dataclass(frozen=True)
class OfflineExtraction:
    universe_tickers: list[str]

    def _find_entities(self, text: str) -> list[str]:
        # Try to match explicit ticker mentions first.
        found: list[str] = []
        upper = text.upper()
        for t in self.universe_tickers:
            # Match word boundary or explicit "(TICKER)" patterns.
            pat = rf"(?:\b{re.escape(t)}\b)|(?:\({re.escape(t)}\))"
            if re.search(pat, upper):
                found.append(t)
        return found

    def _infer_event_type(self, text: str) -> str:
        upper = text.lower()
        # Guidance can be more specific than earnings in some articles; choose the most specific match.
        for ev, kws in EVENT_KEYWORDS.items():
            for kw in kws:
                if kw in upper:
                    return ev
        return "unknown"

    def _infer_sentiment(self, text: str, event_type: str) -> float:
        upper = text.lower()
        score = 0.0
        hits = 0

        for kw, val in SENTIMENT_KEYWORDS:
            if kw in upper:
                score += val
                hits += 1

        # Add small signal by event type if article implies it.
        if event_type in {"earnings", "guidance", "supply_chain", "supply_disruption", "product", "merger", "macro"}:
            # If sentiment words are missing, infer minimal bias by event type keywords.
            if hits == 0:
                score += 0.05 if event_type not in {"supply_disruption", "lawsuit"} else -0.05

        if hits == 0:
            return 0.0

        # Normalize to [-1, 1] via tanh-like compression.
        # Scale by number of hits to avoid over-amplification.
        norm = score / max(1, hits)
        return _clamp(float(norm), -1.0, 1.0)

    def _infer_confidence(self, entities: list[str], event_type: str, sentiment: float) -> float:
        # Deterministic confidence: higher when we find multiple signals.
        base = 0.55
        ent_bonus = 0.10 if len(entities) >= 1 else -0.10
        ev_bonus = 0.20 if event_type != "unknown" else -0.10
        sent_bonus = 0.10 if sentiment != 0.0 else -0.05
        conf = base + ent_bonus + ev_bonus + sent_bonus
        return _clamp(conf, 0.05, 0.98)

    def extract_one(self, article: NewsArticle) -> ExtractedEvent:
        entities = self._find_entities(article.text)
        event_type = self._infer_event_type(article.text)
        sentiment = self._infer_sentiment(article.text, event_type)
        confidence = self._infer_confidence(entities, event_type, sentiment)
        return ExtractedEvent(
            article_id=article.id,
            event_type=event_type,  # pydantic will coerce to unknown if needed
            entities=entities,
            sentiment=sentiment,
            confidence=confidence,
            publication_dt_utc=article.timestamp,
        )


class LLMExtractor:
    def __init__(self, cfg: AppConfig, universe_tickers: list[str], cache_dir: str | Path):
        self.cfg = cfg
        self.universe_tickers = universe_tickers
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_path = self.cache_dir / "llm_extraction_cache.json"
        self._cache = self._load_cache()

        self.offline = OfflineExtraction(universe_tickers=universe_tickers)

    def _load_cache(self) -> dict[str, Any]:
        if not self.cache_path.exists():
            return {}
        try:
            return json.loads(self.cache_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _flush_cache(self) -> None:
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._cache, ensure_ascii=True, indent=2), encoding="utf-8")
        tmp.replace(self.cache_path)

    @retry(wait=wait_exponential(min=0.5, max=8), stop=stop_after_attempt(4))
    def _extract_openai_one(self, article: NewsArticle) -> ExtractedEvent:
        # Import lazily so sample mode doesn't require OpenAI setup.
        from openai import OpenAI

        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set; use offline_heuristic mode.")

        client = OpenAI(api_key=api_key)
        model = self.cfg.raw["llm"]["openai"]["model"]
        temperature = float(self.cfg.raw["llm"]["openai"].get("temperature", 0.2))
        max_output_tokens = int(self.cfg.raw["llm"]["openai"].get("max_output_tokens", 350))

        sys = (
            "You are a financial NLP extraction engine. "
            "Extract one event from the article. "
            "Return JSON with keys: entities, event, sentiment, confidence. "
            "sentiment must be a float between -1 and 1. confidence must be between 0 and 1."
        )

        user = (
            "Universe tickers are: "
            + ", ".join(self.universe_tickers)
            + ".\n\n"
            + "Article:\n"
            + article.text
            + "\n\n"
            + "JSON schema example:\n"
            + '{"entities":["AAPL","TSLA"],"event":"supply_disruption","sentiment":-0.7,"confidence":0.85}\n'
        )

        cache_key = f"openai:{model}:{_sha256_text(article.text)}"
        if cache_key in self._cache:
            cached = self._cache[cache_key]
            return ExtractedEvent(**cached)

        resp = client.chat.completions.create(
            model=model,
            temperature=temperature,
            max_tokens=max_output_tokens,
            messages=[
                {"role": "system", "content": sys},
                {"role": "user", "content": user},
            ],
            # Some API versions support response_format; keep it best-effort.
            response_format={"type": "json_object"},
        )

        content = resp.choices[0].message.content or ""
        data = json.loads(content)

        event_type = str(data.get("event", "unknown")).strip().lower()
        sentiment = float(data.get("sentiment", 0.0))
        confidence = float(data.get("confidence", 0.0))
        entities = [str(x).upper().strip() for x in data.get("entities", [])]

        event = ExtractedEvent(
            article_id=article.id,
            event_type=event_type,  # pydantic will validate/coerce
            entities=entities,
            sentiment=sentiment,
            confidence=confidence,
            publication_dt_utc=article.timestamp,
        )
        self._cache[cache_key] = event.model_dump()
        self._flush_cache()
        return event

    def extract_events(self, articles: list[NewsArticle]) -> LLMExtractionResult:
        mode = self.cfg.llm_mode
        results: list[ExtractedEvent] = []

        for article in articles:
            if mode == "offline_heuristic":
                # Cache for determinism anyway.
                cache_key = f"offline:{_sha256_text(article.text)}"
                if cache_key in self._cache:
                    results.append(ExtractedEvent(**self._cache[cache_key]))
                    continue
                event = self.offline.extract_one(article)
                self._cache[cache_key] = event.model_dump()
                results.append(event)
                continue

            if mode == "openai":
                event = self._extract_openai_one(article)
                results.append(event)
                continue

            raise ValueError(f"Unknown llm mode: {mode}")

        # Flush once at the end for offline mode.
        self._flush_cache()
        return LLMExtractionResult(events=results)

