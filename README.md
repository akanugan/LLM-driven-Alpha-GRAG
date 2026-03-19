# LLM-Driven News Alpha with Graph RAG

End-to-end research pipeline:

`News -> LLM Extraction -> Knowledge Graph -> Graph RAG -> Alpha Signal Engine -> Backtesting`

This project is designed to be production-minded (clean modules, deterministic sample mode, validation, caching hooks), while still runnable immediately via an offline sample dataset (no API keys required).

## Quickstart (offline sample mode)

1. Install dependencies

```bash
python -m pip install -e .
```

2. Run the full pipeline in sample mode

```bash
llm-news-alpha run --config configs/sample_config.yaml
```

If your shell doesn't have `llm-news-alpha` on `PATH`, use:

```bash
python3 -m alpha_news_graph_rag.cli run --config configs/sample_config.yaml
```

Outputs are written to `outputs/` (plots, signals, extracted events, and backtest metrics).

## Production mode (real news + real prices)

Switch config:

- `data.mode`: `newsapi` or `gdelt`
- `llm.mode`: `openai`
- `data.price_mode`: `yfinance`

Required environment variables are documented in `.env.example`.

### NewsAPI quick run

1. Set `NEWSAPI_API_KEY` in your environment (or create a local `.env`).
2. Edit `configs/newsapi_config.yaml` date range / query if needed.
3. Run:

```bash
llm-news-alpha run --config configs/newsapi_config.yaml
```

If needed:

```bash
python3 -m alpha_news_graph_rag.cli run --config configs/newsapi_config.yaml
```

### GDELT (free) quick run

GDELT is free/public for typical research use (still subject to API limits).

```bash
python3 -m alpha_news_graph_rag.cli run --config configs/gdelt_config.yaml
```

## Methodology (high level)

For each news article:

1. Extract structured JSON with an LLM (`entities`, `event_type`, `sentiment`, `confidence`).
2. Map extracted entities into a company/sector knowledge graph.
3. Use graph propagation (multi-hop, decay) to propagate event impact to related companies.
4. Compute daily alpha per stock with time-decayed aggregation and event-type weighting.
5. Backtest a market-neutral long/short portfolio with strict “no lookahead” day alignment.

## Notes / Limitations

- Default sample mode uses deterministic heuristics + synthetic prices so the pipeline always runs.
- The backtest uses daily bars (open-to-close for execution/realism within daily granularity).
- For real trading-grade research, you should:
  - use an authenticated news vendor,
  - use survivorship-bias-corrected universes,
  - use corporate actions-adjusted prices,
  - add transaction costs, slippage, and liquidity filters.

