from alpha_news_graph_rag.schemas import ExtractedEvent


def test_extracted_event_entity_cleaning_and_bounds():
    ev = ExtractedEvent(
        article_id="x",
        event_type="earnings",
        entities=[" aapl", "AAPL ", "msft", ""],
        sentiment=0.5,
        confidence=0.9,
    )
    assert ev.entities == ["AAPL", "MSFT"]
    assert -1.0 <= ev.sentiment <= 1.0
    assert 0.0 <= ev.confidence <= 1.0

