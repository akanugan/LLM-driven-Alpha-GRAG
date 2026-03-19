import networkx as nx

from alpha_news_graph_rag.graph_rag import GraphRAGPropagator, GraphRagConfig


def test_graph_rag_propagates_to_neighbor():
    g = nx.DiGraph()
    g.add_node("AAPL", node_type="company")
    g.add_node("MSFT", node_type="company")
    g.add_edge("AAPL", "MSFT", relation_type="competitors")

    rag = GraphRAGPropagator(GraphRagConfig(max_hops=1, decay=0.8, lambda_neighbor=0.5))
    out = rag.propagate_event(g, ["AAPL"], base_signal=1.0, event_type="earnings")
    assert "AAPL" in out
    assert "MSFT" in out
    assert out["MSFT"] > 0

