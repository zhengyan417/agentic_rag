"""Tests for CRAG external_search routing."""
import pytest

from src import crag_router


def test_external_search_unsupported_provider_raises():
    with pytest.raises(ValueError):
        crag_router.external_search("query", provider="unknown")


def test_tavily_requires_api_key(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    with pytest.raises(EnvironmentError):
        crag_router.external_search("query", provider="tavily")


def test_tavily_parses_response(monkeypatch):
    """模拟 Tavily 返回，验证 Document 列表的构造。"""
    class _FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "results": [
                    {"content": "doc-1", "url": "https://a.com", "title": "A"},
                    {"content": "doc-2", "url": "https://b.com", "title": "B"},
                ]
            }

    def _fake_post(url, json, timeout):
        assert "tavily" in url
        assert json["query"] == "q"
        return _FakeResp()

    monkeypatch.setenv("TAVILY_API_KEY", "fake-key")
    monkeypatch.setattr(crag_router.requests, "post", _fake_post)

    docs = crag_router.external_search("q", provider="tavily", top_k=2)
    assert len(docs) == 2
    assert docs[0].page_content == "doc-1"
    assert docs[0].metadata["source"] == "https://a.com"
    assert docs[0].metadata["provider"] == "tavily"
