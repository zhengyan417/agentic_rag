"""Tests for QueryRewriter — 用桩 LLM 验证三种改写的拼装与解析逻辑。"""
from dataclasses import dataclass

from src.query_rewriter import QueryRewriter, RewriteResult


@dataclass
class _FakeMessage:
    content: str


class _FakeLLM:
    """最简 LLM 桩：根据 prompt 关键词返回不同的固定响应。"""

    def __init__(self):
        self.calls = []

    def invoke(self, prompt: str) -> _FakeMessage:
        self.calls.append(prompt)
        if "等价或补充角度" in prompt:
            return _FakeMessage("- 查询一\n- 查询二\n- 查询三")
        if "HyDE" in prompt or "假设性的技术摘要" in prompt:
            return _FakeMessage("假设性文档：HBM 在 Q4'25 强劲增长。")
        if "step-back" in prompt:
            return _FakeMessage("半导体市场整体趋势如何？")
        return _FakeMessage("OK")


def test_rewrite_returns_all_three_branches():
    llm = _FakeLLM()
    rewriter = QueryRewriter(llm, multi_query_k=3)
    result = rewriter.rewrite("Q4 2025 哪个市场涨得最猛?")

    assert isinstance(result, RewriteResult)
    assert result.original == "Q4 2025 哪个市场涨得最猛?"
    assert len(result.multi_queries) == 3
    assert all(q for q in result.multi_queries), "multi_queries 不应有空字符串"
    assert "假设性" in result.hyde_doc
    assert "半导体" in result.step_back


def test_rewrite_strips_bullet_prefixes():
    llm = _FakeLLM()
    rewriter = QueryRewriter(llm)
    result = rewriter.rewrite("test")
    for q in result.multi_queries:
        assert not q.startswith("-"), "前导 '-' 应被剥离"
        assert not q.startswith("•")


def test_rewrite_invokes_llm_three_times():
    llm = _FakeLLM()
    rewriter = QueryRewriter(llm)
    rewriter.rewrite("test")
    # Multi-Query / HyDE / Step-Back，各一次
    assert len(llm.calls) == 3
