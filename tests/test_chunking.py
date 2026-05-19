"""Tests for Parent-Child chunking logic in data_ingestion."""
from langchain_core.documents import Document

from src.data_ingestion import parent_child_split


def _make_doc(text: str, filename: str = "demo.pdf") -> Document:
    return Document(page_content=text, metadata={"filename": filename, "source": filename})


def test_parent_child_split_produces_both_levels():
    long_text = ("第一段 " * 60 + "\n\n" + "第二段 " * 60 + "\n\n" + "第三段 " * 60)
    parents, children = parent_child_split(
        [_make_doc(long_text)],
        parent_size=200,
        parent_overlap=20,
        child_size=80,
        child_overlap=10,
    )
    assert parents, "应至少切出一个父块"
    assert children, "应至少切出一个子块"
    # 子块数量应大于等于父块（小粒度）
    assert len(children) >= len(parents)


def test_parent_child_metadata_linkage():
    text = "段落一\n\n" + ("内容 " * 200)
    _, children = parent_child_split(
        [_make_doc(text)],
        parent_size=200,
        parent_overlap=20,
        child_size=80,
        child_overlap=10,
    )
    for child in children:
        assert "parent_id" in child.metadata
        assert "child_id" in child.metadata
        # child_id 应以 parent_id 开头，确保关系正确
        assert child.metadata["child_id"].startswith(child.metadata["parent_id"])


def test_parent_child_split_empty_docs_returns_empty():
    parents, children = parent_child_split(
        [],
        parent_size=200,
        parent_overlap=20,
        child_size=80,
        child_overlap=10,
    )
    assert parents == []
    assert children == []
