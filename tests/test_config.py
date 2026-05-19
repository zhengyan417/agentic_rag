"""Tests for RAGConfig YAML loading and path resolution."""
from pathlib import Path

import pytest
import yaml

from src.agentic_rag import RAGConfig


def _write_config(tmp_path: Path, overrides: dict | None = None) -> Path:
    base = {
        "project_name": "test_proj",
        "vertical_domain": "test",
        "data_dir": "data",
        "index_dir": "artifacts",
        "embedding_model": "fake/embed",
        "reranker_model": "fake/rerank",
        "top_k": {"vector": 5, "bm25": 5},
        "fusion": {"rrf_k": 60, "bm25_weight": 0.4, "vector_weight": 0.6},
        "rerank": {"max_candidates": 10, "score_threshold": 0.3},
        "crag": {
            "low_confidence_threshold": 0.4,
            "external_search_provider": "tavily",
            "external_top_k": 5,
        },
        "evaluation": {"sample_questions": [], "metrics": []},
        "llm": {"model": "gpt-test", "model_url": "https://example.com/v1"},
    }
    if overrides:
        base.update(overrides)
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    cfg_path = cfg_dir / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(base), encoding="utf-8")
    return cfg_path


def test_from_yaml_resolves_relative_paths(tmp_path):
    cfg_path = _write_config(tmp_path)
    cfg = RAGConfig.from_yaml(cfg_path)

    # data_dir 应该相对于 project_root（= cfg_path.parent.parent = tmp_path）解析
    assert cfg.data_dir == (tmp_path / "data").resolve()
    assert cfg.index_dir == (tmp_path / "artifacts").resolve()


def test_from_yaml_keeps_absolute_paths(tmp_path):
    abs_data = (tmp_path / "absolute_data").resolve()
    cfg_path = _write_config(tmp_path, {"data_dir": str(abs_data)})
    cfg = RAGConfig.from_yaml(cfg_path)
    assert cfg.data_dir == abs_data


def test_from_yaml_loads_numeric_params(tmp_path):
    cfg_path = _write_config(tmp_path)
    cfg = RAGConfig.from_yaml(cfg_path)
    assert cfg.top_k_vector == 5
    assert cfg.bm25_weight == pytest.approx(0.4)
    assert cfg.vector_weight == pytest.approx(0.6)
    assert cfg.rerank_threshold == pytest.approx(0.3)
    assert cfg.low_conf_threshold == pytest.approx(0.4)


def test_from_yaml_defaults_llm_base_url(tmp_path):
    cfg_path = _write_config(tmp_path, {"llm": {"model": "x"}})
    cfg = RAGConfig.from_yaml(cfg_path)
    assert cfg.llm_base_url == "https://api.openai.com/v1"
