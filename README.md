# Agentic RAG · Vertical Market Intelligence

> 一个面向**高知识密度垂直领域**（半导体财报、市场报告、技术论文）的 **Agentic RAG** 系统，集成查询改写、混合检索、Cross-Encoder 精排、CRAG 外部补全与 RAGAS 自动评估闭环。

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![LangChain](https://img.shields.io/badge/LangChain-0.3-orange.svg)](https://www.langchain.com/)
[![RAGAS](https://img.shields.io/badge/RAGAS-0.1.9-purple.svg)](https://docs.ragas.io/)

---

## ✨ 亮点

不是又一个 "向量检索 + LLM" 的 demo。本项目把 **Pipeline 调度、混合检索优化、检索后处理、自动化评估闭环** 全部串起来：

| 模块 | 关键能力 |
|---|---|
| 🧠 **Query Rewriter** | Multi-Query + HyDE + Step-Back，覆盖同义改写 / 假设性文档 / 抽象问题三种意图扩展 |
| 🔀 **Hybrid Retrieval** | FAISS (BGE-M3) 稠密向量 + BM25 稀疏关键词，**RRF 倒数排名融合** |
| 📐 **Parent-Child Chunking** | 大块存储（召回）、小块检索（精度），通过 `parent_id` 元数据关联 |
| 🎯 **Cross-Encoder Rerank** | BGE-Reranker 精排 + 动态置信度阈值 |
| 🛟 **CRAG Fallback** | 检索置信度过低时触发 Tavily 外部搜索补全，仍不足则返回"信息不足" |
| 🔍 **Self-Critique** | 答案生成后再做一次质量审计，标注证据支撑情况 |
| 📊 **RAGAS Evaluation** | Context Precision / Faithfulness / Answer Relevance 三项指标 + 网格搜索 + 断点续跑 |

---

## 🏗️ 系统架构

![Architecture](assets/architecture.png)

```
User Question
     │
     ▼
┌──────────────────────────┐
│  ① Query Rewriter        │  Multi-Query · HyDE · Step-Back
└──────────────────────────┘
     │
     ▼
┌──────────────────────────┐
│  ② Hybrid Retrieval      │  FAISS  ⊕  BM25  →  RRF Fusion
└──────────────────────────┘
     │
     ▼
┌──────────────────────────┐
│  ③ Cross-Encoder Rerank  │  BGE-Reranker · 动态阈值
└──────────────────────────┘
     │
     ▼ score < threshold?
┌──────────────────────────┐
│  ④ CRAG Fallback         │  Tavily 外部搜索补全
└──────────────────────────┘
     │
     ▼
┌──────────────────────────┐
│  ⑤ Answer + Critique     │  生成 → 自反思
└──────────────────────────┘
     │
     ▼
┌──────────────────────────┐
│  ⑥ RAGAS Evaluation Loop │  指标量化 → 调参 → 回归
└──────────────────────────┘
```

---

## 🚀 快速开始

### 1. 克隆并安装依赖

```bash
git clone https://github.com/ganhejun/agentic-rag-market-intel.git
cd agentic-rag-market-intel

# 推荐使用 uv（速度更快）
uv pip install -e .

# 或者使用 pip
pip install -e .
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env，填入 OPENAI_API_KEY；如需 CRAG 外部检索，补上 TAVILY_API_KEY
```

支持任意 OpenAI 兼容网关（OpenAI / DeepSeek / Azure / 本地 vLLM），通过 `OPENAI_BASE_URL` 切换。

### 3. 运行问答

```bash
python main.py ask "Q4 2025 哪个市场贡献了收入增长的主要部分?"
```

**首次运行会自动**：解析 `data/` 下 PDF → Parent-Child 切分 → 构建 FAISS + BM25 索引并持久化到 `artifacts/`。

### 4. 运行内置评估样例

```bash
python main.py eval
```

使用 `config/config.yaml` 里 `evaluation.sample_questions` 跑一遍 RAGAS。

### 5. 网格搜索调参（可选）

```bash
python run_eval.py
```

对 `chunk_size × {vector, hybrid}` 组合做网格实验，结果写入 `eval_results.csv`，支持**断点续跑**（`eval_checkpoint.json`）。

---

## ⚙️ 配置项一览（`config/config.yaml`）

| 配置 | 默认值 | 说明 |
|---|---|---|
| `embedding_model` | `BAAI/bge-m3` | 向量模型，可换成 `bge-large-zh` 等 |
| `reranker_model` | `BAAI/bge-reranker-base` | 精排模型 |
| `top_k.vector` / `top_k.bm25` | `6 / 6` | 各路召回深度 |
| `fusion.rrf_k` | `60` | RRF 融合参数 |
| `fusion.bm25_weight` / `vector_weight` | `0.45 / 0.55` | 融合权重 |
| `rerank.score_threshold` | `0.36` | 精排置信度阈值 |
| `crag.low_confidence_threshold` | `0.42` | 触发外部搜索的阈值 |
| `crag.external_search_provider` | `tavily` | 外部检索提供方 |
| `llm.model` | `gpt-4o-mini` | 生成模型 |
| `llm.model_url` | `https://api.openai.com/v1` | 模型服务地址 |

---

## 📁 项目结构

```
agentic-rag-market-intel/
├── config/
│   └── config.yaml              # 全部超参 / 模型配置
├── data/                        # PDF 语料（半导体财报 + Attention 论文）
├── src/
│   ├── data_ingestion.py        # PDF 解析 + Parent-Child 切分 + 索引构建
│   ├── query_rewriter.py        # Multi-Query / HyDE / Step-Back
│   ├── retriever.py             # 混合检索 + RRF + Cross-Encoder 精排
│   ├── crag_router.py           # Tavily 外部搜索路由
│   ├── agentic_rag.py           # 全流程编排 + 自反思
│   └── evaluation.py            # RAGAS 评估封装
├── tests/                       # pytest 单元测试
├── assets/
│   └── architecture.png         # 架构图
├── main.py                      # CLI 入口（ask / eval）
├── run_eval.py                  # 网格搜索 + 断点续跑评估脚本
├── data_generator.py            # 评测数据集自动构造
├── eval_dataset.json            # 内置评测集（120 条 Q/A/contexts）
├── pyproject.toml
├── .env.example
├── .gitignore
├── LICENSE
└── README.md
```

---

## 🧩 技术难点与解决方案

### 难点 1：用户问题口语化、模糊化时，单次查询难以稳定召回有效上下文
**解决**：在 `query_rewriter.py` 引入 **Multi-Query**（多角度同义改写）、**HyDE**（生成假设性文档作为向量检索 query）、**Step-Back**（抽象出更上位的问题）三路并行，再合并送入检索器。

### 难点 2：单一路径检索容易"召回有噪声"或"关键词命中但语义不相关"
**解决**：组合 FAISS（稠密语义）与 BM25（稀疏词法），用 **Reciprocal Rank Fusion（RRF）** 融合排序，再用 **BGE Cross-Encoder** 做 query-doc pair 级别的精排。

### 难点 3：检索结果置信度不足时，模型容易基于不完整上下文产生幻觉
**解决**：在 `agentic_rag.py::_crag_route` 实现 **CRAG 风格**的低置信度路由——精排首位得分低于阈值时，触发 Tavily 外部搜索补充证据并重新排序；若仍不足，answer prompt 中显式标注"检索信号不足"。

### 难点 4：RAG 项目常见的"能跑通，但难量化、难复现、难调参"
**解决**：
- 接入 **RAGAS** 三项核心指标（Context Precision / Faithfulness / Answer Relevance）
- `run_eval.py` 做 `chunk_size × search_mode × rerank × rewrite` 的网格搜索
- **逐样本写日志 + checkpoint 断点续跑**，长时间评测中断后可恢复
- 实验结果落 CSV，便于横向对比

### 难点 5：父子切块在生产中常遇到"召回小块、上下文不够"的窘境
**解决**：在 `data_ingestion.py` 实现 **Parent-Document Retrieval**——存储父子两份切块，通过 `parent_id` 在小粒度检索后可灵活回溯到大块上下文。

---

## 🧪 测试

```bash
pip install -e ".[dev]"
pytest
```

测试覆盖：配置加载、Parent-Child 切分、RRF 融合、Query Rewriter 提示模板等核心逻辑。

---

## 📊 实验结果片段（参考）

`run_eval.py` 在去除 `nan` 后的均值（内置 120 条评测集）：

| 配置 | Faithfulness | AnswerRel | CtxPrecision | AvgLatency |
|---|---|---|---|---|
| chunk=512, hybrid, rerank, rewrite | ≈ 0.84 | ≈ 0.81 | ≈ **0.86** | ~ 8s |
| chunk=512, vector, rerank, rewrite | ≈ 0.79 | ≈ 0.78 | ≈ 0.80 | ~ 6s |

> 数值随 LLM 提供方、模型版本与数据集波动；请以你本地 `eval_results.csv` 为准。

---

## 🛠️ 技术栈

`Python 3.10+` · `LangChain` · `FAISS` · `rank-bm25` · `Sentence-Transformers` · `BGE-M3` · `BGE-Reranker` · `PyMuPDF` · `RAGAS` · `Tavily` · `OpenAI-compatible API` · `pytest`

---

## 📄 License

[MIT](LICENSE)

---

## 🙋 FAQ

**Q：没有 `TAVILY_API_KEY` 还能跑吗？**
A：可以。CRAG 路由在缺 key 时会捕获异常并降级为仅本地检索。

**Q：能否换成中文模型？**
A：可以。在 `config/config.yaml` 把 `embedding_model` 改为 `BAAI/bge-large-zh-v1.5`，`reranker_model` 改为 `BAAI/bge-reranker-large` 即可。

**Q：第一次运行卡在下载模型？**
A：第一次需要从 HuggingFace 拉 BGE 系列模型（约几百 MB），请保持网络畅通；后续会从本地缓存读取。
