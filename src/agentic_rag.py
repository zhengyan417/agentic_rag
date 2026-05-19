import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import yaml
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from .crag_router import external_search
from .data_ingestion import (
    IngestionConfig,
    ingest,
    load_bm25,
    load_children,
    load_vector_store,
)
from .query_rewriter import QueryRewriter, RewriteResult
from .retriever import HybridRetriever


@dataclass # 数据类
class RAGConfig: # RAG配置
    project_name: str # 项目名
    vertical_domain: str # 垂直领域名称
    data_dir: Path # 数据路径
    index_dir: Path # 索引目录的路径
    embedding_model: str # 词嵌入模型
    reranker_model: str # 重排序模型
    top_k_vector: int # 向量查询的topk
    top_k_bm25: int # BM25搜索的向量
    fusion_rrf_k: int
    bm25_weight: float # BM25的权重
    vector_weight: float # 向量搜索的权重
    rerank_max_candidates: int # 重排序后最大的候选数
    rerank_threshold: float # 重排序的阈值
    low_conf_threshold: float # 置信度阈值
    external_provider: str # 外部搜索提供商
    external_top_k: int # 外部所搜个数
    llm_model: str # llm模型名
    llm_base_url: str # llm服务base url

    @staticmethod
    def from_yaml(path: Path) -> "RAGConfig": # 方法名为 from_yaml，接收一个路径对象，返回一个 RAGConfig 类的实例
        # 读取路径指向的文件内容，解析 YAML 格式字符串为 Python 字典对象
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) # 使用 safe_load 确保反序列化安全，指定 utf-8 编码读取文件

        # 相对路径按"项目根目录"（config 所在目录的父目录）解析，保证不依赖运行时 CWD
        project_root = path.resolve().parent.parent

        def _resolve(p: str) -> Path:
            pp = Path(p)
            return pp if pp.is_absolute() else (project_root / pp).resolve()

        # 创建并返回一个新的 RAGConfig 实例，将 YAML 中的配置数据映射到类的构造函数参数中
        return RAGConfig( # 调用 RAGConfig 的初始化方法构建配置对象
            project_name=cfg["project_name"], # 从配置字典中提取项目名称
            vertical_domain=cfg["vertical_domain"], # 从配置字典中提取垂直领域名称
            data_dir=_resolve(cfg["data_dir"]), # 数据目录：支持相对/绝对路径
            index_dir=_resolve(cfg["index_dir"]), # 索引目录：支持相对/绝对路径
            embedding_model=cfg["embedding_model"], # 从配置字典中提取嵌入模型名称
            reranker_model=cfg["reranker_model"], # 从配置字典中提取重排序模型名称
            top_k_vector=cfg["top_k"]["vector"], # 从嵌套的 top_k 配置中提取向量检索的召回数量
            top_k_bm25=cfg["top_k"]["bm25"], # 从嵌套的 top_k 配置中提取 BM25 检索的召回数量
            fusion_rrf_k=cfg["fusion"]["rrf_k"], # 从嵌套的 fusion 配置中提取 RRF (倒数排名融合) 的参数 k
            bm25_weight=cfg["fusion"]["bm25_weight"], # 从嵌套的 fusion 配置中提取 BM25 结果的权重
            vector_weight=cfg["fusion"]["vector_weight"], # 从嵌套的 fusion 配置中提取向量检索结果的权重
            rerank_max_candidates=cfg["rerank"]["max_candidates"], # 从嵌套的 rerank 配置中提取进入重排序阶段的最大候选文档数
            rerank_threshold=cfg["rerank"]["score_threshold"], # 从嵌套的 rerank 配置中提取重排序分数的阈值
            low_conf_threshold=cfg["crag"]["low_confidence_threshold"], # 从嵌套的 crag 配置中提取低置信度判断的阈值
            external_provider=cfg["crag"]["external_search_provider"], # 从嵌套的 crag 配置中提取外部搜索服务提供商的名称
            external_top_k=cfg["crag"]["external_top_k"], # 从嵌套的 crag 配置中提取外部搜索的召回数量
            llm_model=cfg["llm"]["model"], # 从嵌套的 llm 配置中提取大语言模型的名称
            llm_base_url=cfg["llm"].get("model_url", "https://api.openai.com/v1"), # LLM 服务地址，默认 OpenAI
        )


class AgenticRAG:
    """
    Full agentic RAG pipeline:
    - query rewrite (multi-query + HyDE + step-back) # 查询改写(多种查询 + 假设改写)
    - hybrid dense/sparse retrieval with fusion # 多种融合检索方式(向量、BM25)
    - cross-encoder rerank + dynamic confidence # 重排序 + 置信度
    - CRAG fallback to external search # 外部搜索
    - answer generation with self-critique # 对答案自我审视
    """

    def __init__(self, config_path: Path): # 初始化
        self.config = RAGConfig.from_yaml(config_path) # 获取配置参数

        ingestion_cfg = IngestionConfig( # 获取数据注入配置
            data_dir=self.config.data_dir,
            index_dir=self.config.index_dir,
            embedding_model=self.config.embedding_model,
        )

        # Build or load indexes
        if not (self.config.index_dir / "faiss_index").exists(): # 如果索引没有加载
            ingest(ingestion_cfg) # 构建索引

        self.vector_store = load_vector_store(ingestion_cfg) # 加载向量数据库
        self.bm25, self.cleaned_texts = load_bm25(self.config.index_dir) # 加载BM25
        self.children = load_children(self.config.index_dir) # 加载子文档切块

        # 兼容 OpenAI / DeepSeek / 其它 OpenAI 兼容网关：
        # - base_url 优先从 OPENAI_BASE_URL 读取，其次取 config.yaml 中的 llm.model_url
        # - api_key 优先取 OPENAI_API_KEY，其次取 DEEPSEEK_API_KEY
        base_url = os.environ.get("OPENAI_BASE_URL") or self.config.llm_base_url
        api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "未检测到 LLM API Key。请在 .env 中设置 OPENAI_API_KEY，或导出 OPENAI_API_KEY / DEEPSEEK_API_KEY 环境变量。"
            )
        self.llm = ChatOpenAI(
            model=self.config.llm_model,
            base_url=base_url,
            api_key=api_key,
        )  # 构建大语言模型
        self.rewriter = QueryRewriter(self.llm) # 构建查询改写模块
        self.retriever = HybridRetriever( 
            vector_store=self.vector_store,
            bm25=self.bm25,
            cleaned_texts=self.cleaned_texts,
            children=self.children,
            fusion_k=self.config.fusion_rrf_k,
            bm25_weight=self.config.bm25_weight,
            vector_weight=self.config.vector_weight,
            top_k_vector=self.config.top_k_vector,
            top_k_bm25=self.config.top_k_bm25,
            rerank_model=self.config.reranker_model,
            rerank_max_candidates=self.config.rerank_max_candidates,
        ) # 构建检索模块

    @staticmethod
    def _context_window(reranked: List[Tuple[Document, float]], limit: int = 5) -> List[Document]:
        return [doc for doc, _ in reranked[:limit]]  # 从打分好的文档中获取limit个模块

    def _score_confidence(self, reranked: List[Tuple[Document, float]]) -> float:
        return reranked[0][1] if reranked else 0.0 # 获取文档的置信度

    def _generate_answer(self, question: str, contexts: List[Document]) -> str:
        context_text = "\n\n".join(
            [f"[{i}] {doc.metadata.get('source','local')} :: {doc.page_content[:1000]}" for i, doc in enumerate(contexts)]
        )
        prompt = (
            "你是半导体与AI市场情报分析师，基于下方检索到的证据回答问题，保持专业、可溯源。\n"
            "若证据不足，直接说明“检索信号不足”。\n\n"
            f"问题：{question}\n\n证据：\n{context_text}\n\n"
            "请输出：\n- 直接答案（不超过150字）\n- 支撑要点（列出证据片段编号）\n- 置信度0-1"
        )
        return self.llm.invoke(prompt).content.strip()

    def _self_critique(self, answer: str, contexts: List[Document]) -> str:
        context_titles = ", ".join({doc.metadata.get('source', '') for doc in contexts})
        prompt = (
            "作为质量审计员，请快速检查下面的回答是否被证据充分支持，指出潜在漏洞或偏差。"
            f"\n回答：{answer}\n证据来源：{context_titles}\n"
            "输出“OK”或列出需要补强的点。"
        )
        return self.llm.invoke(prompt).content.strip()

    def _crag_route(self, question: str, base_reranked: List[Tuple[Document, float]]):
        top_score = self._score_confidence(base_reranked)
        if top_score >= self.config.low_conf_threshold:
            return base_reranked, False

        try:
            external_docs = external_search(
                question, provider=self.config.external_provider, top_k=self.config.external_top_k
            )
        except Exception as e:
            return base_reranked, False

        # Merge external docs and rerank
        merged_candidates = [doc for doc, _ in base_reranked] + external_docs
        reranked = self.retriever.rerank(question, merged_candidates)
        return reranked, True

    def run(
        self,
        question: str,
        *,
        use_rewrite: bool = True,
        search_mode: str = "hybrid",
        enable_rerank: bool = True,
    ) -> Dict:
        rewrite: RewriteResult
        if use_rewrite: # 查询改写
            rewrite = self.rewriter.rewrite(question)
        else:
            rewrite = RewriteResult(original=question, multi_queries=[], hyde_doc=question, step_back=question)

        candidates = self.retriever.retrieve(rewrite, mode=search_mode) # 检索
        reranked = self.retriever.rerank(question, candidates, enable=enable_rerank) # 重排序
        reranked, used_external = self._crag_route(question, reranked) # 检查是否需要使用外部搜索补充

        contexts = self._context_window(reranked) # 上下文
        answer = self._generate_answer(question, contexts) # 答案
        critique = self._self_critique(answer, contexts) # 质量审计结果

        low_conf = self._score_confidence(reranked) < self.config.rerank_threshold # 置信度是否过低

        return {
            "question": question,
            "rewrite": rewrite,
            "used_external": used_external,
            "contexts": contexts,
            "answer": answer,
            "critique": critique,
            "low_confidence": low_conf,
        }


def bootstrap(config_path: str = "./config/config.yaml") -> AgenticRAG:
    path_obj = Path(config_path)
    if not path_obj.is_absolute():
        path_obj = Path(__file__).resolve().parent.parent / path_obj
    return AgenticRAG(path_obj)