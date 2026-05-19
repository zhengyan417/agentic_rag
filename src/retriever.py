from collections import defaultdict
from typing import Dict, List, Tuple

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from .query_rewriter import RewriteResult


class HybridRetriever:
    """
    Fuses dense (FAISS) + sparse (BM25) retrieval, then re-ranks with a cross-encoder.
    """

    def __init__(
        self,
        vector_store: FAISS,
        bm25: BM25Okapi,
        cleaned_texts: List[str],
        children: List[Document],
        fusion_k: int = 60,
        bm25_weight: float = 0.45,
        vector_weight: float = 0.55,
        top_k_vector: int = 6,
        top_k_bm25: int = 6,
        rerank_model: str = "BAAI/bge-reranker-base",
        rerank_max_candidates: int = 12,
    ):
        self.vector_store = vector_store
        self.bm25 = bm25
        self.cleaned_texts = cleaned_texts
        self.children = children
        self.rrf_k = fusion_k
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self.top_k_vector = top_k_vector
        self.top_k_bm25 = top_k_bm25
        self.rerank_max_candidates = rerank_max_candidates
        self.reranker = CrossEncoder(rerank_model, device="cpu")

    def _doc_id(self, doc: Document, fallback_idx: int = None) -> str:
        return doc.metadata.get("child_id") or doc.metadata.get("parent_id") or f"idx_{fallback_idx}"

    def _vector_candidates(self, queries: List[str]) -> List[Document]:
        candidates: List[Document] = []
        for q in queries:
            hits = self.vector_store.similarity_search(q, k=self.top_k_vector)
            candidates.extend(hits)
        return candidates

    def _bm25_candidates(self, queries: List[str]) -> List[Tuple[int, str]]:
        ranked_indices = []
        for q in queries:
            scores = self.bm25.get_scores(q.split())
            top_indices = scores.argsort()[::-1][: self.top_k_bm25]
            ranked_indices.extend(list(top_indices))
        return ranked_indices

    def _rrf(self, dense_docs: List[Document], sparse_indices: List[int]) -> Dict[str, float]:
        scores = defaultdict(float)

        # Dense
        for rank, doc in enumerate(dense_docs):
            doc_id = self._doc_id(doc, rank)
            scores[doc_id] += self.vector_weight * (1.0 / (self.rrf_k + rank + 1))

        # Sparse
        for rank, idx in enumerate(sparse_indices):
            doc = self.children[idx]
            doc_id = self._doc_id(doc, idx)
            scores[doc_id] += self.bm25_weight * (1.0 / (self.rrf_k + rank + 1))

        return scores

    def _collect_candidates(self, doc_scores: Dict[str, float]) -> List[Document]:
        # map id -> Document (prefer dense mapping, else children list)
        pool: Dict[str, Document] = {}
        for i, child in enumerate(self.children):
            cid = self._doc_id(child, i)
            pool[cid] = child

        sorted_ids = sorted(doc_scores.items(), key=lambda kv: kv[1], reverse=True)
        docs: List[Document] = []
        for doc_id, _ in sorted_ids[: self.rerank_max_candidates]:
            if doc_id in pool:
                docs.append(pool[doc_id])
        return docs

    def retrieve(self, rewrite: RewriteResult, mode: str = "hybrid"):
        query_bundle = [rewrite.original] + rewrite.multi_queries + [rewrite.step_back, rewrite.hyde_doc]
        dense_candidates = self._vector_candidates(query_bundle)
        sparse_indices = self._bm25_candidates(query_bundle) if mode != "vector" else []
        if mode == "vector":
            return dense_candidates[: self.rerank_max_candidates]
        fusion_scores = self._rrf(dense_candidates, sparse_indices)
        candidates = self._collect_candidates(fusion_scores)
        return candidates

    def rerank(self, query: str, candidates: List[Document], enable: bool = True):
        if not enable:
            return [(doc, 0.0) for doc in candidates]
        pairs = [(query, doc.page_content) for doc in candidates]
        scores = self.reranker.predict(pairs)
        reranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return reranked
