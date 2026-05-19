from dataclasses import dataclass
from typing import List

from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI


@dataclass
class RewriteResult:
    original: str
    multi_queries: List[str]
    hyde_doc: str
    step_back: str


class QueryRewriter:
    """
    Combines Multi-Query, HyDE, and Step-Back prompting to enrich user intent.
    """

    def __init__(self, llm: ChatOpenAI, multi_query_k: int = 3):
        self.llm = llm # 大语言模型
        self.multi_query_k = multi_query_k # 生成的查询的个数
        self._multi_template = PromptTemplate(
            template=(
                "用户查询：{question}\n"
                "请生成 {k} 个等价或补充角度的检索查询，覆盖专业术语、同义说法与潜在上下游影响。"
                "每行一个查询。"
            ),
            input_variables=["question", "k"],
        )
        self._hyde_template = PromptTemplate(
            template=(
                "针对查询：{question}\n"
                "撰写一段假设性的技术摘要（200-300字），包含关键实体、数据口径和因果关系，"
                "以便用于向量检索（HyDE）。"
            ),
            input_variables=["question"],
        )
        self._step_back_template = PromptTemplate(
            template=(
                "给定用户问题：{question}\n"
                "生成一个更抽象的\"step-back\"问题，用以捕获核心信息需求，避免细枝末节。"
            ),
            input_variables=["question"],
        )

    def _llm_lines(self, prompt) -> List[str]:
        text = self.llm.invoke(prompt).content.strip()
        return [line.strip(" -•") for line in text.splitlines() if line.strip()]

    def rewrite(self, question: str) -> RewriteResult:
        multi_prompt = self._multi_template.format(question=question, k=self.multi_query_k)
        multi_queries = self._llm_lines(multi_prompt)

        hyde_prompt = self._hyde_template.format(question=question)
        hyde_doc = self.llm.invoke(hyde_prompt).content.strip()

        step_back_prompt = self._step_back_template.format(question=question)
        step_back = self.llm.invoke(step_back_prompt).content.strip()

        return RewriteResult(
            original=question,
            multi_queries=multi_queries,
            hyde_doc=hyde_doc,
            step_back=step_back,
        )

