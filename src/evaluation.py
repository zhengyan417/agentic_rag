from typing import List

import pandas as pd
from ragas import evaluate
from ragas.metrics import answer_relevancy, context_precision, faithfulness

from .agentic_rag import AgenticRAG


def build_eval_dataset(agent: AgenticRAG, questions: List[str]) -> pd.DataFrame:
    rows = []
    for q in questions:
        result = agent.run(q)
        rows.append(
            {
                "question": q,
                "answer": result["answer"],
                "contexts": [doc.page_content for doc in result["contexts"]],
                "ground_truth": "",  # optional, left blank
            }
        )
    return pd.DataFrame(rows)


def run_ragas(agent: AgenticRAG, questions: List[str]):
    """
    Evaluate the pipeline on a small in-house set using RAGAS metrics required by the spec.
    """
    df = build_eval_dataset(agent, questions)
    result = evaluate(
        dataset=df,
        metrics=[context_precision, faithfulness, answer_relevancy],
    )
    return result
