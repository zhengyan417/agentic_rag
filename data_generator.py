import argparse
import json
import random
from pathlib import Path
from typing import List

from src.agentic_rag import bootstrap


def sample_contexts(agent, k: int = 3):
    # Reuse existing children chunks from ingestion
    return random.sample(agent.children, min(k, len(agent.children)))


def build_prompt(doc_text: str, difficulty: str):
    return (
        "你是数据集构造助手，请基于提供的文档片段生成一组问答。\n"
        f"难度：{difficulty}\n"
        "要求：\n"
        "1) 提供1个问题，中文，简洁；\n"
        "2) 给出基于片段的准确答案；\n"
        "3) 标明这是直接事实题/推理融合题/反向验证题。\n"
        "请以JSON输出：{\"question\":..., \"answer\":..., \"type\":...}\n"
        f"文档片段：\n{doc_text[:1200]}"
    )


def generate_entries(agent, total: int = 120):
    llm = agent.llm
    entries: List[dict] = []

    difficulty_pool = (
        ["直接事实题"] * 60 + ["推理融合题"] * 40 + ["反向验证题"] * 20
    )
    random.shuffle(difficulty_pool)

    for i in range(total):
        contexts = sample_contexts(agent, k=3)
        merged = "\n---\n".join([c.page_content for c in contexts])
        prompt = build_prompt(merged, difficulty_pool[i % len(difficulty_pool)])
        resp = llm.invoke(prompt).content
        try:
            obj = json.loads(resp)
        except Exception:
            # fallback minimal structure
            obj = {"question": resp[:200], "answer": "", "type": "freeform"}
        obj["contexts"] = [c.page_content for c in contexts]
        entries.append(obj)
    return entries


def save_dataset(entries: List[dict], path: Path):
    path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(entries)} entries to {path}")


def main():
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Generate golden eval dataset")
    parser.add_argument("--config", default=str(project_root / "config" / "config.yaml"))
    parser.add_argument("--out", default=str(project_root / "eval_dataset.json"))
    parser.add_argument("--total", type=int, default=120)
    args = parser.parse_args()

    agent = bootstrap(args.config)
    entries = generate_entries(agent, total=args.total)
    save_dataset(entries, Path(args.out))


if __name__ == "__main__":
    main()
