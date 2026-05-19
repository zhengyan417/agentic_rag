import os
from typing import List

import requests
from langchain_core.documents import Document


def tavily_search(query: str, api_key: str, top_k: int = 5) -> List[Document]:
    resp = requests.post(
        "https://api.tavily.com/search",
        json={"api_key": api_key, "query": query, "search_depth": "advanced", "max_results": top_k},
        timeout=15,
    )
    resp.raise_for_status()
    data = resp.json()
    docs = []
    for item in data.get("results", []):
        docs.append(
            Document(
                page_content=item.get("content", ""),
                metadata={
                    "source": item.get("url"),
                    "title": item.get("title"),
                    "provider": "tavily",
                },
            )
        )
    return docs


def external_search(query: str, provider: str = "tavily", top_k: int = 5) -> List[Document]:
    if provider == "tavily":
        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            raise EnvironmentError("TAVILY_API_KEY not set; cannot trigger external search.")
        return tavily_search(query, api_key, top_k=top_k)
    raise ValueError(f"Unsupported search provider: {provider}")
