import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import logging
import warnings

# Avoid optional torchvision dependency issues for text models
os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
# Disable misc transformer advisory logs
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=UserWarning, module="torchvision")

import fitz  # PyMuPDF
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi


@dataclass
class IngestionConfig:
    data_dir: Path
    index_dir: Path
    embedding_model: str
    parent_chunk_size: int = 1200
    parent_chunk_overlap: int = 150
    child_chunk_size: int = 320
    child_chunk_overlap: int = 60


def _load_pdf(path: Path) -> str: # 加载PDG文件
    """Read full text from a PDF using PyMuPDF."""
    doc = fitz.open(path)
    pages = []
    for page in doc:
        pages.append(page.get_text())
    return "\n".join(pages)


def load_corpus(data_dir: Path) -> List[Document]: # 加载所有PDF文件
    """Load all PDF files under data_dir into LangChain Documents with metadata."""
    docs: List[Document] = [] # 存储文件列表
    for pdf_path in data_dir.glob("*.pdf"): # 获取所有pdf文件
        text = _load_pdf(pdf_path) # 得到文本
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": str(pdf_path),
                    "filename": pdf_path.name,
                    "vertical": "semiconductor_market_intel",
                },
            )
        )
    if not docs:
        raise FileNotFoundError(f"No PDFs found in {data_dir}")
    return docs

# 父子文档切分(Small-to-Big)
def parent_child_split(
    documents: List[Document],
    parent_size: int,
    parent_overlap: int,
    child_size: int,
    child_overlap: int,
) -> Tuple[List[Document], List[Document]]:
    """
    Implement Parent-Document Retrieval:
    - large parent chunks stored for recall,
    - smaller child chunks retrieved for precision, with parent_id linkage.
    """
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=parent_size,
        chunk_overlap=parent_overlap,
        length_function=len,
        separators=["\n\n", "\n", "。", "；", "，", " "],
    ) # 切分父文档
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=child_size,
        chunk_overlap=child_overlap,
        length_function=len,
        separators=["\n\n", "\n", "。", "；", "，", " "],
    ) # 切分子文档

    parents: List[Document] = []
    children: List[Document] = []

    for doc in documents:
        parent_chunks = parent_splitter.split_documents([doc])
        for idx, parent in enumerate(parent_chunks):
            parent_id = f"{parent.metadata.get('filename', 'doc')}_p{idx}"
            parent.metadata["parent_id"] = parent_id
            parents.append(parent)

            child_chunks = child_splitter.split_documents([parent])
            for c_idx, child in enumerate(child_chunks):
                child.metadata.update(
                    {
                        "parent_id": parent_id,
                        "child_id": f"{parent_id}_c{c_idx}",
                    }
                )
                children.append(child)
    return parents, children


def build_vector_store(children: List[Document], model_name: str, index_dir: Path) -> FAISS:
    """Encode child chunks and persist FAISS index."""
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name, model_kwargs={"device": "cpu"}, encode_kwargs={"normalize_embeddings": True}
    ) # 获取编码模型
    vector_store = FAISS.from_documents(children, embeddings) # 获取向量数据库
    os.makedirs(index_dir, exist_ok=True) # 创建保存文件夹
    vector_store.save_local(str(index_dir / "faiss_index")) # 保存向量数据库
    return vector_store


def build_bm25(children: List[Document], index_dir: Path) -> Tuple[BM25Okapi, List[str]]:
    """Build BM25 corpus from child chunks and persist for later reuse."""
    cleaned_texts = [doc.page_content.replace("\t", " ") for doc in children]
    tokenized_corpus = [text.split() for text in cleaned_texts]
    bm25 = BM25Okapi(tokenized_corpus)

    os.makedirs(index_dir, exist_ok=True)
    with open(index_dir / "bm25_corpus.pkl", "wb") as f:
        pickle.dump({"tokenized_corpus": tokenized_corpus, "cleaned_texts": cleaned_texts}, f)
    return bm25, cleaned_texts


def ingest(config: IngestionConfig):
    """
    Complete ingestion pipeline:
    - load PDFs
    - parent-child chunking
    - vector store + BM25 build & persist
    """
    documents = load_corpus(config.data_dir) # 加载语料
    parents, children = parent_child_split(
        documents,
        parent_size=config.parent_chunk_size,
        parent_overlap=config.parent_chunk_overlap,
        child_size=config.child_chunk_size,
        child_overlap=config.child_chunk_overlap,
    ) # 父子切块
    vector_store = build_vector_store(children, config.embedding_model, config.index_dir) # 构建向量数据库
    bm25, cleaned_texts = build_bm25(children, config.index_dir) # 构建bm_25查询
    # Persist children for BM25 mapping and evaluation
    with open(config.index_dir / "children.pkl", "wb") as f:
        pickle.dump(children, f)
    return {
        "parents": parents,
        "children": children,
        "vector_store": vector_store,
        "bm25": bm25,
        "cleaned_texts": cleaned_texts,
    }


def load_vector_store(config: IngestionConfig) -> FAISS:
    embeddings = HuggingFaceEmbeddings(
        model_name=config.embedding_model, model_kwargs={"device": "cpu"}, encode_kwargs={"normalize_embeddings": True}
    )
    return FAISS.load_local(
        str(config.index_dir / "faiss_index"),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def load_bm25(index_dir: Path) -> Tuple[BM25Okapi, List[str]]:
    with open(index_dir / "bm25_corpus.pkl", "rb") as f:
        data = pickle.load(f)
    tokenized_corpus = data["tokenized_corpus"]
    cleaned_texts = data["cleaned_texts"]
    return BM25Okapi(tokenized_corpus), cleaned_texts


def load_children(index_dir: Path) -> List[Document]:
    with open(index_dir / "children.pkl", "rb") as f:
        return pickle.load(f)
