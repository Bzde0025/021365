# utils/vector_store.py
import hashlib
from typing import Optional
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

class ResearchVectorStore:          #研究向量知识库，网络不好只能改用本地的sentencetransformer做embedding
    """
    基于 ChromaDB 的跨轮次研究记忆存储
    使用本地 SentenceTransformer 模型做向量化，无需网络连接。
    """
    _instance: Optional["ResearchVectorStore"] = None
    def __init__(self) -> None:
        self._client = chromadb.Client()
        # ✅ 使用本地模型，支持中英文多语言
        # paraphrase-multilingual-MiniLM-L12-v2：约 500MB，50 种语言
        # 首次运行自动下载并缓存，之后全部离线运行
        embedding_fn = SentenceTransformerEmbeddingFunction(
            model_name="paraphrase-multilingual-MiniLM-L12-v2"
        )

        self._collection = self._client.create_collection(
            name="research_memory",
            embedding_function=embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

    # ── 生命周期管理 ────────────────────────────────────────────────
    @classmethod
    def get_instance(cls) -> "ResearchVectorStore":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    @classmethod
    def reset(cls) -> None:
        cls._instance = None

    # ── 写入 ────────────────────────────────────────────────────────
    def add(self, documents: list[str], iteration: int = 0) -> int:
        if not documents:
            return 0

        new_docs, new_ids, new_meta = [], [], []
        for doc in documents:
            doc_id = hashlib.md5(doc.encode("utf-8")).hexdigest()
            if self._collection.get(ids=[doc_id])["ids"]:
                continue
            new_docs.append(doc)
            new_ids.append(doc_id)
            new_meta.append({"iteration": iteration})

        if new_docs:
            self._collection.add(
                documents=new_docs,
                ids=new_ids,
                metadatas=new_meta,
            )

        return len(new_docs)

    # ── 查询 ────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        n_results: int = 5,
        min_similarity: float = 0.70,
    ) -> list[str]:
        total = self.count()
        if total == 0:
            return []
        result = self._collection.query(
            query_texts=[query],
            n_results=min(n_results, total),
            include=["documents", "distances"],
        )

        return [
            doc
            for doc, dist in zip(
                result["documents"][0], result["distances"][0]
            )
            if (1 - dist) >= min_similarity
        ]

    def is_near_duplicate(self, document: str, threshold: float = 0.92) -> bool:
        if self.count() == 0:
            return False

        result = self._collection.query(
            query_texts=[document],
            n_results=1,
            include=["distances"],
        )

        distances = result["distances"][0]
        if not distances:
            return False

        return (1 - distances[0]) >= threshold

    def count(self) -> int:
        return self._collection.count()