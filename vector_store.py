import chromadb
from chromadb.utils import embedding_functions
from config import EMBEDDING_MODEL_NAME, EMBEDDING_BASE_URL

class ChromaVectorStore:
    def __init__(self, collection_name="paper_db"):
        self.client = chromadb.PersistentClient(path="./chroma_db")
        self.ef = embedding_functions.OllamaEmbeddingFunction(
            model_name=EMBEDDING_MODEL_NAME,
            url=EMBEDDING_BASE_URL
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.ef
        )

    def add_chunks(self, chunks, batch_size=10):
        if not chunks:
            return
            
        # ================= 核心优化 =================
        # 1. 获取向量库中现有的所有 ID
        existing_data = self.collection.get(include=[]) 
        existing_ids = set(existing_data["ids"])

        # 2. 筛选出数据库中没有的、真正全新的 chunk
        new_chunks = [c for c in chunks if c["id"] not in existing_ids]

        if not new_chunks:
            print("⚡ 向量库已包含所有数据，跳过 Embedding 计算。")
            return
            
        print(f"🔄 发现 {len(new_chunks)} 个新文本块，正在计算 Embedding 并入库...")
        # ============================================

        total_chunks = len(new_chunks)
        for i in range(0, total_chunks, batch_size):
            batch = new_chunks[i: i + batch_size]
            self.collection.upsert(
                ids=[c["id"] for c in batch],
                documents=[c["text"] for c in batch],
                metadatas=[c["metadata"] for c in batch]
            )
            print(f"  - 已入库 {min(i + batch_size, total_chunks)} / {total_chunks}")

    def search(self, query, top_k=5):
        res = self.collection.query(
            query_texts=[query],
            n_results=top_k
        )
        results = []
        if not res["ids"] or not res["ids"][0]:
            return results
            
        for i in range(len(res["ids"][0])):
            results.append({
                "content": res["documents"][0][i],
                "metadata": res["metadatas"][0][i],
                "score": res["distances"][0][i]
            })
        return results