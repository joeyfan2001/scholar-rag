from sentence_transformers import CrossEncoder
from config import RERANKER_MODEL_NAME

class Reranker:
    def __init__(self, model_name=RERANKER_MODEL_NAME):
        print("🔄 加载 Reranker 模型...")
        self.model = CrossEncoder(model_name)
        print("✅ Reranker 已加载")

    def rerank(self, query, docs, top_k=4):
        if not docs:
            return []
        pairs = []
        for d in docs:
            pairs.append((query, d["content"]))
            
        scores = self.model.predict(pairs)
        for i in range(len(docs)):
            docs[i]["rerank_score"] = float(scores[i])
            
        docs = sorted(docs, key=lambda x: x["rerank_score"], reverse=True)
        return docs[:top_k]