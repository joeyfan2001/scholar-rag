from rank_bm25 import BM25Okapi

class BM25Retriever:
    def __init__(self):
        self.documents = []
        self.metadatas =[]
        self.tokenized_corpus =[]
        self.bm25 = None

    def add_chunks(self, chunks):
        for c in chunks:
            text = c["text"]
            tokens = text.split()
            self.documents.append(text)
            self.metadatas.append(c["metadata"])
            self.tokenized_corpus.append(tokens)
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def search(self, query, top_k=5):
        if self.bm25 is None:
            return[]
        tokenized_query = query.split()
        scores = self.bm25.get_scores(tokenized_query)
        ranked = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:top_k]
        
        results =[]
        for i in ranked:
            results.append({
                "content": self.documents[i],
                "metadata": self.metadatas[i],
                "score": scores[i]
            })
        return results


class DenseRetriever:
    def __init__(self, vector_store):
        self.vector_store = vector_store

    def search(self, query, top_k=5):
        return self.vector_store.search(query, top_k)


class HybridRetriever:
    def __init__(self, dense, bm25):
        self.dense = dense
        self.bm25 = bm25

    def search(self, query, top_k=10):
        dense_results = self.dense.search(query, top_k)
        bm25_results = self.bm25.search(query, top_k)
        
        merged = dense_results + bm25_results
        unique = {}
        # 去重逻辑：以内容作为 key 去重
        for r in merged:
            key = r["content"]
            if key not in unique:
                unique[key] = r
                
        return list(unique.values())