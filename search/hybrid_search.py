from sklearn.preprocessing import MinMaxScaler
import numpy as np

class HybridSearch:
    def __init__(self, bm25_scores, faiss_scores, documents):
        self.bm25_scores = bm25_scores
        self.faiss_scores = faiss_scores
        self.documents = documents

    def rank(self, alpha=0.5):
        # Normalize
        bm25_norm = MinMaxScaler().fit_transform(np.array(self.bm25_scores).reshape(-1, 1)).flatten()
        faiss_norm = MinMaxScaler().fit_transform(np.array(self.faiss_scores).reshape(-1, 1)).flatten()

        hybrid_scores = alpha * bm25_norm + (1 - alpha) * faiss_norm
        ranked = sorted(zip(hybrid_scores, self.documents), key=lambda x: x[0], reverse=True)
        return ranked
