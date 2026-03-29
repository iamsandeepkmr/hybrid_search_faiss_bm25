import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

class FAISSSearch:
    def __init__(self, documents, model_name='all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)
        self.embeddings = self.model.encode(documents, convert_to_numpy=True) # Encoding documents into embeddings using SentenceTransformer.
        self.index = faiss.IndexFlatL2(self.embeddings.shape[1]) # Will use Euclidean (L2) distance for similarity search.
        self.index.add(self.embeddings) # Adding embeddings to the FAISS index. We are not stroring the index on disk, so it will be in memory only.
        self.documents = documents

    def score(self, query):
        query_embedding = self.model.encode([query])[0]
        scores = [1 - np.linalg.norm(doc_emb - query_embedding) for doc_emb in self.embeddings] # Computing similarity scores between each retrieved document and the query based on Euclidean distance, and then converting that distance into a similarity score.
        return scores
