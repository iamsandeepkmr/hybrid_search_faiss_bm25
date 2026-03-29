from rank_bm25 import BM25Okapi
from utils.preprocessing import tokenize_text

class BM25Search:
    def __init__(self, documents): # Initialize BM25 with the documents.
        self.tokenized_docs = [tokenize_text(doc) for doc in documents]
        self.bm25 = BM25Okapi(self.tokenized_docs)

    def score(self, query): # Score the query against the BM25 index.
        tokenized_query = tokenize_text(query)
        return self.bm25.get_scores(tokenized_query)
