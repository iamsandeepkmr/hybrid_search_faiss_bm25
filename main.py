from utils.preprocessing import load_corpus
from search.bm25_search import BM25Search
from search.faiss_search import FAISSSearch
from search.hybrid_search import HybridSearch

def main():
    # Load documents
    documents = load_corpus("data/corpus.txt")
    query = "What are treatments for kidney stones?"

    # Run BM25
    bm25 = BM25Search(documents) # Initialize BM25 with the documents.
    bm25_scores = bm25.score(query)

    # Run FAISS
    faiss_search = FAISSSearch(documents) # Initialize FAISS with the documents. 
    faiss_scores = faiss_search.score(query)

    # Combine
    hybrid = HybridSearch(bm25_scores, faiss_scores, documents) # Initialize Hybrid Search with BM25 and FAISS scores.
    results = hybrid.rank(alpha=0.5) # Rank the documents using a hybrid approach with equal weight to BM25 and FAISS scores.

    # Display results
    print("\nTop Hybrid Search Results:")
    for score, doc in results[:3]:
        print(f"- ({score:.4f}) {doc}")

if __name__ == "__main__":
    main()
