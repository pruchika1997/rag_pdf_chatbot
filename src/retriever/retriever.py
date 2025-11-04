# src/retriever/retriever.py
"""
Retriever Module
----------------
Stores and retrieves embeddings using FAISS for semantic search.
Supports both in-memory and persistent storage.
"""

import os
import faiss
import numpy as np
from typing import List, Tuple


class FAISSVectorStore:
    """Handles vector storage and similarity search using FAISS."""

    def __init__(self, embedding_dim: int = 384, persist_path: str = None):
        """
        Args:
            embedding_dim: Dimension of embeddings (MiniLM has 384).
            persist_path: Optional path to save/load FAISS index.
        """
        self.embedding_dim = embedding_dim
        self.persist_path = persist_path or "faiss_index.bin"

        # Create an empty FAISS index (L2 similarity)
        self.index = faiss.IndexFlatL2(embedding_dim)
        self.documents = []  # To keep the original text chunks

        # Load saved index if it exists
        if os.path.exists(self.persist_path):
            self.load_index()

    def add_embeddings(self, embeddings: List[List[float]], docs: List[str]):
        """Add embeddings + corresponding text chunks."""
        vectors = np.array(embeddings).astype("float32")
        self.index.add(vectors)
        self.documents.extend(docs)

    def search(self, query_embedding: List[float], top_k: int = 3) -> List[Tuple[str, float]]:
        """Return top_k most similar text chunks for the query."""
        query_vector = np.array([query_embedding]).astype("float32")
        distances, indices = self.index.search(query_vector, top_k)

        results = []
        for idx, dist in zip(indices[0], distances[0]):
            if 0 <= idx < len(self.documents):
                results.append((self.documents[idx], float(dist)))
        return results

    def save_index(self):
        """Save FAISS index to disk (persistent storage)."""
        faiss.write_index(self.index, self.persist_path)
        print(f"💾 FAISS index saved to {self.persist_path}")

    def load_index(self):
        """Load FAISS index from disk."""
        self.index = faiss.read_index(self.persist_path)
        print(f"📂 Loaded existing FAISS index from {self.persist_path}")

# --- Quick standalone test ---
# --- Quick standalone test ---
if __name__ == "__main__":
    import os, sys
    # Add the project root to sys.path dynamically
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from src.embeddings.embedder import EmbeddingGenerator


    print("🔹 Testing FAISS vector store...")

    docs = [
        "Machine learning enables computers to learn from data.",
        "Natural language processing deals with text and language.",
        "Deep learning uses neural networks with many layers."
    ]

    embedder = EmbeddingGenerator()
    embeddings = embedder.get_embeddings(docs)

    store = FAISSVectorStore(embedding_dim=len(embeddings[0]))
    store.add_embeddings(embeddings, docs)

    query = "What is NLP?"
    query_embedding = embedder.get_embedding(query)
    results = store.search(query_embedding, top_k=2)

    print("\n🔍 Top search results:")
    for text, score in results:
        print(f"- ({score:.4f}) {text}")
