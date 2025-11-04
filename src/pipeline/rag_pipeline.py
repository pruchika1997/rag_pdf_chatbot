# src/pipeline/rag_pipeline.py
"""
RAG Pipeline
------------
Combines PDF loader, embedding generator, FAISS retriever, and a simple LLM interface
to answer user questions from PDF documents.
"""

import os
from src.pdf_loader.loader import PDFLoader
from src.embeddings.embedder import EmbeddingGenerator
from src.retriever.retriever import FAISSVectorStore
from transformers import pipeline


class RAGPipeline:
    def __init__(self, pdf_path: str, index_path: str = "faiss_index.bin"):
        """
        Initialize the full RAG pipeline.

        Args:
            pdf_path: Path to the input PDF document.
            index_path: Optional FAISS index file path for persistence.
        """
        self.pdf_path = pdf_path
        self.index_path = index_path
        self.embedder = EmbeddingGenerator()
        self.vector_store = FAISSVectorStore(embedding_dim=384, persist_path=index_path)

        # Initialize a lightweight open-source LLM
        print("🤖 Loading text-generation model (gpt2)...")
        self.llm = pipeline("text-generation", model="gpt2")

    def build_knowledge_base(self):
        """Extracts text from the PDF, chunks it, embeds, and stores it in FAISS."""
        print(f"📘 Loading and embedding PDF: {self.pdf_path}")
        pdf_loader = PDFLoader()
        chunks = pdf_loader.load_and_chunk(self.pdf_path)

        print(f"🔹 Generating embeddings for {len(chunks)} chunks...")
        embeddings = self.embedder.get_embeddings(chunks)
        self.vector_store.add_embeddings(embeddings, chunks)
        self.vector_store.save_index()

        print(f"✅ Knowledge base created with {len(chunks)} chunks.")

    def answer_question(self, query: str, top_k: int = 3):
        """Retrieves top_k relevant chunks and generates an answer using the LLM."""
        print(f"\n💬 Query: {query}")
        query_embedding = self.embedder.get_embedding(query)
        retrieved = self.vector_store.search(query_embedding, top_k=top_k)

        if not retrieved:
            print("⚠️ No relevant context found.")
            return

        context = "\n".join([chunk for chunk, _ in retrieved])
        prompt = (
            f"Answer the question based on the context below:\n\n"
            f"{context}\n\n"
            f"Question: {query}\nAnswer:"
        )

        print("\n🤖 Generating answer...\n")
        response = self.llm(prompt, max_length=200, num_return_sequences=1)
        print(response[0]["generated_text"])


# --- Quick standalone test ---
if __name__ == "__main__":
    # Ensure you are running this from the project root:
    # python -m src.pipeline.rag_pipeline
    pdf_path = "data/sample.pdf"

    rag = RAGPipeline(pdf_path)
    rag.build_knowledge_base()
    rag.answer_question("What is the purpose of this document?")
