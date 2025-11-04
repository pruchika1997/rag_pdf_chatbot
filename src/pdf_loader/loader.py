# src/pdf_loader/loader.py
"""
PDF Loader Module
-----------------
Loads PDF documents and splits them into small, meaningful text chunks
for embedding and retrieval in the RAG pipeline.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from PyPDF2 import PdfReader
from typing import List
import os


class PDFLoader:
    """Handles reading and chunking of PDF text."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 100):
        """
        Args:
            chunk_size: Number of characters per chunk.
            chunk_overlap: Overlap between consecutive chunks.
        """
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )

    def load_pdf(self, file_path: str) -> str:
        """Extracts all text from a given PDF file."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"❌ PDF file not found: {file_path}")

        pdf_reader = PdfReader(file_path)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() or ""
        return text.strip()

    def chunk_text(self, text: str) -> List[str]:
        """Splits extracted text into overlapping chunks."""
        chunks = self.text_splitter.split_text(text)
        return [chunk.strip() for chunk in chunks if chunk.strip()]

    def load_and_chunk(self, file_path: str) -> List[str]:
        """Convenience method: loads a PDF and returns text chunks."""
        full_text = self.load_pdf(file_path)
        return self.chunk_text(full_text)


# --- Quick standalone test ---
if __name__ == "__main__":
    import pathlib

    # Path to any sample PDF in your 'data' folder
    sample_pdf = pathlib.Path(__file__).parent.parent.parent / "data" / "sample.pdf"

    loader = PDFLoader(chunk_size=800, chunk_overlap=100)

    try:
        chunks = loader.load_and_chunk(str(sample_pdf))
        print(f"✅ Loaded and chunked {len(chunks)} text chunks from PDF.")
        print("\nFirst chunk preview:\n", chunks[0][:500])
    except FileNotFoundError:
        print("⚠️ Please add a sample PDF to the 'data/' folder named 'sample.pdf'.")
