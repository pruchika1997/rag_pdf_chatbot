# 🧠 RAG PDF Chatbot

A step-by-step project for building a **Retrieval-Augmented Generation (RAG)** system that:
- Reads PDFs and answers questions from them
- Uses open-source embeddings (no API keys)
- Supports chat memory (in-memory + Redis)
- Uses persistent vector databases (FAISS, Chroma, Qdrant)

## 📦 Setup

```bash
git clone <repo-url>
cd rag_pdf_chatbot
python -m venv env
env\Scripts\activate
pip install -r requirements.txt
