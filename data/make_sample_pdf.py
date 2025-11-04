# data/make_sample_pdf.py
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import os

# Ensure the 'data' folder exists
os.makedirs("data", exist_ok=True)

file_path = os.path.join("data", "sample.pdf")

c = canvas.Canvas(file_path, pagesize=letter)
c.setFont("Helvetica", 12)

text = """This is a sample PDF for testing your RAG PDF chatbot.

Retrieval-Augmented Generation (RAG) is a technique that combines
information retrieval with generative AI. It allows language models
to access and use external knowledge sources, such as documents or
databases, to generate more accurate and factual responses.

The pipeline includes:
1. Loading and chunking documents.
2. Generating embeddings.
3. Storing vectors in a database.
4. Retrieving relevant chunks for user queries.
5. Using an LLM to answer based on retrieved context.
"""

for i, line in enumerate(text.splitlines()):
    c.drawString(72, 750 - (i * 15), line)

c.save()

print(f"✅ Sample PDF created successfully at: {file_path}")
