from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

import nltk
from nltk.tokenize import sent_tokenize

from app.config.settings import PDF_FILES, CHROMA_DIR

# Download tokenizer once
nltk.download("punkt")

# Embedding model (fast + good)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Optimized sentence chunking (larger chunks → fewer embeddings)
def sentence_chunks(text: str, max_sentences=12):
    sentences = sent_tokenize(text)
    chunks = []

    for i in range(0, len(sentences), max_sentences):
        chunk = " ".join(sentences[i:i + max_sentences])
        chunks.append(chunk)

    return chunks


def ingest_pdfs():
    print("\nStarting Optimized PDF Ingestion...\n")

    all_texts = []
    all_metadatas = []

    for domain, pdf_path in PDF_FILES.items():
        print(f" Loading PDF: {domain} → {pdf_path}")

        loader = PyPDFLoader(pdf_path)
        pages = loader.load()

        for page in pages:
            chunks = sentence_chunks(page.page_content)

            for chunk in chunks:
                all_texts.append(chunk)
                all_metadatas.append({"domain": domain})

    print(f"\n Total chunks created: {len(all_texts)}")

    # Create Chroma DB
    vectordb = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings
    )

    # Batch insertion (fast + avoids memory crash)
    batch_size = 100
    for i in range(0, len(all_texts), batch_size):
        print(f"Storing batch {i} → {i + batch_size}")

        vectordb.add_texts(
            texts=all_texts[i:i + batch_size],
            metadatas=all_metadatas[i:i + batch_size]
        )

    print("\n Ingestion Completed Successfully!")
    print(" ChromaDB stored at:", CHROMA_DIR)


if __name__ == "__main__":
    ingest_pdfs()
