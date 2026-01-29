from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from app.config.settings import PDF_FILES, CHROMA_DIR


def ingest_documents():
    docs = []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    for domain, path in PDF_FILES.items():
        loader = PyPDFLoader(path)
        pages = loader.load()

        for page in pages:
            page.metadata["domain"] = domain

        chunks = splitter.split_documents(pages)
        docs.extend(chunks)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectordb = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=CHROMA_DIR
    )

    vectordb.persist()
    print("All PDFs ingested into single ChromaDB!")


if __name__ == "__main__":
    ingest_documents()
