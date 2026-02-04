from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from app.config.settings import CHROMA_DIR


# Embedding Model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load Chroma Vector Store
vectordb = Chroma(
    persist_directory=CHROMA_DIR,
    embedding_function=embeddings
)


def get_retriever(domain: str):
    """
    Domain-specific retriever using metadata filtering.
    """

    return vectordb.as_retriever(
        search_kwargs={
            "k": 4,
            "filter": {"domain": domain}
        }
    )
