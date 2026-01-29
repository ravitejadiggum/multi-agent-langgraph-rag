from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from app.config.settings import CHROMA_DIR


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectordb = Chroma(
    persist_directory=CHROMA_DIR,
    embedding_function=embeddings
)


def get_retriever(domain: str):
    return vectordb.as_retriever(
        search_kwargs={
            "k": 3,
            "filter": {"domain": domain}
        }
    )
