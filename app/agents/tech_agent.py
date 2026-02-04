from dotenv import load_dotenv
from langchain_groq import ChatGroq

from app.vectordb.chroma_store import get_retriever

load_dotenv()

# Groq LLM
llm = ChatGroq(model="llama-3.1-8b-instant")


def tech_agent(query: str):
    """
    Tech Agent:
    - Retrieves Tech documents from ChromaDB
    - Answers only from context
    """

    retriever = get_retriever("tech")
    docs = retriever.invoke(query)

    if not docs:
        return "Sorry, no Tech-related information found in documents."
    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are a Tech expert assistant.
Answer ONLY using the context below.
Do NOT use outside knowledge.

Context:
{context}

Question:
{query}

Answer:
"""

    response = llm.invoke(prompt)

    return response.content.strip()
