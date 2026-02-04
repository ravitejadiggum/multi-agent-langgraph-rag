from dotenv import load_dotenv
from langchain_groq import ChatGroq

from app.vectordb.chroma_store import get_retriever

load_dotenv()

#  Groq LLM
llm = ChatGroq(model="llama-3.1-8b-instant")


def finance_agent(query: str):
    """
    Finance Agent:
    - Retrieves Finance documents from ChromaDB
    - Answers only from context
    """

    retriever = get_retriever("finance")
    docs = retriever.invoke(query)

    if not docs:
        return "Sorry, no Finance-related information found in documents."
    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are a Finance expert assistant.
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
