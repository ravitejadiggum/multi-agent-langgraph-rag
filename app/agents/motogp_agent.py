from langchain_groq import ChatGroq
from app.vectordb.chroma_store import get_retriever

from dotenv import load_dotenv
import os
from langchain_groq import ChatGroq

load_dotenv()

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

def motogp_agent(query: str):
    retriever = get_retriever("motogp")
    docs = retriever.invoke(query)

    context = "\n\n".join([d.page_content for d in docs])

    prompt = f"""
    You are a MotoGP expert agent.
    Use only the context below:

    {context}

    Question: {query}
    """

  
    response_text = ""
    for chunk in llm.stream(prompt):
        print(chunk.content, end="", flush=True)
        response_text += chunk.content

    print() 
    return response_text

