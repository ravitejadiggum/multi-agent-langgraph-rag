from dotenv import load_dotenv
import os
from langchain_groq import ChatGroq

load_dotenv()

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

def router(state):
    query = state["query"]

    prompt = f"""
    You are a router agent.

    Decide the domain for this query:

    Domains:
    finance, health, tech, motogp, sports

    Reply ONLY with one word.

    Query: {query}
    """

    domain = llm.invoke(prompt).content.strip().lower()

    return {"domain": domain}
