import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

PDF_FILES = {
    "finance": "data/finance.pdf",
    "health": "data/health.pdf",
    "motogp": "data/motogp.pdf",
    "sports": "data/sports.pdf",
    "tech": "data/systems.pdf",
}

CHROMA_DIR = "./chromadb_store"
