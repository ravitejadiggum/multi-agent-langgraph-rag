import os
import json

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer

from langchain_community.document_loaders import PyPDFLoader


# Download required NLTK data
nltk.download("punkt")
nltk.download("stopwords")


DOMAIN_PDFS = {
    "finance": "data/finance.pdf",
    "health": "data/health.pdf",
    "tech": "data/systems.pdf",
    "sports": "data/sports.pdf",
    "motogp": "data/motogp.pdf"
}

OUTPUT_FILE = "app/nlp/domain_keywords.json"


def extract_keywords_tfidf(text, top_n=10):
    """
    Extract top keywords using TF-IDF scoring
    """

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=top_n
    )

    tfidf_matrix = vectorizer.fit_transform([text])
    keywords = vectorizer.get_feature_names_out()

    return list(keywords)


def extract_domain_keywords():
    domain_words = {}

    print("\nExtracting Domain Keywords Automatically using TF-IDF...\n")

    for domain, path in DOMAIN_PDFS.items():
        print(f" Processing {domain} PDF → {path}")

        loader = PyPDFLoader(path)
        docs = loader.load()

        full_text = "\n".join([doc.page_content for doc in docs])

        # Extract top TF-IDF keywords
        key_terms = extract_keywords_tfidf(full_text, top_n=10)

        domain_words[domain] = key_terms

        print(f" Extracted Keywords for {domain}: {key_terms}\n")

    # Ensure folder exists
    os.makedirs("app/nlp", exist_ok=True)

    # Save to JSON
    with open(OUTPUT_FILE, "w") as f:
        json.dump(domain_words, f, indent=4)

    print(" Domain Keywords Stored Successfully!")
    print(f"Saved at: {OUTPUT_FILE}")


if __name__ == "__main__":
    extract_domain_keywords()
