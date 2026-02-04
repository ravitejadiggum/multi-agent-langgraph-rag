import json
import spacy
from pathlib import Path

# Load spaCy model
nlp = spacy.load("en_core_web_md")  # Better vectors

KEYWORDS_FILE = Path("app/nlp/domain_keywords.json")

with open(KEYWORDS_FILE, "r") as f:
    DOMAIN_KEYWORDS = json.load(f)


def router(state: dict):

    query = state["query"].lower()

    # Step 1: Strong Keyword Match First
    for domain, keywords in DOMAIN_KEYWORDS.items():
        for kw in keywords:
            if kw.lower() in query:
                print("Keyword Match Domain:", domain)
                return {"domain": domain}

    # Step 2: Semantic Similarity Backup
    query_doc = nlp(query)

    scores = {}
    for domain, keywords in DOMAIN_KEYWORDS.items():
        domain_doc = nlp(" ".join(keywords))
        scores[domain] = query_doc.similarity(domain_doc)

    best_domain = max(scores, key=scores.get)

    print("\nSimilarity Scores:", scores)
    print("Selected Domain:", best_domain)

    return {"domain": best_domain}
