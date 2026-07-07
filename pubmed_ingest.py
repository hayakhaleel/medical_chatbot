"""Fetch real medical literature from PubMed and load it into Weaviate.

Run:  python3 pubmed_ingest.py
Requires .env with WEAVIATE_URL, WEAVIATE_API_KEY, COHERE_API_KEY, PUBMED_API_KEY.

For each health topic below, it searches PubMed (E-utilities) for recent
review articles, downloads their abstracts, and stores them in the
'HealthArticle' collection that the chatbot searches (RAG).
"""
import os
import time
import xml.etree.ElementTree as ET

import requests
import weaviate
from dotenv import load_dotenv
from weaviate.classes.config import Configure, DataType, Property
from weaviate.classes.init import Auth

load_dotenv()

PUBMED_API_KEY = os.environ.get("PUBMED_API_KEY", "")
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
ARTICLES_PER_TOPIC = 3

TOPICS = [
    "tension headache causes prevention",
    "migraine management lifestyle",
    "sleep hygiene adults health",
    "healthy diet nutrition guidelines",
    "physical activity health benefits adults",
    "hypertension lifestyle prevention",
    "type 2 diabetes prevention lifestyle",
    "common cold treatment symptoms",
    "influenza vaccination effectiveness",
    "stress management techniques health",
    "low back pain management primary care",
    "seasonal allergies allergic rhinitis treatment",
    "sun protection skin cancer prevention",
    "depression anxiety primary care management",
    "antibiotic resistance appropriate use",
    "dehydration prevention fluid intake",
    "first aid burns management",
    "immune system lifestyle factors",
]


def esearch(topic: str, retmax: int) -> list[str]:
    """Return PubMed IDs for a topic (recent reviews with abstracts)."""
    r = requests.get(
        f"{EUTILS}/esearch.fcgi",
        params={
            "db": "pubmed",
            "term": f"{topic} AND review[pt] AND hasabstract AND 2015:2026[dp]",
            "retmax": retmax,
            "sort": "relevance",
            "retmode": "json",
            "api_key": PUBMED_API_KEY,
        },
        timeout=30,
    )
    r.raise_for_status()
    return r.json()["esearchresult"]["idlist"]


def efetch(pmids: list[str]) -> list[dict]:
    """Fetch title + abstract for a list of PubMed IDs."""
    r = requests.get(
        f"{EUTILS}/efetch.fcgi",
        params={
            "db": "pubmed",
            "id": ",".join(pmids),
            "rettype": "abstract",
            "retmode": "xml",
            "api_key": PUBMED_API_KEY,
        },
        timeout=30,
    )
    r.raise_for_status()
    root = ET.fromstring(r.text)
    out = []
    for art in root.findall(".//PubmedArticle"):
        pmid = art.findtext(".//PMID", "")
        title = "".join(art.find(".//ArticleTitle").itertext()) if art.find(".//ArticleTitle") is not None else ""
        abstract_parts = []
        for ab in art.findall(".//Abstract/AbstractText"):
            label = ab.get("Label")
            text = "".join(ab.itertext()).strip()
            abstract_parts.append(f"{label}: {text}" if label else text)
        abstract = " ".join(abstract_parts).strip()
        if title and abstract:
            out.append({"pmid": pmid, "title": title, "content": abstract[:6000]})
    return out


def main():
    if not PUBMED_API_KEY:
        print("Note: no PUBMED_API_KEY in .env — continuing at the slower rate limit.")

    print("Fetching articles from PubMed...")
    articles = []
    for topic in TOPICS:
        try:
            pmids = esearch(topic, ARTICLES_PER_TOPIC)
            time.sleep(0.15)
            if pmids:
                fetched = efetch(pmids)
                for a in fetched:
                    a["topic"] = topic
                articles.extend(fetched)
                print(f"  {topic}: {len(fetched)} articles")
            time.sleep(0.15)
        except Exception as e:  # noqa: BLE001
            print(f"  {topic}: FAILED ({e})")

    if not articles:
        raise SystemExit("No articles fetched — check your internet connection and API key.")
    print(f"\nTotal: {len(articles)} abstracts. Loading into Weaviate...")

    client = weaviate.connect_to_weaviate_cloud(
        cluster_url=os.environ["WEAVIATE_URL"],
        auth_credentials=Auth.api_key(os.environ["WEAVIATE_API_KEY"]),
        headers={"X-Cohere-Api-Key": os.environ["COHERE_API_KEY"]},
    )
    try:
        if client.collections.exists("HealthArticle"):
            print("Deleting existing 'HealthArticle' collection.")
            client.collections.delete("HealthArticle")

        client.collections.create(
            "HealthArticle",
            vector_config=Configure.Vectors.text2vec_cohere(),
            properties=[
                Property(name="title", data_type=DataType.TEXT),
                Property(name="content", data_type=DataType.TEXT),
                Property(name="pmid", data_type=DataType.TEXT),
                Property(name="topic", data_type=DataType.TEXT),
            ],
        )

        collection = client.collections.get("HealthArticle")
        with collection.batch.dynamic() as batch:
            for a in articles:
                batch.add_object(a)

        failed = collection.batch.failed_objects
        if failed:
            print(f"WARNING: {len(failed)} objects failed to import.")
        print(f"Done. Imported {len(articles) - len(failed)} PubMed abstracts.")

        res = collection.query.near_text(query="how much sleep do adults need", limit=1)
        if res.objects:
            print("Test search OK ->", res.objects[0].properties["title"][:80])
    finally:
        client.close()


if __name__ == "__main__":
    main()
