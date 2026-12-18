
import os
import pickle
import re

import streamlit as st

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi


# =====================================
# 1. Tokenization
# =====================================

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


# =====================================
# 2. Reference Chunk Filtering
# =====================================


def is_reference_chunk(text):

    # Case 1: Detect a References heading
    match = re.search(
        r"(?im)^\s*References\s*$",
        text
    )

    if match:
        useful_content = text[:match.start()].strip()

        # Reference heading with almost no useful content
        if len(useful_content) < 100:
            return True

    # Case 2: Detect numbered reference entries
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    reference_pattern = re.compile(
        r"^\d+\.\s+.+\((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
        r"\s+\d{1,2},\s+\d{4}\)",
        re.IGNORECASE
    )

    reference_count = sum(
        bool(reference_pattern.match(line))
        for line in lines
    )

    # Two or more dated citations indicate a reference-only chunk
    if reference_count >= 2:
        return True

    return False
    return len(useful_content) < 100


# =====================================
# 3. Remove Reference Section
# =====================================

def clean_reference_text(text):
    """
    Remove the References heading and everything after it.
    """

    match = re.search(
        r"(?im)^\s*References\s*$",
        text
    )

    if match:
        return text[:match.start()].strip()

    return text.strip()


# =====================================
# 4. Clean Documents
# =====================================

def clean_documents(documents):

    cleaned_documents = []

    for doc in documents:

        text = doc.page_content

        # Remove reference-only chunks
        if is_reference_chunk(text):
            continue

        # Remove reference section from mixed chunks
        cleaned_text = clean_reference_text(text)

        # Skip empty chunks
        if not cleaned_text:
            continue

        # Create a cleaned Document
        cleaned_doc = doc.model_copy(
            update={"page_content": cleaned_text}
        )

        cleaned_documents.append(cleaned_doc)

    return cleaned_documents


# =====================================
# 5. Load and Cache Resources
# =====================================

@st.cache_resource(show_spinner="Loading retrieval resources...")
def load_resources():

    print("Loading document chunks...")

    chunks_path = "vectorstore/chunks.pkl"
    faiss_path = "vectorstore/faiss_index"

    # Check files
    if not os.path.exists(chunks_path):
        raise FileNotFoundError(
            "Document chunks not found. Run: python ingestion.py"
        )

    if not os.path.exists(faiss_path):
        raise FileNotFoundError(
            "FAISS database not found. Run: python ingestion.py"
        )

    # Load original documents
    with open(chunks_path, "rb") as f:
        original_documents = pickle.load(f)

    if not original_documents:
        raise ValueError(
            "No document chunks found. Check your PDF."
        )

    print("Original document chunks:", len(original_documents))

    # Clean documents
    documents = clean_documents(original_documents)

    if not documents:
        raise ValueError(
            "No usable document chunks found after cleaning."
        )

    print("Cleaned document chunks:", len(documents))

    # Load embedding model
    print("Loading embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Load FAISS database
    print("Loading FAISS database...")

    vector_db = FAISS.load_local(
        faiss_path,
        embeddings,
        allow_dangerous_deserialization=True
    )

    # Create BM25 index using cleaned documents
    print("Creating BM25 index...")

    tokenized_docs = [
        tokenize(doc.page_content)
        for doc in documents
    ]

    bm25 = BM25Okapi(tokenized_docs)

    print("BM25 index created successfully!")

    return documents, vector_db, bm25


# =====================================
# 6. Hybrid Search Function
# =====================================

def hybrid_search(query, top_k=5):

    # Validate question
    if not isinstance(query, str) or not query.strip():
        raise ValueError(
            "Please enter a valid search question."
        )

    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError(
            "top_k must be a positive integer."
        )

    # Load resources
    documents, vector_db, bm25 = load_resources()

    # =====================================
    # A. BM25 Keyword Search
    # =====================================

    print("\nSearching with BM25...")

    tokenized_query = tokenize(query)

    bm25_scores = bm25.get_scores(tokenized_query)

    bm25_indices = sorted(
        [
            i
            for i, score in enumerate(bm25_scores)
            if score > 0
        ],
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:top_k]

    print("BM25 search completed.")

    # =====================================
    # B. FAISS Semantic Search
    # =====================================

    print("\nSearching with FAISS...")

    faiss_results = vector_db.similarity_search_with_score(
        query,
        k=min(len(documents) + 5, top_k * 3)
    )

    # Remove reference content from FAISS results
    faiss_results = [
    (doc, distance)
    for doc, distance in faiss_results
    if not is_reference_chunk(doc.page_content)
    and clean_reference_text(doc.page_content)
    ][:top_k]

    print("\nFAISS similarity scores:")

    for doc, score in faiss_results:

        print("Score:", round(float(score), 4))
        print("Page:", doc.metadata.get("page"))
        print("Content:", doc.page_content[:150])
        print("--------------------------------")

    print("FAISS search completed.")

    # =====================================
    # C. Reciprocal Rank Fusion (RRF)
    # =====================================

    print("\nCombining results using RRF...")

    rrf_scores = {}
    doc_map = {}

    # Combine BM25 results
    for rank, index in enumerate(bm25_indices):

        doc = documents[index]

        key = (
            doc.metadata.get("page"),
            doc.page_content
        )

        doc_map[key] = doc

        rrf_scores[key] = rrf_scores.get(key, 0) + (
            1 / (60 + rank + 1)
        )

    # Combine FAISS results
    for rank, (doc, distance) in enumerate(faiss_results):

        cleaned_text = clean_reference_text(
            doc.page_content
        )

        if not cleaned_text:
            continue

        key = (
            doc.metadata.get("page"),
            cleaned_text
        )

        # Keep cleaned text in final results
        cleaned_doc = doc.model_copy(
            update={"page_content": cleaned_text}
        )

        doc_map[key] = cleaned_doc

        rrf_scores[key] = rrf_scores.get(key, 0) + (
            1 / (60 + rank + 1)
        )

    # =====================================
    # D. Sort Results
    # =====================================

    ranked_keys = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )

    results = [
        (doc_map[key], rrf_scores[key])
        for key in ranked_keys[:top_k]
    ]

    print("RRF completed successfully.")

    return results


# =====================================
# 7. Test Hybrid Retrieval
# =====================================

if __name__ == "__main__":

    question = input(
        "\nEnter your question: "
    )

    try:

        results = hybrid_search(
            question,
            top_k=5
        )

        print(
            "\n========== HYBRID SEARCH RESULTS =========="
        )

        if not results:
            print("No relevant documents found.")

        for i, (doc, score) in enumerate(results, 1):

            print(f"\nResult {i}")

            print(
                "RRF Score:",
                round(score, 5)
            )

            page = doc.metadata.get("page")

            print(
                "Page:",
                page + 1
                if isinstance(page, int)
                else "Unknown"
            )

            print("\nContent:")
            print(doc.page_content)

            print("------------------------------------------")

    except Exception as e:

        print("\nRetrieval error:", str(e))
