import os
import pickle

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()
PDF_PATH = "data/data.pdf"

VECTOR_PATH = "vectorstore/faiss_index"

# 1. Load PDF
print("Loading PDF...")

loader = PyPDFLoader(PDF_PATH)
documents = loader.load()

print("Total pages:", len(documents))

# 2. Fixed-size chunking
print("Splitting documents...")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(documents)

print("Total chunks:", len(chunks))
# Save chunks for BM25 retrieval

os.makedirs("vectorstore", exist_ok=True)

with open("vectorstore/chunks.pkl", "wb") as f:
    pickle.dump(chunks, f)

print("Chunks saved successfully!")

# 3. Create embeddings
print("Creating embeddings...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# STEP 4: Fixed-size chunking

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(documents)

print("Total chunks created:", len(chunks))


# STEP 4.1: Save chunks for BM25

os.makedirs("vectorstore", exist_ok=True)

with open("vectorstore/chunks.pkl", "wb") as f:
    pickle.dump(chunks, f)


# STEP 5: Create embeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# STEP 6: Store embeddings in FAISS

vector_db = FAISS.from_documents(
    chunks,
    embeddings
)