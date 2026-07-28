

import os
import re


from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.retrievers import EnsembleRetriever
# import config as config 


PDF_PATH = os.path.join(os.path.dirname(__file__), "data", "sample.pdf")
PERSIST_DIR = "./chroma"    # path for storing the vector database
COLLECTION_NAME = "cv_collection"   # name of the collection in the vector database

# Chunking
CHUNK_SIZE = 600
CHUNK_OVERLAP = 100

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
# EMBEDDING_MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'


# Load
def load_pdf(pdf_path: str):
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    print(f"[ingest] Loaded {len(docs)} page(s) from {pdf_path}")
    return docs


def clean_text(text: str) -> str:
    lines = [line.strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    return "\n".join(lines)


def clean_documents(docs):
    for doc in docs:
        doc.page_content = clean_text(doc.page_content)
    return docs


def chunk_documents(docs, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = text_splitter.split_documents(docs)
    print(f"[ingest] Split into {len(chunks)} chunks (size={chunk_size}, overlap={chunk_overlap})")
    return chunks


_embeddings = None


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        print(f"[ingest] Loading embedding model '{EMBEDDING_MODEL_NAME}' (first time only)...")
        _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    return _embeddings


raw_docs = load_pdf(PDF_PATH)
# print(raw_docs[0].page_content)
cleaned_docs = clean_documents(raw_docs)
print(cleaned_docs[0].page_content)


