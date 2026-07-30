# """
# Ingestion utilities: load a PDF, clean it, chunk it, embed it into Chroma,
# and build a hybrid (BM25 + dense) retriever.

# Both the CLI pipeline (rag_chain.py, run via `python ingest.py`) and the
# Streamlit app (app.py) call into these same functions instead of
# re-implementing the pipeline — that duplication is what caused the original
# three scripts to drift out of sync (different embedding models, different
# import paths, etc).
# """

# import os
# import re


# from langchain_core.documents import Document
# from langchain_community.document_loaders import PyPDFLoader
# from langchain_community.retrievers import BM25Retriever
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_chroma import Chroma
# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_classic.retrievers import EnsembleRetriever
# # import config as config


# PDF_PATH = os.path.join(os.path.dirname(__file__), "data", "sample.pdf")

# PERSIST_DIR = "./chroma"       
 
# COLLECTION_NAME = "cv_collection"


# CHUNK_SIZE = 600
# CHUNK_OVERLAP = 100

# EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"


# # Load
# def load_pdf(pdf_path: str):
#     if not os.path.exists(pdf_path):
#         raise FileNotFoundError(f"PDF file not found: {pdf_path}")
#     loader = PyPDFLoader(pdf_path)
#     docs = loader.load()
#     print(f"[ingest] Loaded {len(docs)} page(s) from {pdf_path}")
#     return docs



# def clean_text(text: str) -> str:
#     lines = [line.strip() for line in text.split("\n")]
#     lines = [line for line in lines if line]
#     return "\n".join(lines)


# def clean_documents(docs):
#     for doc in docs:
#         doc.page_content = clean_text(doc.page_content)
#     return docs

# def chunk_documents(docs, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
#     text_splitter = RecursiveCharacterTextSplitter(
#         chunk_size=chunk_size,
#         chunk_overlap=chunk_overlap,
#         separators=["\n\n", "\n", ". ", " ", ""],
#     )
#     chunks = text_splitter.split_documents(docs)
#     print(f"[ingest] Split into {len(chunks)} chunks (size={chunk_size}, overlap={chunk_overlap})")
#     return chunks


# _embeddings = None


# def get_embeddings():
#     global _embeddings
#     if _embeddings is None:
#         print(f"[ingest] Loading embedding model '{EMBEDDING_MODEL_NAME}' (first time only)...")
#         _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
#     return _embeddings


# def build_vector_store(
#     chunks,
#     persist_dir=PERSIST_DIR,
#     collection_name = COLLECTION_NAME,
# ):
    
#     embeddings = get_embeddings()

#     vector_store = Chroma(
#         collection_name=collection_name,
#         embedding_function=embeddings,
#         persist_directory=persist_dir,
#     )

#     existing_count = vector_store._collection.count()
#     if existing_count > 0:
#         print(f"[ingest] Collection '{collection_name}' already has {existing_count} chunks — skipping embedding.")
#         return vector_store

#     vector_store.add_documents(chunks)
#     print(f"[ingest] Embedded {len(chunks)} chunks into '{collection_name}'")
#     return vector_store


# def build_hybrid_retriever(
#     vectorstore,
#     chunks,
#     top_k: int = 4,
#     bm25_weight: float = 0.5,
#     dense_weight: float = 0.5,
# ):
#     bm25_retriever = BM25Retriever.from_documents(chunks)
#     bm25_retriever.k = top_k

#     dense_retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})

#     hybrid_retriever = EnsembleRetriever(
#         retrievers=[bm25_retriever, dense_retriever],
#         weights=[bm25_weight, dense_weight],
#     )
#     return hybrid_retriever


# raw_docs = load_pdf(PDF_PATH)
# cleaned_docs = clean_documents(raw_docs)
# chunks = chunk_documents(cleaned_docs)
# vector_store = build_vector_store(chunks)
# print(f"vector store built with {len(chunks)} chunks")




"""
Ingestion utilities: load a PDF, clean it, chunk it, embed it into Chroma,
and build a hybrid (BM25 + dense) retriever.

Both the CLI pipeline (rag_chain.py, run via `python ingest.py`) and the
Streamlit app (app.py) call into these same functions instead of
re-implementing the pipeline — that duplication is what caused the original
three scripts to drift out of sync (different embedding models, different
import paths, etc).
"""

import os
import re


from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.retrievers import EnsembleRetriever
import config as config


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

def chunk_documents(docs, chunk_size: int = config.CHUNK_SIZE, chunk_overlap: int = config.CHUNK_OVERLAP):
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
        print(f"[ingest] Loading embedding model '{config.EMBEDDING_MODEL_NAME}' (first time only)...")
        _embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL_NAME)
    return _embeddings


def build_vector_store(
    chunks,
    embeddings=None,
    persist_directory: str = config.PERSIST_DIR,
    collection_name: str = config.COLLECTION_NAME,
    force_reembed: bool = False,
):
    """
    Open (or create) a Chroma collection and embed `chunks` into it.

    - force_reembed=False (default, used by the CLI pipeline): if the
      collection already has vectors, skip re-embedding and just reopen it.
    - force_reembed=True (used by the Streamlit app for a freshly uploaded
      CV): always embed the given chunks, since each upload is a new/unique
      session collection.
    """
    embeddings = embeddings or get_embeddings()

    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_directory,
    )

    existing_count = vector_store._collection.count()
    if existing_count > 0 and not force_reembed:
        print(f"[ingest] Collection '{collection_name}' already has {existing_count} chunks — skipping embedding.")
        return vector_store

    vector_store.add_documents(chunks)
    print(f"[ingest] Embedded {len(chunks)} chunks into '{collection_name}' at {persist_directory}")
    return vector_store


def bm25_preprocess(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()


def build_hybrid_retriever(
    vectorstore,
    chunks,
    k: int = config.RETRIEVAL_K,
    bm25_weight: float = config.BM25_WEIGHT,
    dense_weight: float = config.DENSE_WEIGHT,
):
    bm25_retriever = BM25Retriever.from_documents(chunks, preprocess_func=bm25_preprocess)
    bm25_retriever.k = k

    dense_retriever = vectorstore.as_retriever(search_kwargs={"k": k})

    return EnsembleRetriever(
        retrievers=[bm25_retriever, dense_retriever],
        weights=[bm25_weight, dense_weight],
    )


# Rebuild BM25 from an existing Chroma collection when chunks are NOT in memory
def rebuild_bm25_from_chroma(vectorstore, k: int = config.RETRIEVAL_K) -> BM25Retriever:
    stored = vectorstore.get(include=["documents", "metadatas"])
    docs = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(stored["documents"], stored["metadatas"])
    ]
    bm25_retriever = BM25Retriever.from_documents(docs, preprocess_func=bm25_preprocess)
    bm25_retriever.k = k
    return bm25_retriever


def build_hybrid_retriever_from_store(
    vectorstore,
    k: int = config.RETRIEVAL_K,
    bm25_weight: float = config.BM25_WEIGHT,
    dense_weight: float = config.DENSE_WEIGHT,
):
    """Same as build_hybrid_retriever, but rebuilds BM25 from Chroma instead
    of requiring chunks in memory."""
    bm25_retriever = rebuild_bm25_from_chroma(vectorstore, k=k)
    dense_retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    return EnsembleRetriever(
        retrievers=[bm25_retriever, dense_retriever],
        weights=[bm25_weight, dense_weight],
    )


# 
# End-to-end convenience pipeline

def run_ingest_pipeline(pdf_path: str = config.PDF_PATH, persist_directory: str = config.PERSIST_DIR):
    raw_docs = load_pdf(pdf_path)
    cleaned_docs = clean_documents(raw_docs)
    chunks = chunk_documents(cleaned_docs)
    vector_store = build_vector_store(chunks, persist_directory=persist_directory)
    return vector_store, chunks


def test_hybrid_retrieval(hybrid_retriever, query: str):
    print(f"\n[ingest] Hybrid (BM25 + dense) query: {query!r}")
    results = hybrid_retriever.invoke(query)
    for i, doc in enumerate(results, start=1):
        print(f"\n  --- Result {i} ---")
        print(" ", doc.page_content[:300].replace("\n", " "))
    return results


if __name__ == "__main__":
    vector_store, chunks = run_ingest_pipeline()
    retriever = build_hybrid_retriever(vector_store, chunks, k=2)

    print("\n--- Ingestion and retrieval completed successfully ---")
    print("--------------------------------")
    test_hybrid_retrieval(retriever, "Which language is the user proficient in?")
    print("--------------------------------")