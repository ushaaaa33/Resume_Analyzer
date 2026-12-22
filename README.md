📄 Resume Analyzer

A conversational RAG (Retrieval-Augmented Generation) app that lets you upload a CV/resume as a PDF and chat with a bot that answers questions about that person, in the first person, using only the content of the CV.

📌 Project Overview

Resume Analyzer ("Talk to My CV" in the UI) turns a static PDF resume into an interactive Q&A assistant.

A user uploads a PDF CV and enters the CV owner's name in a Streamlit interface.
The CV is cleaned, split into chunks, embedded, and stored in a Chroma vector store. The same chunks are also indexed with BM25.
For every question, a hybrid retriever (BM25 + vector similarity) fetches the most relevant CV chunks.
An LLM answers using only the retrieved CV context, speaking as the CV owner (e.g. "My experience includes..."). If the answer is not in the CV, the bot is instructed to say so instead of guessing.

Note: The app is a question-answering chatbot over a single CV. It does not compute ATS scores or compare resumes.





✨ Key Features
Feature	Description
PDF Resume Upload	Upload a .pdf CV through the Streamlit sidebar (st.file_uploader, PDF only)
Conversational Resume Q&A	Chat interface for asking questions about the uploaded CV
Retrieval-Augmented Generation	Answers are generated from retrieved CV chunks, not from the LLM's memory
Hybrid Retrieval	BM25 keyword search + dense vector search combined with LangChain's EnsembleRetriever (50/50 weights)
HuggingFace Embeddings	BAAI/bge-small-en-v1.5 via langchain-huggingface
ChromaDB Vector Store	One persisted Chroma collection per upload session
Context-Aware Conversations	A history-aware retriever rewrites follow-up questions into standalone queries before retrieval
Session-Based Chat History	In-memory chat history per session (InMemoryChatMessageHistory), with a Reset session button
Persona & Guardrails	System prompt answers in first person, says "I don't have that information in my CV" when context is missing, and refuses to reveal phone, address, or email
CLI Mode	ingest.py and rag_chain.py can also be run from the terminal against data/sample.pdf




🛠️ Technology Stack
Category	Technology
Programming Language	Python (3.13+, see pyproject.toml)
Frontend	Streamlit
LLM Framework	LangChain (langchain, langchain-core, langchain-classic, langchain-community)
Vector Database	ChromaDB (langchain-chroma)
Embedding Model	BAAI/bge-small-en-v1.5 (HuggingFace, sentence-transformers)
Retrieval System	BM25 (rank-bm25) + Chroma vector retriever, combined with EnsembleRetriever
PDF Processing	pypdf via LangChain PyPDFLoader
AI/LLM Provider	openai/gpt-oss-20b served through Groq's OpenAI-compatible endpoint (https://api.groq.com/openai/v1), accessed with langchain-openai's ChatOpenAI
Dependency Management	uv (pyproject.toml + uv.lock)





🏗️ System Architecture
User uploads PDF CV andenters owner's name(Streamlit)
Save to temporary file
PyPDFLoader: extract textper page
Clean text: strip lines,remove empty lines
RecursiveCharacterTextSplitter: chunk_size=600,overlap=100
HuggingFaceEmbeddings:BAAI/bge-small-en-v1.5
Chroma vector store:chroma_sessions/session-uuid
BM25 index (in memory)
User question + chat history
History-aware retriever: LLMrewrites question asstandalone query
Hybrid EnsembleRetriever:BM25 0.5 + vector 0.5, k=4each
Top chunks injected as CVcontext into system prompt
LLM: openai/gpt-oss-20bvia Groq (temperature 0.2)
Answer shown in chat andsaved to session history





🔍 RAG Pipeline Explanation
Stage	What happens	Source
Document ingestion	The uploaded file is written to a temp file, processed, then deleted	app.py → ingest_uploaded_cv
PDF extraction	PyPDFLoader loads each page as a LangChain Document	ingest.py → load_pdf
Text cleaning	Each line is stripped and empty lines are removed	ingest.py → clean_text
Chunking	RecursiveCharacterTextSplitter with chunk_size=600, chunk_overlap=100, separators ["\n\n", "\n", ". ", " ", ""]	ingest.py → chunk_documents
Embedding generation	HuggingFaceEmbeddings with BAAI/bge-small-en-v1.5	ingest.py / app.py
Vector storage	Chunks stored in a Chroma collection named cv_collection, persisted to chroma_sessions/<session-uuid> for the web app (chroma_db for the CLI)	ingest.py → build_vector_store
BM25 retrieval	BM25Retriever built from the chunks, with lowercase + alphanumeric-only preprocessing, k=4	ingest.py → build_hybrid_retriever
Vector similarity retrieval	Chroma as_retriever with k=4	ingest.py
Hybrid retrieval	EnsembleRetriever merging both retrievers with weights 0.5 / 0.5	ingest.py
History-aware retrieval	create_history_aware_retriever uses the LLM and chat history to turn follow-ups into standalone questions	app.py, rag_chain.py
Prompt construction	System prompt built from config.build_system_prompt(person_name) with retrieved chunks inserted as {context}, plus chat history and the user input	config.py, rag_chain.py
LLM response generation	create_stuff_documents_chain + create_retrieval_chain, wrapped in RunnableWithMessageHistory; the LLM is ChatOpenAI pointed at Groq with temperature=0.2	rag_chain.py, app.py





