# NEW IMPORTS (FIXED)
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from transformers import pipeline
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from cost_report import cached_llm_call, cached_retrieve
import os


# -----------------------------
# 1. PROMPT LIBRARY
# -----------------------------
def build_prompt(context, question):
    return f"""
You are a helpful AI assistant.

Rules:
- Answer ONLY from the context
- If not found, say "I don't know"
- Provide citations

Context:
{context}

Question:
{question}

Answer:
"""


# -----------------------------
# 2. LOAD DOCUMENT
# -----------------------------
# def load_docs(path):
#     loader = PyPDFLoader(path)
#     return loader.load()

def load_docs(path):
    if not os.path.exists(path):
        raise ValueError(f"File not found: {path}")
    
    loader = PyPDFLoader(path)
    return loader.load()


# -----------------------------
# 3. CHUNKING
# -----------------------------
def chunk_docs(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    return splitter.split_documents(docs)


# -----------------------------
# 4. EMBEDDINGS + VECTOR STORE
# -----------------------------
def create_vectorstore(chunks):
    embedding = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectordb = Chroma.from_documents(
        chunks,
        embedding,
        persist_directory="./db"
    )

    return vectordb


# -----------------------------
# 5. RETRIEVAL
# -----------------------------
def retrieve(vectordb, query):
    return vectordb.similarity_search(query, k=3)

# -----------------------------
# 6. LOCAL LLM (simple)
# -----------------------------
llm = OllamaLLM(model="llama3")

def generate_answer(prompt):
    return llm.invoke(prompt)

# -----------------------------
# 7. FULL PIPELINE
# -----------------------------
def rag_pipeline(query, vectordb):

    docs = cached_retrieve(
        query,
        lambda q: retrieve(vectordb, q)
    )

    context = "\n".join([d.page_content for d in docs])

    prompt = build_prompt(context, query)

    answer = cached_llm_call(
        prompt,
        generate_answer
    )

    # sources = [d.metadata.get("source", "unknown") for d in docs]
    sources = list(set([
        d.metadata.get("source", "unknown") for d in docs
    ]))

    return {
        "answer": answer,
        "sources": sources,
        "context": context
    }