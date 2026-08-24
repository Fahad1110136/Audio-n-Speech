import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from src import config
from src import llm

_SUPPORTED_EXTS = {".pdf", ".txt", ".md"}

def _load_single_document(file_path: str):
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return PyPDFLoader(file_path).load()
    elif ext in {".txt", ".md"}:
        return TextLoader(file_path, encoding="utf-8").load()
    else:
        raise ValueError(f"Unsupported file type: {ext} !")

def load_documents(data_dir: str = None):
    # Load every supported file from data_dir into LangChain Document objects
    data_dir = data_dir or config.DATA_DIR
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir} !")

    documents = []
    for fname in os.listdir(data_dir):
        ext = os.path.splitext(fname)[1].lower()
        if ext in _SUPPORTED_EXTS:
            fpath = os.path.join(data_dir, fname)
            documents.extend(_load_single_document(fpath))

    if not documents:
        raise ValueError(
            f"No supported documents (.pdf, .txt, .md) found in {data_dir} !"
        )
    return documents


def get_embeddings():
    # Local embedding model — always local, Groq has no embeddings endpoint
    return HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)

def build_vectorstore(data_dir: str = None, persist_dir: str = None, chunk_size: int = 300, chunk_overlap: int = 60):
    persist_dir = persist_dir or config.VECTORSTORE_DIR
    documents = load_documents(data_dir)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(documents)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=persist_dir,
    )
    print(f"Indexed {len(chunks)} chunks from {len(documents)} document(s) into {persist_dir} ...")
    return vectorstore


def load_vectorstore(persist_dir: str = None):
    # Load an already-built vector store from disk
    persist_dir = persist_dir or config.VECTORSTORE_DIR
    if not os.path.isdir(persist_dir) or not os.listdir(persist_dir):
        raise FileNotFoundError(
            f"No vector store found at {persist_dir} ... Run build_vectorstore() first !"
        )
    return Chroma(persist_directory=persist_dir, embedding_function=get_embeddings())

def _build_prompt(query: str, retrieved_docs) -> str:
    context = "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
        for doc in retrieved_docs
    )
    return (
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Answer the question using only the context above. "
        "If the context doesn't contain the answer, say you don't know."
    )

def rag_answer(query: str, vectorstore=None, k: int = 4, llm_mode: str = None) -> dict:
    """llm_mode overrides config.LLM_MODE for this single call (used by the
    Streamlit UI's model switcher). Leave as None to use whatever is set in .env."""
    vectorstore = vectorstore or load_vectorstore()
    retrieved_docs = vectorstore.similarity_search(query, k=k)

    prompt = _build_prompt(query, retrieved_docs)
    answer = llm.generate_response(prompt, mode=llm_mode)

    sources = sorted({doc.metadata.get("source", "unknown") for doc in retrieved_docs})
    return {"answer": answer, "sources": sources}








# import os
# from langchain_community.document_loaders import PyPDFLoader, TextLoader
# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain_chroma import Chroma
# from langchain_huggingface import HuggingFaceEmbeddings
# from src import config
# from src import llm

# _SUPPORTED_EXTS = {".pdf", ".txt", ".md"}

# def _load_single_document(file_path: str):
#     ext = os.path.splitext(file_path)[1].lower()
#     if ext == ".pdf":
#         return PyPDFLoader(file_path).load()
#     elif ext in {".txt", ".md"}:
#         return TextLoader(file_path, encoding="utf-8").load()
#     else:
#         raise ValueError(f"Unsupported file type: {ext} !")

# def load_documents(data_dir: str = None):
#     # Load every supported file from data_dir into LangChain Document objects
#     data_dir = data_dir or config.DATA_DIR
#     if not os.path.isdir(data_dir):
#         raise FileNotFoundError(f"Data directory not found: {data_dir} !")

#     documents = []
#     for fname in os.listdir(data_dir):
#         ext = os.path.splitext(fname)[1].lower()
#         if ext in _SUPPORTED_EXTS:
#             fpath = os.path.join(data_dir, fname)
#             documents.extend(_load_single_document(fpath))

#     if not documents:
#         raise ValueError(
#             f"No supported documents (.pdf, .txt, .md) found in {data_dir} !"
#         )
#     return documents


# def get_embeddings():
#     # Local embedding model — always local, Groq has no embeddings endpoint
#     return HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)

# def build_vectorstore(data_dir: str = None, persist_dir: str = None, chunk_size: int = 300, chunk_overlap: int = 60):
#     persist_dir = persist_dir or config.VECTORSTORE_DIR
#     documents = load_documents(data_dir)

#     splitter = RecursiveCharacterTextSplitter(
#         chunk_size=chunk_size, chunk_overlap=chunk_overlap
#     )
#     chunks = splitter.split_documents(documents)

#     vectorstore = Chroma.from_documents(
#         documents=chunks,
#         embedding=get_embeddings(),
#         persist_directory=persist_dir,
#     )
#     print(f"Indexed {len(chunks)} chunks from {len(documents)} document(s) into {persist_dir} ...")
#     return vectorstore


# def load_vectorstore(persist_dir: str = None):
#     # Load an already-built vector store from disk
#     persist_dir = persist_dir or config.VECTORSTORE_DIR
#     if not os.path.isdir(persist_dir) or not os.listdir(persist_dir):
#         raise FileNotFoundError(
#             f"No vector store found at {persist_dir} ... Run build_vectorstore() first !"
#         )
#     return Chroma(persist_directory=persist_dir, embedding_function=get_embeddings())

# def _build_prompt(query: str, retrieved_docs) -> str:
#     context = "\n\n".join(
#         f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
#         for doc in retrieved_docs
#     )
#     return (
#         f"Context:\n{context}\n\n"
#         f"Question: {query}\n\n"
#         "Answer the question using only the context above. "
#         "If the context doesn't contain the answer, say you don't know."
#     )

# def rag_answer(query: str, vectorstore=None, k: int = 4) -> dict:
#     vectorstore = vectorstore or load_vectorstore()
#     retrieved_docs = vectorstore.similarity_search(query, k=k)

#     prompt = _build_prompt(query, retrieved_docs)
#     answer = llm.generate_response(prompt)

#     sources = sorted({doc.metadata.get("source", "unknown") for doc in retrieved_docs})
#     return {"answer": answer, "sources": sources}