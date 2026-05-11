from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings


def ingest_pdf(file_path):

    # =========================
    # LOAD PDF
    # =========================
    loader = PyPDFLoader(file_path)

    documents = loader.load()

    # =========================
    # SPLIT TEXT
    # =========================
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    docs = text_splitter.split_documents(documents)

    # =========================
    # ADD SOURCE METADATA
    # =========================
    for doc in docs:
        doc.metadata["source"] = file_path

    # =========================
    # EMBEDDINGS
    # =========================
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )

    # =========================
    # STORE IN CHROMADB
    # =========================
    vectorstore = Chroma.from_documents(
        docs,
        embeddings,
        persist_directory="chroma_db"
    )

    vectorstore.persist()

    return "PDF ingested successfully"