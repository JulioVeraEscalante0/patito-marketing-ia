from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import EMBEDDING_MODEL, KNOWLEDGE_DIR, TOP_K, VECTOR_DIR, require_google_api_key


@dataclass(frozen=True)
class KnowledgeBase:
    key: str
    filename: str
    collection: str

    @property
    def source_path(self) -> Path:
        return KNOWLEDGE_DIR / self.filename


KNOWLEDGE_BASES = {
    "marca": KnowledgeBase("marca", "01_Manual_de_Marca.txt", "patito_marca"),
    "campanas": KnowledgeBase("campanas", "02_Guia_Campanas_KPIs.txt", "patito_campanas"),
    "cumplimiento": KnowledgeBase("cumplimiento", "03_Cumplimiento_Publicitario.txt", "patito_cumplimiento"),
}


def embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL, google_api_key=require_google_api_key())


def vectorstore(base: KnowledgeBase) -> Chroma:
    return Chroma(
        collection_name=base.collection,
        persist_directory=str(VECTOR_DIR / base.key),
        embedding_function=embeddings(),
    )


def build_index(base: KnowledgeBase) -> int:
    if not base.source_path.exists():
        raise FileNotFoundError(f"No se encontró la base documental: {base.source_path}")
    raw_text = base.source_path.read_text(encoding="utf-8")
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = splitter.split_text(raw_text)
    documents = [
        Document(
            page_content=chunk,
            metadata={"document": base.filename, "chunk": position + 1, "knowledge_base": base.key},
        )
        for position, chunk in enumerate(chunks)
    ]
    target = VECTOR_DIR / base.key
    target.mkdir(parents=True, exist_ok=True)
    store = vectorstore(base)
    # El índice se reconstruye de forma determinista para evitar documentos duplicados.
    existing = store.get()
    if existing.get("ids"):
        store.delete(ids=existing["ids"])
    store.add_documents(documents, ids=[f"{base.key}-{item.metadata['chunk']}" for item in documents])
    return len(documents)


def retrieve(base: KnowledgeBase, query: str) -> list[Document]:
    index_dir = VECTOR_DIR / base.key
    if not index_dir.exists():
        raise RuntimeError("Índice no disponible. Ejecuta primero: python scripts/build_indexes.py")
    return vectorstore(base).similarity_search(query, k=TOP_K)

