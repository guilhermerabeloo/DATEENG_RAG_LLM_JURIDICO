"""RAG híbrido (BM25 + vetorial via RRF) sobre os documentos do caso Boate Kiss.

Uso CLI:
  docker compose run --rm streamlit python rag_query.py "sua pergunta"
"""

import os
import re
import sys
import hashlib
import unicodedata
from typing import Any

import chromadb
from rank_bm25 import BM25Okapi
from pydantic import Field
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_core.callbacks import CallbackManagerForRetrieverRun


OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")
CHROMA_HOST = os.getenv("CHROMA_HOST", "chromadb")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))

COLLECTION_NAME = "boate_kiss_index"
LLM_MODEL = "llama3"
EMBEDDING_MODEL = "paraphrase-multilingual"

DENSE_K = 10
FETCH_K = 30
MMR_LAMBDA = 0.5
BM25_K = 10
FINAL_K = 8
RRF_K = 60


def _normalize(text: str) -> list[str]:
    # Tokenização robusta a acento/caixa nos dois lados (índice e query).
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.findall(r"[a-z0-9]+", text.lower())


def _doc_key(doc: Document) -> str:
    return hashlib.md5(doc.page_content.encode("utf-8")).hexdigest()


def format_docs(docs: list[Document]) -> str:
    return "\n\n---\n\n".join(d.page_content for d in docs)


class _HybridPtRetriever(BaseRetriever):
    base_retriever: Any = Field(...)
    llm: Any = Field(...)
    bm25: Any = Field(default=None)
    corpus_docs: Any = Field(default_factory=list)
    bm25_k: int = BM25_K
    final_k: int = FINAL_K

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        dense = self._dense_search(query)
        sparse = self._bm25_search(query)
        return self._rrf_fuse([dense, sparse])[: self.final_k]

    def _dense_search(self, query: str) -> list[Document]:
        try:
            return self.base_retriever.invoke(query)
        except Exception:
            return []

    def _bm25_search(self, query: str) -> list[Document]:
        if self.bm25 is None:
            return []
        tokens = _normalize(query)
        for term in self._extract_search_terms(query):
            tokens.extend(_normalize(term))
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out: list[Document] = []
        for i in ranked[: self.bm25_k]:
            if scores[i] <= 0:
                break
            out.append(self.corpus_docs[i])
        return out

    def _extract_search_terms(self, query: str) -> list[str]:
        prompt = ChatPromptTemplate.from_template(
            """Para a pergunta abaixo, liste termos importantes para busca em documentos jurídicos.
Inclua sinônimos jurídicos (ex: "sócios" → também "proprietários", "donos", "réus", "acusados").
Inclua nomes próprios ou entidades se relevantes.
Retorne um termo por linha, sem numeração.

Pergunta: {question}
Termos e sinônimos:"""
        )
        try:
            raw = (prompt | self.llm | StrOutputParser()).invoke({"question": query})
            return [
                k.strip()
                for k in raw.strip().split("\n")
                if k.strip() and len(k.strip()) > 2
            ][:8]
        except Exception:
            return []

    @staticmethod
    def _rrf_fuse(ranked_lists: list[list[Document]], k: int = RRF_K) -> list[Document]:
        scores: dict[str, float] = {}
        docmap: dict[str, Document] = {}
        for lst in ranked_lists:
            for rank, doc in enumerate(lst):
                key = _doc_key(doc)
                docmap[key] = doc
                scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
        ordered = sorted(scores, key=lambda key: scores[key], reverse=True)
        return [docmap[key] for key in ordered]


def build_rag_chain():
    """Monta o pipeline e devolve (retriever, answer_chain).

    Separados para a UI recuperar uma única vez por pergunta — as mesmas fontes
    alimentam o expander e o LLM, sem chamadas redundantes.
    """
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)

    chroma_client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    vectorstore = Chroma(
        client=chroma_client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
    )

    base_retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": DENSE_K, "fetch_k": FETCH_K, "lambda_mult": MMR_LAMBDA},
    )

    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)

    collection = chroma_client.get_collection(COLLECTION_NAME)
    raw = collection.get(include=["documents", "metadatas"])
    corpus_texts = raw.get("documents") or []
    corpus_metas = raw.get("metadatas") or []
    corpus_docs = [
        Document(page_content=t, metadata=m or {})
        for t, m in zip(corpus_texts, corpus_metas)
    ]
    bm25 = BM25Okapi([_normalize(t) for t in corpus_texts]) if corpus_texts else None

    retriever = _HybridPtRetriever(
        base_retriever=base_retriever,
        llm=llm,
        bm25=bm25,
        corpus_docs=corpus_docs,
    )

    prompt = ChatPromptTemplate.from_template(
        """Você é um assistente jurídico especializado. Responda à pergunta com base
EXCLUSIVAMENTE no contexto fornecido abaixo. Se a resposta não estiver no contexto,
diga claramente que a informação não consta nos documentos disponíveis.
Cite trechos relevantes quando possível.

Contexto:
{context}

Pergunta: {question}

Resposta:"""
    )

    answer_chain = prompt | llm | StrOutputParser()

    return retriever, answer_chain


def main():
    if len(sys.argv) < 2:
        print("Uso: python rag_query.py 'sua pergunta aqui'")
        sys.exit(1)

    question = " ".join(sys.argv[1:])
    print(f"\n[Pergunta] {question}\n")

    retriever, answer_chain = build_rag_chain()

    print("[Buscando chunks relevantes (BM25 + vetorial + RRF)...]")
    docs = retriever.invoke(question)
    print(f"[Recuperados {len(docs)} chunks]\n")
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("file_name", "?")
        preview = doc.page_content[:150].replace("\n", " ")
        print(f"  [{i}] {source} — {preview}...")

    print("\n[Gerando resposta com llama3...]\n")
    answer = answer_chain.invoke({"context": format_docs(docs), "question": question})
    print("=" * 80)
    print(answer)
    print("=" * 80)


if __name__ == "__main__":
    main()
