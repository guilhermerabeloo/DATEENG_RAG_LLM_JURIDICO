"""
RAG Query — Pergunta-resposta sobre o caso Boate Kiss.

Fluxo:
  pergunta → embedding (nomic-embed-text) → busca ChromaDB → contexto + pergunta → llama3 → resposta

Uso (validação CLI standalone):
  docker compose run --rm streamlit python rag_query.py "Qual foi a sentença aplicada aos réus?"
"""

import os
import sys
import chromadb
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


# Hostnames default = nomes dos containers no docker-compose.
# Em execução pelo host, exportar OLLAMA_BASE_URL=http://localhost:11434 e CHROMA_HOST=localhost.
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")
CHROMA_HOST = os.getenv("CHROMA_HOST", "chromadb")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))

COLLECTION_NAME = "boate_kiss_index"
LLM_MODEL = "llama3"
EMBEDDING_MODEL = "nomic-embed-text"
TOP_K = 10           # nº final de chunks entregues ao LLM
FETCH_K = 30         # nº de candidatos buscados antes do MMR re-ranquear
MMR_LAMBDA = 0.5     # 0 = diversidade máxima, 1 = similaridade pura


def build_rag_chain():
    """Monta a chain RAG completa e devolve (chain, retriever).
    O retriever é exposto separado pra dar pra mostrar as fontes na UI."""

    # 1. Embeddings — função que transforma texto em vetor (mesma usada na Gold).
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)

    # 2. Vector store — conecta no ChromaDB já populado pelo pipeline Gold.
    #    Passamos um cliente HTTP (em vez de path local) pra apontar pro container chromadb.
    chroma_client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    vectorstore = Chroma(
        client=chroma_client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
    )

    # Retriever com MMR (Maximum Marginal Relevance):
    # busca FETCH_K candidatos por similaridade, depois re-ranqueia balanceando
    # relevância e diversidade — evita o LLM receber 5 chunks quase idênticos
    # e cobre melhor perguntas cujo termo não bate 1-pra-1 com o texto fonte.
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": TOP_K, "fetch_k": FETCH_K, "lambda_mult": MMR_LAMBDA},
    )

    # 3. LLM — llama3 servido pelo Ollama. temperature=0 → respostas mais factuais/determinísticas.
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)

    # 4. Prompt — instrui o modelo a responder SÓ com base no contexto recuperado.
    #    Evita "alucinação" (modelo inventando coisa que não tá nos documentos).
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

    def format_docs(docs):
        return "\n\n---\n\n".join(d.page_content for d in docs)

    # 5. Chain (LCEL — LangChain Expression Language).
    #    Lê assim: input vira um dict {context, question} → vai pro prompt → vai pro LLM → vira string.
    #    O `|` é como um pipe do shell: a saída de um vira entrada do próximo.
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain, retriever


def main():
    if len(sys.argv) < 2:
        print("Uso: python rag_query.py 'sua pergunta aqui'")
        sys.exit(1)

    question = " ".join(sys.argv[1:])
    print(f"\n[Pergunta] {question}\n")

    chain, retriever = build_rag_chain()

    print("[Buscando chunks relevantes no ChromaDB...]")
    docs = retriever.invoke(question)
    print(f"[Recuperados {len(docs)} chunks]\n")
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("file_name", "?")
        preview = doc.page_content[:150].replace("\n", " ")
        print(f"  [{i}] {source} — {preview}...")

    print("\n[Gerando resposta com llama3...]\n")
    answer = chain.invoke(question)
    print("=" * 80)
    print(answer)
    print("=" * 80)


if __name__ == "__main__":
    main()
