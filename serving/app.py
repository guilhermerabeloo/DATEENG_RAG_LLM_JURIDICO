"""
Streamlit chat UI para o RAG jurídico (Caso Boate Kiss).

Roda dentro do container `streamlit` (docker-compose) com WORKDIR /app/serving.
Acessar em http://localhost:8501.

Fluxo:
  pergunta do usuário → retriever (ChromaDB) → contexto + pergunta → llama3 → resposta (streaming)
"""

import streamlit as st

from rag_query import build_rag_chain, format_docs


st.set_page_config(
    page_title="LEGAL-RAG | Caso Boate Kiss",
    page_icon="⚖️",
    layout="wide",
)

st.title("⚖️ LEGAL-RAG — Caso Boate Kiss")
st.caption(
    "Consulta jurídica via RAG sobre acórdão e sentença do TJRS. "
    "Embeddings: nomic-embed-text · LLM: llama3 · Vetor: ChromaDB"
)


@st.cache_resource(show_spinner="Inicializando RAG (Ollama + ChromaDB)...")
def get_chain():
    return build_rag_chain()


retriever, answer_chain = get_chain()


def render_sources(sources: list[dict]) -> None:
    with st.expander(f"📄 {len(sources)} trecho(s) consultado(s)"):
        for i, src in enumerate(sources, 1):
            st.markdown(f"**[{i}] {src['file']}**")
            st.text(src["preview"])


# Histórico do chat persiste enquanto a aba estiver aberta.
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.markdown("### Sobre")
    st.markdown(
        "Faça perguntas sobre o caso Boate Kiss (Santa Maria/RS, 2013) com base "
        "nos documentos processuais indexados."
    )
    st.markdown("**Exemplos:**")
    st.markdown("- Qual foi a sentença aplicada aos réus?")
    st.markdown("- Quem foram os réus do processo?")
    st.markdown("- Qual a fundamentação do acórdão do TJRS?")
    if st.button("🗑️ Limpar conversa", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            render_sources(msg["sources"])

if question := st.chat_input("Faça uma pergunta sobre o caso..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        # Recupera UMA vez: as mesmas fontes alimentam a exibição e a geração.
        with st.spinner("Buscando trechos relevantes..."):
            docs = retriever.invoke(question)

        sources = [
            {
                "file": d.metadata.get("file_name", "?"),
                "preview": (d.page_content[:400].strip() + "..."),
            }
            for d in docs
        ]

        # Streaming da resposta: vai escrevendo no placeholder conforme o LLM gera.
        placeholder = st.empty()
        full_answer = ""
        context = format_docs(docs)
        for chunk in answer_chain.stream({"context": context, "question": question}):
            full_answer += chunk
            placeholder.markdown(full_answer + "▌")
        placeholder.markdown(full_answer)

        render_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": full_answer, "sources": sources}
    )
