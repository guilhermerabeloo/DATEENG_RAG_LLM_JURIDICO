# ⚖️ LEGAL-RAG — Plataforma de IA Jurídica

Plataforma end-to-end de **Retrieval-Augmented Generation (RAG)** para construir assistentes de IA especializados em qualquer domínio textual — base jurídica, normas e documentos de SGI, manuais técnicos, documentação interna, repositórios de cultura organizacional. Basta apontar a stack para um novo conjunto de PDFs e ela produz uma base de conhecimento consultável em linguagem natural, com respostas fundamentadas nos trechos originais dos documentos.

Arquitetura em camadas **Medallion** (Bronze / Silver / Gold) implementada em **PySpark + Delta Lake**, orquestrada por **Apache Airflow** e servida por uma interface de chat em tempo real. O retrieval combina busca lexical (BM25) e vetorial (embeddings) para máxima cobertura semântica.

> **Demo desta implementação:** acórdão e sentença do TJRS sobre o caso da Boate Kiss — documentos jurídicos públicos utilizados para validar o pipeline ponta-a-ponta.

![Interface de chat respondendo uma consulta sobre os sócios da boate Kiss, com o expander de fontes consultadas aberto](docs/screenshots/chat-socios.png)

---

## Destaques

- **Arquitetura Medallion completa** (Bronze / Silver / Gold) em PySpark + Delta Lake
- **Orquestração em Apache Airflow** — DAG modular encadeando todas as camadas do pipeline
- **Cluster Spark standalone** (master + worker) para processamento distribuído de embeddings
- **Retrieval híbrido** — busca lexical (BM25) + busca vetorial fundidas por Reciprocal Rank Fusion
- **LLM e embeddings 100% locais** via Ollama — privacidade total dos documentos e custo zero de API
- **Chat UI com streaming** da resposta e citação automática das fontes consultadas
- **Infraestrutura totalmente containerizada** em Docker Compose — sobe com um único comando

---

## Em números

- **2 PDFs · 116 páginas** processadas (~400 mil caracteres de texto bruto)
- **404 chunks** indexados no banco vetorial
- **Embeddings de 768 dimensões** (modelo multilingual)
- **~4 min 25 s** para o pipeline rodar ponta-a-ponta
- **7 containers** Docker orquestrados

---

## Em ação

**Pipeline orquestrado no Airflow** — DAG `etl_spark_rag_juridico` encadeando bronze → silver → gold com `SparkSubmitOperator`:

![DAG do Airflow com as 5 tasks do pipeline em estado SUCCESS](docs/screenshots/airflow-dag.png)

**Stack containerizada** — os 7 serviços rodando simultaneamente em Docker:

![Painel do Docker Desktop mostrando todos os containers da stack em execução](docs/screenshots/docker-containers.png)

**Consulta em linguagem natural** — outra pergunta sendo respondida com base nos documentos indexados:

![Chat respondendo a pergunta sobre quando ocorreu a tragédia da boate Kiss](docs/screenshots/chat-tragedia.png)

---

## Arquitetura

```
PDFs (data/pdf/)
    │
    ▼  [Airflow DAG: etl_spark_rag_juridico]
    │
    ├── spark_bronze  → Delta Lake (bronze/boate_kiss_files)
    │     Ingestão dos PDFs como binário + metadados
    │
    ├── spark_silver  → Delta Lake (silver/boate_kiss_refined)
    │     Extração de texto, limpeza e chunking com overlap
    │
    └── spark_gold    → ChromaDB (collection: boate_kiss_index)
          Geração de embeddings e ingestão no banco vetorial
              │
              ▼  [serving/rag_query.py]
          Retrieval híbrido (BM25 + vetorial via RRF) → LLM
              │
              ▼  [serving/app.py]
          Streamlit Chat UI · http://localhost:8501
```

---

## Stack

| Camada | Tecnologia |
|---|---|
| Orquestração | Apache Airflow 2.10 |
| Processamento | PySpark 3.5 + Delta Lake 3.1 |
| LLM | Ollama (`llama3`) |
| Embeddings | Ollama (`paraphrase-multilingual`) |
| Banco vetorial | ChromaDB |
| Framework RAG | LangChain + `rank_bm25` |
| UI | Streamlit |
| Infraestrutura | Docker Compose |

---

## Como rodar

### Pré-requisitos
- Docker + Docker Compose
- Espaço em disco para os modelos Ollama (~5 GB)

### Setup
```bash
# 1. Cria o .env e define a senha em AIRFLOW_UI_PWD
cp .env.example .env

# 2. Sobe a stack completa
docker compose up -d --build

# 3. Baixa os modelos Ollama (apenas na primeira vez)
docker compose exec ollama ollama pull llama3
docker compose exec ollama ollama pull paraphrase-multilingual

# 4. Executa o pipeline via Airflow
#    → acesse http://localhost:8080
#    → ative a DAG "etl_spark_rag_juridico" e dispare um run

# 5. Use o chat
#    → http://localhost:8501
```

### Consulta via CLI
```bash
docker compose run --rm streamlit python rag_query.py "Qual foi a sentença aplicada aos réus?"
```

---

## Estrutura do repositório

```
├── dags/orquestration_dag.py    # DAG Airflow: bronze → silver → gold
├── scripts/                     # Jobs PySpark
│   ├── spark_bronze.py
│   ├── spark_silver.py
│   └── spark_gold.py
├── serving/                     # Camada de serving
│   ├── rag_query.py             # Pipeline RAG (retriever híbrido + chain)
│   └── app.py                   # UI Streamlit
├── data/                        # PDFs de entrada + Delta Lake gerado
├── docker-compose.yaml          # Stack completa
├── Dockerfile.airflow
├── Dockerfile.spark
└── Dockerfile.streamlit
```

---

## Dataset

Acórdão e sentença do TJRS sobre o caso da Boate Kiss (Santa Maria/RS, 2013) — documentos públicos do processo judicial. Após o pipeline, o corpus resulta em 404 chunks indexados no banco vetorial.

![Primeira página do acórdão TJRS — documento jurídico real processado pelo pipeline](docs/screenshots/pdf-source.png)

---

**Autor:** Guilherme Rabelo · Engenheiro de Dados
[LinkedIn](https://www.linkedin.com/in/guilherme-rabelo-dataengineer/) · [Portfólio](https://guilherme-data-engineer.vercel.app/)
