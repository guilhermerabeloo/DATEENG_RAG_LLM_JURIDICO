import hashlib
import requests
import chromadb
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import *
from datetime import datetime


spark = SparkSession.builder \
    .appName("RAG_LLM_JURIDICO_GOLD") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# Embedding multilingual (forte em PT-BR). Trocado de nomic-embed-text, que
# mapeava mal sinônimos em português (ex: "sócios" não recuperava "proprietários").
EMBEDDING_MODEL = "paraphrase-multilingual"

# ====================
## FUNÇÕES AUXILIARES
# ====================

# 1. EMBEDDING: Gerando vetor via Ollama (API local)
@F.udf(returnType=ArrayType(FloatType()))
def generate_embedding(text):
    """
    Chama o container do Ollama para gerar o embedding do texto.
    """
    import sys
    if not text:
        print("[DIAG-UDF] texto vazio/None", file=sys.stderr, flush=True)
        return None

    # paraphrase-multilingual (MiniLM) tem janela de 128 tokens.
    # Truncamos o prompt para caber com folga em PT jurídico (palavras longas + acentos
    # custam mais tokens). O texto completo continua no chunk para BM25 e para o LLM.
    url = "http://ollama:11434/api/embeddings"
    payload = {
        "model": EMBEDDING_MODEL,
        "prompt": text[:250]
    }

    try:
        response = requests.post(url, json=payload, timeout=60)
        if response.status_code == 200:
            emb = response.json().get("embedding")
            if not emb:
                print(f"[DIAG-UDF] status=200 mas embedding vazio. body={response.text[:200]}", file=sys.stderr, flush=True)
            return emb
        print(f"[DIAG-UDF] status={response.status_code}, body={response.text[:200]}", file=sys.stderr, flush=True)
        return None
    except Exception as e:
        print(f"[DIAG-UDF] exception: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return None

# 2. LOAD: Função para carregar dados no ChromaDB por partição
def upsert_to_chroma(partition):
    """
    Função executada em cada partição do Spark para inserir dados no Chroma.
    """
    import sys
    try:
        client = chromadb.HttpClient(host='chromadb', port=8000)
        collection = client.get_or_create_collection(name="boate_kiss_index")
    except Exception as e:
        print(f"[DIAG] FALHA ao criar client/collection: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        raise

    processed = 0
    skipped_none = 0
    upsert_errors = 0
    for row in partition:
        if row['embedding'] is None:
            skipped_none += 1
            continue
        # ID determinístico: garante upsert correto entre execuções
        text_hash = hashlib.md5(row['text'].encode('utf-8')).hexdigest()
        unique_id = f"{row['file_name']}_{text_hash}"

        try:
            collection.upsert(
                ids=[unique_id],
                embeddings=[row['embedding']],
                metadatas=[{
                    "file_name": row['file_name'],
                    "ingestion_timestamp": str(row['ingestion_timestamp'])
                }],
                documents=[row['text']]
            )
            processed += 1
        except Exception as e:
            upsert_errors += 1
            if upsert_errors <= 3:
                print(f"[DIAG] upsert falhou (id={unique_id}): {type(e).__name__}: {e}", file=sys.stderr, flush=True)

    print(f"[DIAG] partição finalizada: upserts_ok={processed}, skipped_none={skipped_none}, upsert_errors={upsert_errors}", file=sys.stderr, flush=True)

# ====================
## ETL (GOLD)
# ====================

# 1. Extract: Lendo da Silver (Delta)
print(f"[{datetime.now()}] Lendo dados da camada Silver...")
df_silver = spark.read.format("delta").load("/opt/bitnami/spark/data/delta/silver/boate_kiss_refined")

# 2. Transform: Gerando Embeddings
print(f"[{datetime.now()}] Gerando embeddings via Ollama ({EMBEDDING_MODEL})...")
df_gold = df_silver.withColumn("embedding", generate_embedding(F.col("text"))) \
                   .filter(F.col("embedding").isNotNull()) \
                   .cache()

# Materializa para evitar re-execução da UDF (não-determinística: chamada HTTP)
# no foreachPartition e expor count real de linhas com embedding válido.
gold_count = df_gold.count()
print(f"[{datetime.now()}] df_gold materializado: {gold_count} linhas com embedding não-nulo.")
silver_count = df_silver.count()
print(f"[{datetime.now()}] df_silver: {silver_count} linhas; embeddings perdidos (None): {silver_count - gold_count}")

# 3. Load: Ingestão no ChromaDB
print(f"[{datetime.now()}] Iniciando ingestão no ChromaDB...")
df_gold.foreachPartition(upsert_to_chroma)

# Fail-loud: valida que a ingestão realmente persistiu
final_count = chromadb.HttpClient(host='chromadb', port=8000) \
    .get_collection('boate_kiss_index').count()
print(f"[{datetime.now()}] ChromaDB count final: {final_count}")
assert final_count >= gold_count, f"Ingestão falhou: esperava >= {gold_count}, obtive {final_count}"
