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

EMBEDDING_MODEL = "paraphrase-multilingual"
SILVER_PATH = "/opt/bitnami/spark/data/delta/silver/boate_kiss_refined"
COLLECTION_NAME = "boate_kiss_index"


@F.udf(returnType=ArrayType(FloatType()))
def generate_embedding(text):
    if not text:
        return None

    try:
        r = requests.post(
            "http://ollama:11434/api/embeddings",
            json={"model": EMBEDDING_MODEL, "prompt": text[:250]},
            timeout=60,
        )
        return r.json().get("embedding") if r.status_code == 200 else None
    except Exception:
        return None


def upsert_to_chroma(partition):
    client = chromadb.HttpClient(host='chromadb', port=8000)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    for row in partition:
        if row['embedding'] is None:
            continue
        text_hash = hashlib.md5(row['text'].encode('utf-8')).hexdigest()
        unique_id = f"{row['file_name']}_{text_hash}"
        collection.upsert(
            ids=[unique_id],
            embeddings=[row['embedding']],
            metadatas=[{
                "file_name": row['file_name'],
                "ingestion_timestamp": str(row['ingestion_timestamp']),
            }],
            documents=[row['text']],
        )


# ====================
## ETL
# ====================

try:
    # Extract
    df_silver = spark.read.format("delta").load(SILVER_PATH)



    # Transform
    df_gold = (
        df_silver
            .withColumn("embedding", generate_embedding(F.col("text")))
            .filter(
                F.col("embedding").isNotNull()
            )
            .cache()
    )
    
    gold_count = df_gold.count()
    silver_count = df_silver.count()
    print(f"[{datetime.now()}] Silver: {silver_count} chunks · Gold: {gold_count} (perdidos: {silver_count - gold_count})")



    # Load
    df_gold.foreachPartition(upsert_to_chroma)

    final_count = (
        chromadb.HttpClient(host='chromadb', port=8000)
        .get_collection(COLLECTION_NAME).count()
        
    )
    print(f"[{datetime.now()}] ChromaDB count: {final_count}")
    assert final_count >= gold_count, f"Ingestão falhou: esperava >= {gold_count}, obtive {final_count}"


except Exception as e:
    print(f"[{datetime.now()}] Erro no processamento da camada Gold: {e}")
    raise
finally:
    spark.stop()
