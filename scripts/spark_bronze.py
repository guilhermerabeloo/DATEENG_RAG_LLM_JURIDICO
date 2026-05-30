from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from datetime import datetime

spark = SparkSession.builder \
    .appName("RAG_LLM_JURIDICO_BRONZE") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")


# ====================
## ETL
# ====================

try:
    # Extract
    df_raw = spark.read.format("binaryFile").option("pathGlobFilter", "*.pdf").option("recursiveFileLookup", "true").load("/opt/bitnami/spark/data/pdf/")


    # Transform
    df_bronze = (
        df_raw
            .select(
                F.col("path").alias("source_path"),
                F.col("content"),
                F.current_timestamp().alias("ingestion_timestamp"),
                F.input_file_name().alias("file_name")
            ) # PDF bruto em binário + metadados de ingestão
    )


    # Load
    df_bronze.write.format("delta").mode("overwrite").save("/opt/bitnami/spark/data/delta/bronze/boate_kiss_files")

except Exception as e:
    print(f"[{datetime.now()}] Erro no processamento da camada Bronze: {e}")
    raise
finally:
    spark.stop()
