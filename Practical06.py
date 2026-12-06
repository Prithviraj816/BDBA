# 1. Install PySpark and kafka-python
!pip install -q pyspark kafka-python

# 2. Download and extract Apache Kafka 3.7.1
!wget -q https://archive.apache.org/dist/kafka/3.7.1/kafka_2.13-3.7.1.tgz
!tar -xzf kafka_2.13-3.7.1.tgz
!mv kafka_2.13-3.7.1 kafka

# Start ZooKeeper
!nohup /content/kafka/bin/zookeeper-server-start.sh /content/kafka/config/zookeeper.properties > zookeeper.log 2>&1 &
!sleep 5

# Start Kafka Broker
!nohup /content/kafka/bin/kafka-server-start.sh /content/kafka/config/server.properties > kafka.log 2>&1 &
!sleep 8

# Create topic 'iot-sensors'
!/content/kafka/bin/kafka-topics.sh --create \
  --topic iot-sensors \
  --bootstrap-server localhost:9092 \
  --partitions 1 \
  --replication-factor 1

# Confirm QuorumPeerMain (ZooKeeper) and Kafka are running
!jps

import json
import time
import random
import threading
from datetime import datetime, timezone
from kafka import KafkaProducer

def stream_iot_data():
    producer = KafkaProducer(
        bootstrap_servers=['localhost:9092'],
        value_serializer=lambda v: json.dumps(v).encode('utf-8')
    )
    sensors = ['SENSOR_01', 'SENSOR_02', 'SENSOR_03']
    
    # Stream 60 messages (1 per second for 1 minute)
    for _ in range(60):
        # Generate occasional critical spikes (> 40.0 C)
        temp = round(random.uniform(25.0, 48.0), 2)
        payload = {
            "sensor_id": random.choice(sensors),
            "event_time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "temperature": temp,
            "humidity": round(random.uniform(40.0, 75.0), 2)
        }
        producer.send('iot-sensors', value=payload)
        producer.flush()
        time.sleep(1)
    producer.close()

# Launch producer in a background thread
producer_thread = threading.Thread(target=stream_iot_data, daemon=True)
producer_thread.start()
print("Background IoT sensor stream started on topic 'iot-sensors'...")

import pyspark
from pyspark.sql import SparkSession
from pyspark.sql.functions import from_json, col, window, avg, max, lit
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, TimestampType

# Automatically match the installed PySpark version for the Kafka connector JAR
spark_version = pyspark.__version__
kafka_package = f"org.apache.spark:spark-sql-kafka-0-10_2.12:{spark_version}"

spark = SparkSession.builder \
    .appName("IoT_Critical_Temperature_Alerts") \
    .config("spark.jars.packages", kafka_package) \
    .config("spark.sql.shuffle.partitions", "2") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# 1. Define JSON Schema matching the IoT payload
schema = StructType([
    StructField("sensor_id", StringType(), True),
    StructField("event_time", TimestampType(), True),
    StructField("temperature", DoubleType(), True),
    StructField("humidity", DoubleType(), True)
])

# 2. Read stream from Kafka
raw_stream = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "localhost:9092") \
    .option("subscribe", "iot-sensors") \
    .option("startingOffsets", "latest") \
    .load()

# 3. Deserialize JSON payload
parsed_stream = raw_stream.selectExpr("CAST(value AS STRING) as json_str") \
    .select(from_json(col("json_str"), schema).alias("data")) \
    .select("data.*")

# 4. Event-Time Window Aggregation & Critical Threshold Filtering (> 40.0°C)
alerts_df = parsed_stream \
    .withWatermark("event_time", "10 seconds") \
    .groupBy(
        window(col("event_time"), "10 seconds"),
        col("sensor_id")
    ) \
    .agg(
        max("temperature").alias("max_temp_c"),
        avg("temperature").alias("avg_temp_c")
    ) \
    .filter(col("max_temp_c") > 40.0) \
    .select(
        col("window.start").alias("window_start"),
        col("window.end").alias("window_end"),
        col("sensor_id"),
        col("max_temp_c"),
        lit("CRITICAL: HIGH TEMPERATURE ALERT").alias("alert_status")
    )

# 5. Output alerts to the Colab console (runs for 45 seconds so the cell completes cleanly)
query = alerts_df.writeStream \
    .outputMode("update") \
    .format("console") \
    .option("truncate", "false") \
    .trigger(processingTime="5 seconds") \
    .start()

query.awaitTermination(45)
query.stop()
print("Streaming query completed.")
