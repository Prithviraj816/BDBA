# !pip install pyspark findspark

# Download Apache Kafka (Scala 2.13, Kafka 3.7.1)
!wget -q https://archive.apache.org/dist/kafka/3.7.1/kafka_2.13-3.7.1.tgz

# Extract and rename folder for convenience
!tar -xzf kafka_2.13-3.7.1.tgz
!mv kafka_2.13-3.7.1 kafka

# Install the Python Kafka client library
!pip install -q kafka-python

# 1. Start ZooKeeper in the background
!nohup /content/kafka/bin/zookeeper-server-start.sh /content/kafka/config/zookeeper.properties > zookeeper.log 2>&1 &
!sleep 5

# 2. Start Kafka Broker in the background
!nohup /content/kafka/bin/kafka-server-start.sh /content/kafka/config/server.properties > kafka.log 2>&1 &
!sleep 8

# 3. Verify both Java processes are running
!jps

!/content/kafka/bin/kafka-topics.sh --create \
  --topic iot-sensors \
  --bootstrap-server localhost:9092 \
  --partitions 1 \
  --replication-factor 1

# Verify the topic was created
!/content/kafka/bin/kafka-topics.sh --list --bootstrap-server localhost:9092

import json
import time
import random
from datetime import datetime
from kafka import KafkaProducer

# Initialize Kafka Producer
producer = KafkaProducer(
    bootstrap_servers=['localhost:9092'],
    value_serializer=lambda v: json.dumps(v).encode('utf-8')
)

topic_name = 'iot-sensors'
sensor_ids = ['SENSOR_01', 'SENSOR_02', 'SENSOR_03']

print(f"Streaming simulated IoT data to topic '{topic_name}'...\n")

try:
    # Send 15 sample readings (change range or use 'while True:' for continuous streaming)
    for i in range(15):
        data = {
            "sensor_id": random.choice(sensor_ids),
            "timestamp": datetime.utcnow().isoformat(),
            "temperature_c": round(random.uniform(22.0, 48.0), 2),
            "humidity_pct": round(random.uniform(35.0, 80.0), 2)
        }
        
        producer.send(topic_name, value=data)
        producer.flush()
        print(f"Sent [{i+1}/15]: {data}")
        time.sleep(1)

finally:
    producer.close()
    print("\nStream finished and producer closed.")
