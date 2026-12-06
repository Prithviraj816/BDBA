# !pip install pyspark findspark 

import time
import random
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
spark = SparkSession.builder \
.appName("Practical4_RDD_vs_SQL_Performance") \
.master("local[*]") \
.getOrCreate()
sc = spark.sparkContext
sc.setLogLevel("ERROR")
# Generate 1,000,000 synthetic sales records across 5 categories
categories = ["Electronics", "Clothing", "Groceries", "Books", "Furniture"]
data = [(random.choice(categories), round(random.uniform(10.0, 500.0), 2))
for _ in range(1_000_000)]
base_df = spark.createDataFrame(data, ["category", "amount"]).cache()
base_df.count() # Materialize cache before benchmarking
base_rdd = base_df.rdd.map(lambda row: (row["category"], row["amount"])).cache()
base_rdd.count()
# --- 1. RDD Aggregation (Sum & Count per Category for Average) ---
t0 = time.time()
rdd_agg = (
base_rdd
.mapValues(lambda val: (val, 1))
.reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))
.mapValues(lambda sum_cnt: round(sum_cnt[0] / sum_cnt[1], 2))
.collect()
)
rdd_time = time.time() - t0
# --- 2. DataFrame API Aggregation ---
t1 = time.time()
df_agg = (
base_df
.groupBy("category")
.agg(F.round(F.avg("amount"), 2).alias("avg_amount"))
.collect()
)
df_time = time.time() - t1
# --- 3. Spark SQL Aggregation ---
base_df.createOrReplaceTempView("sales")
t2 = time.time()
sql_agg = spark.sql("""
SELECT category, ROUND(AVG(amount), 2) AS avg_amount
FROM sales
GROUP BY category
""").collect()
sql_time = time.time() - t2
print(f"RDD Execution Time : {rdd_time:.4f} seconds")
print(f"DataFrame Execution Time : {df_time:.4f} seconds")
print(f"Spark SQL Execution Time : {sql_time:.4f} seconds")
