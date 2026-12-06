# !pip install pyspark findspark 

import os, shutil
from pyspark.sql import SparkSession
from pyspark import StorageLevel
spark = SparkSession.builder \
.appName("Practical2_WordCount_Cache") \
.master("local[*]") \
.getOrCreate()
sc = spark.sparkContext
sc.setLogLevel("ERROR")
# Create sample input file
with open("input_text.txt", "w") as f:
  f.write("Spark is fast\nSpark is scalable\nBig Data needs Spark and Hadoop\n")
# 1. Load text file into an RDD
text_rdd = sc.textFile("input_text.txt")
# 2. Apply flatMap, map, and reduceByKey transformations
word_pairs = text_rdd.flatMap(lambda line: line.lower().split()) \
.map(lambda word: (word, 1))
word_counts = word_pairs.reduceByKey(lambda a, b: a + b)
# 3. Persist/Cache the resulting RDD in memory and disk
word_counts.persist(StorageLevel.MEMORY_AND_DISK)
# Perform multiple actions on the cached RDD without recomputing lineage
print("Distinct word count:", word_counts.count())
print("Word frequencies:", word_counts.collect())
# 4. Save results to local/HDFS storage (remove output folder if it already exists)
output_dir = "wordcount_output"
if os.path.exists(output_dir):
  shutil.rmtree(output_dir)
word_counts.saveAsTextFile(output_dir)
print(f"Results saved to directory: {output_dir}/")
word_counts.unpersist()
spark.stop()
