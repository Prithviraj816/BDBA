# !pip install pyspark findspark 

from pyspark.sql import SparkSession
spark = SparkSession.builder \
.appName("Practical1_RDD_Basics") \
.master("local[*]") \
.getOrCreate()
sc = spark.sparkContext
sc.setLogLevel("ERROR")
# 1. Create RDDs from a Python collection (parallelize) and external text
sentences = [
"Apache Spark processes big data fast",
"RDDs are fault tolerant distributed collections",
"Spark transformations are lazily evaluated",
"Big data analytics uses Apache Spark"
]
rdd = sc.parallelize(sentences, numSlices=2)
# 2. Transformations (Lazy evaluation)
# map(): Convert each sentence to uppercase and get its character length
upper_rdd = rdd.map(lambda line: (line.upper(), len(line)))
# flatMap(): Split each sentence into individual lowercase words
words_rdd = rdd.flatMap(lambda line: line.lower().split(" "))
# filter(): Keep only words with more than 4 characters
long_words_rdd = words_rdd.filter(lambda word: len(word) > 4)
# 3. Actions (Trigger execution)
print("Total sentences (count):", rdd.count())
print("First 2 mapped tuples (take):", upper_rdd.take(2))
print("All filtered words > 4 chars (collect):", long_words_rdd.collect())
print("Total filtered words count:", long_words_rdd.count())
spark.stop()
