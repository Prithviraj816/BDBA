!apt-get update -qq && apt-get install -y -qq openjdk-17-jdk-headless
!pip install -q pyspark==3.5.3

import os
os.environ["JAVA_HOME"] = "/usr/lib/jvm/java-17-openjdk-amd64"

import random
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler

# 1. Initialize Spark Session
spark = SparkSession.builder \
    .appName("Practical7_MLlib_Preprocessing") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# 2. Generate a Large Dataset (100,000 rows) & Save as CSV
num_rows = 100_000
cities = ["Pune", "Mumbai", "Delhi", "Bengaluru", "Hyderabad"]
plans = ["Basic", "Standard", "Premium"]
genders = ["Male", "Female"]

data = {
    "customer_id": range(1, num_rows + 1),
    "age": [random.randint(18, 70) for _ in range(num_rows)],
    "monthly_charges": [round(random.uniform(199.0, 2499.0), 2) for _ in range(num_rows)],
    "tenure_months": [random.randint(1, 72) for _ in range(num_rows)],
    "city": [random.choice(cities) for _ in range(num_rows)],
    "subscription_plan": [random.choice(plans) for _ in range(num_rows)],
    "gender": [random.choice(genders) for _ in range(num_rows)],
    "churn": [random.choice([0, 1]) for _ in range(num_rows)]
}

csv_path = "/content/large_customer_data.csv"
pd.DataFrame(data).to_csv(csv_path, index=False)

# 3. Load Dataset into Spark DataFrame
df = spark.read.csv(csv_path, header=True, inferSchema=True)
print(f"Total Records Loaded: {df.count()}")
df.printSchema()

# 4. Define MLlib Preprocessing Stages
categorical_cols = ["city", "subscription_plan", "gender"]
numeric_cols = ["age", "monthly_charges", "tenure_months"]

# Stage A: Convert categorical strings into numeric indices
indexers = [
    StringIndexer(inputCol=col, outputCol=f"{col}_index", handleInvalid="keep")
    for col in categorical_cols
]

# Stage B: One-Hot Encode the indexed columns
encoders = [
    OneHotEncoder(inputCol=f"{col}_index", outputCol=f"{col}_ohe")
    for col in categorical_cols
]

# Stage C: Combine numeric + one-hot encoded columns into a single 'features' vector
assembler_inputs = numeric_cols + [f"{col}_ohe" for col in categorical_cols]
assembler = VectorAssembler(inputCols=assembler_inputs, outputCol="features")

# 5. Build and Fit the Preprocessing Pipeline
pipeline = Pipeline(stages=indexers + encoders + [assembler])
pipeline_model = pipeline.fit(df)
processed_df = pipeline_model.transform(df)

# Select final features and target label
final_df = processed_df.select("customer_id", "features", "churn")
print("\nSample Transformed Data (Assembled Sparse/Dense Vectors):")
final_df.show(5, truncate=False)

# 6. Split into Training (80%) and Test (20%) Sets
train_df, test_df = final_df.randomSplit([0.8, 0.2], seed=42)

print(f"Training Set Count : {train_df.count()} rows")
print(f"Test Set Count     : {test_df.count()} rows")
