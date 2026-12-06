# !pip install pyspark findspark

import os
os.environ["JAVA_HOME"] = "/usr/lib/jvm/java-17-openjdk-amd64"

import random
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator

# 1. Initialize Spark Session
spark = SparkSession.builder \
    .appName("Practical8_LogisticRegression_MLlib") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# 2. Generate Dataset with Realistic Churn Signal (50,000 rows)
num_rows = 50_000
cities = ["Pune", "Mumbai", "Delhi", "Bengaluru"]
plans = ["Basic", "Standard", "Premium"]

rows = []
for i in range(1, num_rows + 1):
    age = random.randint(18, 70)
    monthly_charges = round(random.uniform(200.0, 2500.0), 2)
    tenure_months = random.randint(1, 72)
    city = random.choice(cities)
    plan = random.choice(plans)
    
    # Introduce realistic churn correlation (higher charges + low tenure => higher churn probability)
    risk_score = (monthly_charges / 2500.0) * 0.6 + ((72 - tenure_months) / 72.0) * 0.4
    if plan == "Basic":
        risk_score += 0.15
    churn = 1 if (risk_score + random.uniform(-0.25, 0.25)) > 0.65 else 0
    
    rows.append((i, age, monthly_charges, tenure_months, city, plan, churn))

columns = ["customer_id", "age", "monthly_charges", "tenure_months", "city", "subscription_plan", "churn"]
df = spark.createDataFrame(rows, columns)

# 3. Feature Engineering Pipeline (StringIndexer -> OneHotEncoder -> VectorAssembler)
categorical_cols = ["city", "subscription_plan"]
numeric_cols = ["age", "monthly_charges", "tenure_months"]

indexers = [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep") for c in categorical_cols]
encoders = [OneHotEncoder(inputCol=f"{c}_idx", outputCol=f"{c}_ohe") for c in categorical_cols]
assembler = VectorAssembler(
    inputCols=numeric_cols + [f"{c}_ohe" for c in categorical_cols],
    outputCol="features"
)

prep_pipeline = Pipeline(stages=indexers + encoders + [assembler])
prepared_df = prep_pipeline.fit(df).transform(df).select("features", "churn")

# 4. Train / Test Split (80% Training, 20% Testing)
train_df, test_df = prepared_df.randomSplit([0.8, 0.2], seed=42)

# 5. Train Logistic Regression Model
lr = LogisticRegression(featuresCol="features", labelCol="churn", maxIter=20, regParam=0.01)
lr_model = lr.fit(train_df)

# Display Model Coefficients and Intercept
print("Model Intercept   :", round(lr_model.intercept, 4))
print("Model Coefficients:", [round(float(x), 4) for x in lr_model.coefficients])

# 6. Generate Predictions on Test Set
predictions = lr_model.transform(test_df)
print("\nSample Predictions:")
predictions.select("churn", "prediction", "probability").show(5, truncate=False)

# 7. Evaluate Model with MLlib Metrics (Area Under ROC & Accuracy)
roc_evaluator = BinaryClassificationEvaluator(
    labelCol="churn",
    rawPredictionCol="rawPrediction",
    metricName="areaUnderROC"
)
auc_roc = roc_evaluator.evaluate(predictions)

acc_evaluator = MulticlassClassificationEvaluator(
    labelCol="churn",
    predictionCol="prediction",
    metricName="accuracy"
)
accuracy = acc_evaluator.evaluate(predictions)

print("==========================================")
print(f"Area Under ROC (AUC) : {auc_roc:.4f}")
print(f"Test Set Accuracy    : {accuracy * 100:.2f}%")
print("==========================================")
