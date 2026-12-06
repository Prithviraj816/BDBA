# !pip install pyspark findspark 

from pyspark.sql import SparkSession
spark = SparkSession.builder \
.appName("Practical3_Parquet_JSON_SQL") \
.master("local[*]") \
.getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
# Step A: Generate sample JSON and Parquet files for self-contained execution
sample_employees = [
{"emp_id": 101, "name": "Aarav", "dept": "Data Eng", "salary": 95000},
{"emp_id": 102, "name": "Diya", "dept": "AI/ML", "salary": 115000},
{"emp_id": 103, "name": "Rohan", "dept": "Data Eng", "salary": 88000},
{"emp_id": 104, "name": "Sneha", "dept": "Cloud", "salary": 105000}
]
seed_df = spark.createDataFrame(sample_employees)
seed_df.write.mode("overwrite").json("employees.json")
seed_df.write.mode("overwrite").parquet("employees.parquet")
# Step B: Read JSON and Parquet files into DataFrames
json_df = spark.read.json("employees.json")
parquet_df = spark.read.parquet("employees.parquet")
# Step C: Inspect Schemas
print("--- JSON DataFrame Schema ---")
json_df.printSchema()
print("--- Parquet DataFrame Schema ---")
parquet_df.printSchema()
# Step D: Register Temporary Views and Run Spark SQL Queries
parquet_df.createOrReplaceTempView("employees")
sql_result = spark.sql("""
SELECT dept,
COUNT(emp_id) AS employee_count,
ROUND(AVG(salary), 2) AS avg_salary,
MAX(salary) AS highest_salary
FROM employees
GROUP BY dept
ORDER BY avg_salary DESC
""")
print("--- Spark SQL Aggregation Result ---")
sql_result.show()
spark.stop()
