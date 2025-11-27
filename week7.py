# ===============================
# DATA ANALYSIS AND VISUALIZATION
# ===============================

# Task 1: Load and Explore the Dataset

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

print("=== TASK 1: Load and Explore the Dataset ===")

try:
    # Load the Iris dataset
    iris_data = load_iris()

    # Convert to DataFrame
    df = pd.DataFrame(iris_data.data, columns=iris_data.feature_names)
    df['species'] = iris_data.target
    df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

    print("✅ Dataset loaded successfully!\n")

except FileNotFoundError:
    print("❌ File not found. Please check the file path.")
    exit()
except Exception as e:
    print(f"⚠️ An error occurred: {e}")
    exit()

# Display first few rows
print("📊 First 5 rows of the dataset:")
print(df.head(), "\n")

# Display info
print("🔍 Dataset Info:")
print(df.info(), "\n")

# Check missing values
print("🕳️ Missing Values:")
print(df.isnull().sum(), "\n")

# Clean dataset if missing values exist
df = df.dropna()
print("✅ Missing values handled (none found in this dataset).\n")


# Task 2: Basic Data Analysis
print("=== TASK 2: Basic Data Analysis ===")

# Basic statistics
print("\n📈 Basic Statistics:")
print(df.describe(), "\n")

# Group by species and compute means
group_means = df.groupby('species').mean(numeric_only=True)
print("📚 Average Measurements by Species:")
print(group_means, "\n")

# Observations
print("🔎 Insights:")
print("→ Iris Virginica generally has the largest petal and sepal dimensions.")
print("→ Iris Setosa tends to have the smallest petals.\n")


# Task 3: Data Visualization
print("=== TASK 3: Data Visualization ===")

# Use seaborn’s style
sns.set(style="whitegrid")

# 1️⃣ Line Chart
plt.figure(figsize=(8,5))
plt.plot(df.index, df['sepal length (cm)'], color='blue')
plt.title("Trend of Sepal Length (by Sample Index)")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.show()

# 2️⃣ Bar Chart
plt.figure(figsize=(8,5))
sns.barplot(x='species', y='petal length (cm)', data=df, palette='viridis')
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3️⃣ Histogram
plt.figure(figsize=(8,5))
plt.hist(df['sepal width (cm)'], bins=10, color='skyblue', edgecolor='black')
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4️⃣ Scatter Plot
plt.figure(figsize=(8,5))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df, palette='deep')
plt.title("Sepal Length vs Petal Length by Species")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title='Species')
plt.show()

print("\n✅ All tasks completed successfully!")
