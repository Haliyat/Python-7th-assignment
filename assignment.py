# assignment.py
# ------------------------------
# Assignment: Data Loading, Analysis, and Visualization using Pandas and Matplotlib
# ------------------------------

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ------------------------------
# Task 1: Load and Explore the Dataset
# ------------------------------
try:
    # Load the Iris dataset
    iris = load_iris(as_frame=True)
    df = iris.frame  # Convert to pandas DataFrame
    
    # Display the first few rows
    print("First 5 rows of the dataset:")
    print(df.head())
    
    # Check data structure
    print("\nDataset Info:")
    print(df.info())
    
    # Check for missing values
    print("\nMissing Values:")
    print(df.isnull().sum())
    
    # Clean dataset (no missing values in iris, but let's show the step)
    df = df.dropna()
    print("\nDataset after cleaning (if needed):")
    print(df.head())
    
except FileNotFoundError:
    print("Error: Dataset file not found.")
except Exception as e:
    print(f"An error occurred: {e}")


# ------------------------------
# Task 2: Basic Data Analysis
# ------------------------------

# Basic statistics
print("\nBasic Statistics:")
print(df.describe())

# Grouping by species and computing mean of numerical columns
print("\nMean values grouped by species:")
grouped = df.groupby("target").mean()
print(grouped)

# Identify interesting finding
print("\nObservation:")
print("Setosa generally has smaller petal length/width compared to Versicolor and Virginica.")


# ------------------------------
# Task 3: Data Visualization
# ------------------------------

# 1. Line chart (trend of sepal length across samples)
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length", color="blue")
plt.title("Line Chart: Sepal Length Across Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar chart (average petal length per species)
plt.figure(figsize=(8,5))
sns.barplot(x="target", y="petal length (cm)", data=df, estimator="mean", palette="viridis")
plt.title("Bar Chart: Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram (distribution of sepal width)
plt.figure(figsize=(8,5))
plt.hist(df["sepal width (cm)"], bins=15, edgecolor="black", color="skyblue")
plt.title("Histogram: Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot (relationship between sepal length and petal length)
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="target", data=df, palette="deep")
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
