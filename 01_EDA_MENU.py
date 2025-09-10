import pandas as pd
import matplotlib.pyplot as plt
import os

# Ensure outputs folder exists
os.makedirs("outputs", exist_ok=True)

# Load dataset
df = pd.read_csv("data/menu.csv")

# Quick overview
print("Dataset shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nFirst 5 rows:\n", df.head())

# Summary statistics
summary = df.describe()
summary.to_csv("outputs/menu_summary.csv")
print("\nSummary statistics saved to outputs/menu_summary.csv")

# ---- Visualization Section ---- #

# Calories distribution
plt.figure(figsize=(8,5))
df["Calories"].hist(bins=30, color="orange", edgecolor="black")
plt.title("Distribution of Calories in Menu Items")
plt.xlabel("Calories")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("outputs/calories_distribution.png")
plt.close()

# Average nutrition by category
nutrients = ["Calories", "Total Fat", "Carbohydrates", "Protein"]
avg_by_category = df.groupby("Category")[nutrients].mean()

avg_by_category.plot(kind="bar", figsize=(10,6))
plt.title("Average Nutrition by Category")
plt.ylabel("Mean Value")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/avg_nutrition_by_category.png")
plt.close()

# Top 10 highest calorie items
top10 = df.nlargest(10, "Calories")[["Item", "Calories"]]
plt.figure(figsize=(10,5))
plt.barh(top10["Item"], top10["Calories"], color="red")
plt.title("Top 10 Highest Calorie Menu Items")
plt.xlabel("Calories")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("outputs/top10_calories.png")
plt.close()

print("\n✅ Analysis complete! Check the 'outputs' folder for graphs and summary CSV.")
