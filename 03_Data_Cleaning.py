# Notebook: 03_Data_Cleaning.ipynb
# Purpose: Data cleaning pipeline based on 5 principles:
# 1. Data Integrity
# 2. Missing Data Handling
# 3. Duplicate Removal
# 4. Standardization
# 5. Outlier Detection
# Input: data/AB_NYC_2019.csv


import pandas as pd
import os

# Ensure outputs folder exists
os.makedirs("outputs", exist_ok=True)

# ------------------------------
# 1. Data Integrity
# ------------------------------
df = pd.read_csv("data/AB_NYC_2019.csv")
print(f"✅ Data loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")

# Quick integrity check
print("\nColumns:", df.columns.tolist())
print("Null values per column:\n", df.isnull().sum())

# ------------------------------
# 2. Missing Data Handling
# ------------------------------
# Example: fill 'reviews_per_month' with median if present
if "reviews_per_month" in df.columns:
    df["reviews_per_month"] = df["reviews_per_month"].fillna(df["reviews_per_month"].median())

# Drop rows still containing NA values
before_na = df.shape[0]
df = df.dropna()
after_na = df.shape[0]
print(f"Removed {before_na - after_na} rows with missing values")

# ------------------------------
# 3. Duplicate Removal
# ------------------------------
before_dupes = df.shape[0]
df = df.drop_duplicates()
after_dupes = df.shape[0]
print(f"Removed {before_dupes - after_dupes} duplicate rows")

# ------------------------------
# 4. Standardization
# ------------------------------
# Ensure consistent column naming (lowercase, underscores)
df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

# Example: ensure price is numeric and positive
if "price" in df.columns:
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df[df["price"] >= 0]

# ------------------------------
# 5. Outlier Detection (IQR method on 'price')
# ------------------------------
if "price" in df.columns:
    Q1 = df["price"].quantile(0.25)
    Q3 = df["price"].quantile(0.75)
    IQR = Q3 - Q1
    before_outliers = df.shape[0]
    df = df[(df["price"] >= Q1 - 1.5 * IQR) & (df["price"] <= Q3 + 1.5 * IQR)]
    after_outliers = df.shape[0]
    print(f"Removed {before_outliers - after_outliers} outliers from 'price'")

# ------------------------------
# Save Cleaned Dataset
# ------------------------------
df.to_csv("outputs/cleaned_data.csv", index=False)
print("\n✅ Final cleaned dataset saved to outputs/cleaned_data.csv")
print(f"Final shape: {df.shape[0]} rows, {df.shape[1]} columns")
