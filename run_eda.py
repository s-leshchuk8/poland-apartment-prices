import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# 1. Завантаження очищених даних
df = pd.read_csv("data/apartments_jan2024_clean.csv")
print(f"Завантажено рядків: {len(df)}")

# 2. Descriptive Statistics
cols = ["price_per_m2", "log_price_per_m2", "poiCount", "centreDistance"]
desc_list = []

for col in cols:
    s = df[col].dropna()
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    desc_list.append({
        "variable": col,
        "count": len(s),
        "mean": round(s.mean(), 4),
        "median": round(s.median(), 4),
        "variance": round(s.var(), 4),
        "std": round(s.std(), 4),
        "min": round(s.min(), 4),
        "Q1": round(q1, 4),
        "Q3": round(q3, 4),
        "IQR": round(q3 - q1, 4),
        "max": round(s.max(), 4),
        "skewness": round(stats.skew(s), 4),
        "kurtosis": round(stats.kurtosis(s), 4)
    })

desc_df = pd.DataFrame(desc_list)
desc_df.to_csv("results/eda_descriptive_stats.csv", index=False)
print("\nОписова статистика збережена в results/eda_descriptive_stats.csv")
print(desc_df[["variable", "mean", "median", "std", "skewness", "kurtosis"]])

# Перевірка викидів poiCount
zero_poi = (df["poiCount"] == 0).sum()
high_poi = (df["poiCount"] > 100).sum()
print(f"\nКвартир без POI (0): {zero_poi}, квартир з >100 POI: {high_poi}")

# 3. Зведена таблиця по містах (Confounding analysis)
city_summary = (
    df.groupby("city")
    .agg(
        listings_count=("id", "count"),
        share_pct=("id", lambda x: round(len(x) / len(df) * 100, 2)),
        mean_price_m2=("price_per_m2", lambda x: round(x.mean(), 1)),
        median_price_m2=("price_per_m2", lambda x: round(x.median(), 1)),
        mean_log_price=("log_price_per_m2", lambda x: round(x.mean(), 4)),
        median_distance_km=("centreDistance", lambda x: round(x.median(), 2)),
        median_poi=("poiCount", lambda x: round(x.median(), 1))
    )
    .sort_values(by="listings_count", ascending=False)
)
city_summary.to_csv("results/eda_city_summary.csv")
print("Зведена таблиця по містах збережена в results/eda_city_summary.csv")

# Налаштування стилю графіків
sns.set_theme(style="whitegrid")

# Графік 1: Гістограми ціни до та після логарифмування
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.histplot(df["price_per_m2"], bins=40, kde=True, ax=axes[0], color="#4C72B0")
axes[0].set_title(f"Price per m² (Skewness = {stats.skew(df['price_per_m2']):.2f})")
axes[0].set_xlabel("Price per m² (PLN)")

sns.histplot(df["log_price_per_m2"], bins=40, kde=True, ax=axes[1], color="#55A868")
axes[1].set_title(f"Log Price per m² (Skewness = {stats.skew(df['log_price_per_m2']):.2f})")
axes[1].set_xlabel("Log Price per m²")

plt.tight_layout()
plt.savefig("figures/01_price_distribution.png", dpi=300)
plt.close()

# Графік 2: Розподіли poiCount та centreDistance
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
sns.histplot(df["poiCount"], bins=40, ax=axes[0, 0], color="#DD8452")
axes[0, 0].set_title("Histogram of poiCount (within 500m)")
sns.boxplot(x=df["poiCount"], ax=axes[1, 0], color="#DD8452")
axes[1, 0].set_title("Boxplot of poiCount")

sns.histplot(df["centreDistance"], bins=40, ax=axes[0, 1], color="#8172B3")
axes[0, 1].set_title("Histogram of centreDistance (km)")
sns.boxplot(x=df["centreDistance"], ax=axes[1, 1], color="#8172B3")
axes[1, 1].set_title("Boxplot of centreDistance (km)")

plt.tight_layout()
plt.savefig("figures/02_poi_and_distance_dist.png", dpi=300)
plt.close()

# Графік 3: Ціни за містами (Boxplot)
order = df.groupby("city")["price_per_m2"].median().sort_values(ascending=False).index
plt.figure(figsize=(12, 6))
sns.boxplot(data=df, x="city", y="price_per_m2", order=order, palette="viridis")
plt.xticks(rotation=45, ha="right")
plt.title("Apartment Price per m² by City (sorted by median)")
plt.xlabel("City")
plt.ylabel("Price per m² (PLN)")
plt.tight_layout()
plt.savefig("figures/03_prices_by_city.png", dpi=300)
plt.close()

# Графік 4: Матриця кореляцій (Пірсон)
plt.figure(figsize=(7, 5))
corr_matrix = df[cols].corr(method="pearson")
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Pearson Correlation Matrix")
plt.tight_layout()
plt.savefig("figures/04_correlation_matrix.png", dpi=300)
plt.close()

# Графік 5: Scatterplots (POI vs Price та Distance vs Price)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.regplot(
    data=df, x="poiCount", y="price_per_m2",
    scatter_kws={"alpha": 0.15, "s": 10}, line_kws={"color": "red"}, ax=axes[0]
)
axes[0].set_title("poiCount vs Price per m²")
axes[0].set_xlabel("Number of Amenities within 500m")
axes[0].set_ylabel("Price per m² (PLN)")

sns.regplot(
    data=df, x="centreDistance", y="price_per_m2",
    scatter_kws={"alpha": 0.15, "s": 10}, line_kws={"color": "red"}, ax=axes[1]
)
axes[1].set_title("centreDistance vs Price per m²")
axes[1].set_xlabel("Distance to City Centre (km)")
axes[1].set_ylabel("Price per m² (PLN)")

plt.tight_layout()
plt.savefig("figures/05_scatterplots.png", dpi=300)
plt.close()

print("Усі 5 графіків успішно збережено у папку figures/!")
