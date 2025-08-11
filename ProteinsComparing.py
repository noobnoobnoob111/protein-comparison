import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

data = pd.DataFrame({
    "Name": [
        "WONDER", "TobePRO", "R Line", "PWR", "PUREPROTEIN", "MAXLER", "CYBERMASS",
        "ELEMENTICA", "E SATOH", "Dr. Hoffman", "Do4a Lab", "GLS", "Vita Meal", "BIOVIN", "Atletic Beef"
    ],
    "Weight_g": [420, 900, 1000, 900, 420, 450, 900, 900, 450, 908, 900, 900, 450, 908, 500],
    "Protein_%": [65.4, 70.3, 60.5, 55.8, 84.5, 74.3, 57.3, 48.0, 67.5, 5.8, 55.25, 61.8, 73.0, 63.8, 96.8],
    "Fat_%": [4.7, 5.5, 4.8, 3.5, 2.5, 5.8, 5.3, 2.5, 3.3, 2.4, 5.6, 5.4, 3.0, 3.1, 0.2],
    "Carbs_g": [13.86, 9.8, 24.8, 24.0, 6.0, 7.0, 16.0, 10.4, 3.0, 13.2, 4.7, 12.0, 13.2, 13.7, 0.1],
    "Price_KZT": [9462, 10391, 18184, 10768, 8675, 9927, 11051, 8998, 8850, 6414, 13871, 9230, 6111, 9260, 7787]
})

# Derived metrics
data["Protein_per_100g"] = data["Protein_%"]
data["Fat_per_100g"] = data["Fat_%"]
data["Carbs_per_100g"] = (data["Carbs_g"] / data["Weight_g"]) * 100
data["Total_protein_g"] = (data["Protein_%"] / 100) * data["Weight_g"]
data["Price_per_g_protein"] = (data["Price_KZT"] / data["Total_protein_g"]).round(2)

# BFC Score: Protein-Fat-Carbs
def pfc_score(row):
    score = 0
    if row["Protein_per_100g"] >= 70:
        score += 2
    elif row["Protein_per_100g"] >= 60:
        score += 1
    if row["Fat_per_100g"] > 5:
        score -= 1
    if row["Carbs_per_100g"] > 12:
        score -= 1
    return score

data["PFC_score"] = data.apply(pfc_score, axis=1)

# Clustering
features = ["Protein_per_100g", "Fat_per_100g", "Carbs_per_100g", "Price_per_g_protein"]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(data[features])
kmeans = KMeans(n_clusters=3, random_state=42)
data["Cluster"] = kmeans.fit_predict(X_scaled)

# Visualization
plt.figure(figsize=(12, 8))
sns.scatterplot(
    x=data["Protein_per_100g"],
    y=data["Price_per_g_protein"],
    hue=data["Cluster"],
    palette="Set2",
    s=120
)
for i in range(len(data)):
    plt.text(
        data["Protein_per_100g"][i] + 0.5,
        data["Price_per_g_protein"][i] + 0.1,
        data["Name"][i],
        fontsize=9
    )
plt.title("Clusters by Protein Content and Price per g", fontsize=16)
plt.xlabel("Protein per 100g (%)")
plt.ylabel("Price per gram of protein (₸)")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# Final Table
result = data[[
    "Name", "Protein_per_100g", "Fat_per_100g", "Carbs_per_100g",
    "Price_per_g_protein", "PFC_score", "Cluster"
]].sort_values("PFC_score", ascending=False)

print("\nFinal Table:")
print(result.to_string(index=False))
