import pandas as pd, numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

df = pd.read_csv("star classification csv.csv")
df.columns = ["temp", "lum", "radius", "mv", "type", "color", "spectral"]

# Clean color: "Blue White", "Blue white ", "Blue-white" -> "blue-white"
df["color"] = df["color"].str.strip().str.lower().str.replace(" ", "-")

# Log features (luminosity and radius span many orders of magnitude)
df["log_lum"] = np.log10(df["lum"])
df["log_radius"] = np.log10(df["radius"])

# H-R diagram
plt.scatter(df["temp"], df["log_lum"], c=df["type"], cmap="viridis", s=20)
plt.gca().invert_xaxis()
plt.xlabel("Temperature (K)"); plt.ylabel("log10 Luminosity")
plt.title("H-R Diagram"); plt.colorbar(label="Star type"); plt.show()

# Model comparison across feature sets
feature_sets = {
    "temp + lum":          ["temp", "lum"],
    "temp + log_lum":      ["temp", "log_lum"],
    "temp + log_lum + mv": ["temp", "log_lum", "mv"],
    "all numeric":         ["temp", "log_lum", "log_radius", "mv"],
}
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=0),
    "KNN":           KNeighborsClassifier(),
    "Random Forest": RandomForestClassifier(random_state=0),
}

rows = []
for fname, cols in feature_sets.items():
    for mname, model in models.items():
        pipe = make_pipeline(StandardScaler(), model)
        scores = cross_val_score(pipe, df[cols], df["type"], cv=5)
        rows.append((fname, mname, scores.mean(), scores.std()))

results = pd.DataFrame(rows, columns=["features", "model", "mean_acc", "std"])
print(results.pivot(index="features", columns="model", values="mean_acc").round(3))

# Detailed look at one model on a held-out test set
cols = feature_sets["all numeric"]

X_tr, X_te, y_tr, y_te = train_test_split(
    df[cols], df["type"], test_size=0.2, stratify=df["type"], random_state=0)
rf = RandomForestClassifier(random_state=0).fit(X_tr, y_tr)
print(classification_report(y_te, rf.predict(X_te)))
ConfusionMatrixDisplay.from_estimator(rf, X_te, y_te); plt.show()
print(dict(zip(cols, rf.feature_importances_.round(3))))