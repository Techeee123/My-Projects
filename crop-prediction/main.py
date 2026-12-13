"""Suggest a crop from temperature, rainfall and soil pH (synthetic data)."""
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

CROPS = {"rice": (27, 200, 6.0), "wheat": (18, 70, 6.8), "maize": (24, 110, 6.2), "potato": (17, 90, 5.4)}
rng = np.random.default_rng(42)
X = pd.DataFrame(np.vstack([rng.normal(m, (2.5, 20, 0.3), (300, 3)) for m in CROPS.values()]),
                 columns=["temperature", "rainfall", "ph"])
y = np.repeat(list(CROPS), 300)
Xtr, Xte, ytr, yte = train_test_split(X, y, stratify=y, random_state=42)
models = [DecisionTreeClassifier(random_state=42), KNeighborsClassifier(), RandomForestClassifier(random_state=42)]
for m in models:
    print(type(m).__name__, round(m.fit(Xtr, ytr).score(Xte, yte), 3))
sample = pd.DataFrame([[26, 190, 6.1]], columns=X.columns)
print("Suggested crop:", models[-1].predict(sample)[0])
