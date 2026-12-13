"""Classify review sentiment with TF-IDF and logistic regression (tiny demo data)."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

pos = ["great", "excellent", "amazing", "good", "fantastic", "reliable"]
neg = ["bad", "terrible", "poor", "awful", "disappointing", "broken"]
items = ["phone", "service", "food", "delivery", "laptop", "app"]
texts = [f"the {i} was {w}" for w in pos + neg for i in items]
labels = [1] * 36 + [0] * 36
Xtr, Xte, ytr, yte = train_test_split(texts, labels, stratify=labels, random_state=42)
model = make_pipeline(TfidfVectorizer(), LogisticRegression()).fit(Xtr, ytr)
print(classification_report(yte, model.predict(Xte), target_names=["negative", "positive"]))
print(model.predict(["the food was excellent", "the app was terrible"]))
