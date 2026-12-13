"""Retrieve the passage that best answers a question (retrieval step of RAG, no LLM)."""
import sys
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

text = (Path(__file__).parent / "sample.txt").read_text()
chunks = [c.strip() for c in text.split("\n\n") if c.strip()]
vec = TfidfVectorizer(stop_words="english")
matrix = vec.fit_transform(chunks)
question = " ".join(sys.argv[1:]) or "How many days of annual leave do staff get?"
scores = cosine_similarity(vec.transform([question]), matrix)[0]
best = scores.argmax()
print("Q:", question)
print("A:", chunks[best] if scores[best] > 0 else "Not found in the document.")
