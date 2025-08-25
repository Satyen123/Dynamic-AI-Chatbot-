import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib
import sys
import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "intents.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "intent_pipeline.joblib")

# Load dataset
df = pd.read_csv(DATA_PATH)

# Train pipeline
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("clf", LogisticRegression())
])

pipeline.fit(df["text"], df["intent"])

# Save model
joblib.dump(pipeline, MODEL_PATH)
print(f"✅ Model saved at {MODEL_PATH}")
