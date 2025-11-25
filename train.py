# train.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import IsolationForest
import joblib

# 1. Load processed logs
print("[*] Loading processed.csv ...")
df = pd.read_csv("processed.csv")

# Use only 'message' and 'process' as features
X = df[["message", "process"]]

# 2. Feature engineering: TF-IDF for log message + OneHot for process
preprocess = ColumnTransformer(
    transformers=[
        ("msg_tfidf", TfidfVectorizer(max_features=1000), "message"),
        ("proc_ohe", OneHotEncoder(handle_unknown="ignore"), ["process"])
    ]
)

# 3. Isolation Forest model
#    contamination=0.15 -> treats ~15% of data as anomalies (more aggressive)
model = Pipeline(steps=[
    ("features", preprocess),
    ("clf", IsolationForest(
        n_estimators=300,
        contamination=0.15,
        random_state=42,
        n_jobs=-1
    ))
])

print(f"[*] Training on {len(X)} log lines ...")
model.fit(X)
print("[+] Training complete.")

# 4. Save model
joblib.dump(model, "model.pkl")
print("[+] Model saved -> model.pkl")
