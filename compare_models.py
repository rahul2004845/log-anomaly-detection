# compare_models.py
import pandas as pd
import numpy as np
import joblib
from tensorflow import keras
import matplotlib.pyplot as plt

# 1. Load data
print("[*] Loading processed.csv ...")
df = pd.read_csv("processed.csv")
texts = df["message"].astype(str).values

# 2. Load Isolation Forest pipeline (old model)
print("[*] Loading Isolation Forest model ...")
iso_model = joblib.load("model.pkl")

# 3. Load Autoencoder + TF-IDF
print("[*] Loading Autoencoder and TF-IDF ...")
ae = keras.models.load_model("ae_model.keras")
tfidf = joblib.load("tfidf.pkl")

X_tfidf = tfidf.transform(texts).toarray()

# 4. Isolation Forest scores
X_if = df[["message", "process"]]
features_if = iso_model["features"].transform(X_if)
clf_if = iso_model["clf"]

if_scores_raw = clf_if.decision_function(features_if)
iso_anomaly_score = -if_scores_raw
iso_labels = clf_if.predict(features_if)  # 1 normal, -1 anomaly

df["iso_score"] = iso_anomaly_score
df["iso_label"] = iso_labels

# 5. Autoencoder reconstruction error
print("[*] Computing autoencoder reconstruction errors ...")
recon = ae.predict(X_tfidf, verbose=0)
errors = np.mean((X_tfidf - recon) ** 2, axis=1)  # MSE per sample

df["ae_error"] = errors

# Choose threshold as 95th percentile
threshold = np.quantile(errors, 0.95)
df["ae_label"] = (errors > threshold).astype(int)  # 1 = anomaly, 0 = normal

print(f"[+] Autoencoder threshold (95th percentile): {threshold:.6f}")

# 6. See overlap / differences
iso_anomalies = df[df["iso_label"] == -1]
ae_anomalies = df[df["ae_label"] == 1]

print("\n=== Counts ===")
print(f"Total logs               : {len(df)}")
print(f"IsolationForest anomalies: {len(iso_anomalies)}")
print(f"Autoencoder anomalies    : {len(ae_anomalies)}")

# Common anomalies (caught by both)
common = df[(df["iso_label"] == -1) & (df["ae_label"] == 1)]
print(f"Common anomalies         : {len(common)}")

# 7. Save detailed results
df.to_csv("model_comparison.csv", index=False)
iso_anomalies.to_csv("iso_anomalies.csv", index=False)
ae_anomalies.to_csv("ae_anomalies.csv", index=False)
common.to_csv("common_anomalies.csv", index=False)

print("\n[+] Saved:")
print("    model_comparison.csv  -> full scores and labels")
print("    iso_anomalies.csv     -> IsolationForest anomalies")
print("    ae_anomalies.csv      -> Autoencoder anomalies")
print("    common_anomalies.csv  -> caught by BOTH models")

# 8. Optional: plot distribution of AE errors
plt.hist(errors, bins=50)
plt.axvline(threshold, linestyle="--")
plt.xlabel("Reconstruction error")
plt.ylabel("Count")
plt.title("Autoencoder Reconstruction Error Distribution")
plt.tight_layout()
plt.show()
