# detect.py
import pandas as pd
import joblib

# 1. Load data and model
print("[*] Loading processed.csv and model.pkl ...")
df = pd.read_csv("processed.csv")
model = joblib.load("model.pkl")

X = df[["message", "process"]]

# 2. Get anomaly scores and labels
#    IsolationForest: higher decision_function = more normal
#    We'll invert it so: higher anomaly_score = more anomalous
print("[*] Computing anomaly scores ...")
features = model["features"].transform(X)
clf = model["clf"]

scores = clf.decision_function(features)
labels = clf.predict(features)        # 1 = normal, -1 = anomaly

df["anomaly_score"] = -scores         # invert -> bigger = more anomalous
df["anomaly_label"] = labels

# 3. All anomalies (label = -1)
anomalies = df[df["anomaly_label"] == -1].copy()
anomalies = anomalies.sort_values("anomaly_score", ascending=False)

# 4. Strong anomalies = top 5% by anomaly_score
if len(df) > 0:
    threshold = df["anomaly_score"].quantile(0.95)
    strong_anomalies = df[df["anomaly_score"] >= threshold].copy()
    strong_anomalies = strong_anomalies.sort_values("anomaly_score", ascending=False)
else:
    strong_anomalies = df.iloc[0:0].copy()  # empty dataframe

# 5. Save results
anomalies.to_csv("anomalies.csv", index=False)
strong_anomalies.to_csv("strong_anomalies.csv", index=False)

# 6. Print summary
print("\n========== SUMMARY ==========")
print(f"Total log lines       : {len(df)}")
print(f"Detected anomalies    : {len(anomalies)}")
print(f"Strong anomalies (5%) : {len(strong_anomalies)}")
print("=============================\n")

print("[+] anomalies.csv        -> all detected anomalies (label = -1)")
print("[+] strong_anomalies.csv -> only strongest anomalies (top 5% by score)")

print("\nTop 10 strong anomalies:")
cols_to_show = ["timestamp", "process", "message", "anomaly_score"]
print(strong_anomalies[cols_to_show].head(10))
