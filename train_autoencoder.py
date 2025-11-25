# train_autoencoder.py
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from tensorflow import keras
from tensorflow.keras import layers
import joblib

# 1. Load processed logs
print("[*] Loading processed.csv ...")
df = pd.read_csv("processed.csv")

# We'll use only the 'message' text for the autoencoder
texts = df["message"].astype(str).values

# 2. TF-IDF vectorization (we'll save this tfidf object)
max_features = 2000
print(f"[*] Vectorizing {len(texts)} messages with TF-IDF (max_features={max_features}) ...")
tfidf = TfidfVectorizer(max_features=max_features)
X = tfidf.fit_transform(texts).toarray()   # shape: (n_samples, max_features)

input_dim = X.shape[1]
print(f"[+] Feature dimension: {input_dim}")

# 3. Build autoencoder model
encoding_dim = 64  # bottleneck size

input_layer = keras.Input(shape=(input_dim,))
encoded = layers.Dense(512, activation="relu")(input_layer)
encoded = layers.Dense(encoding_dim, activation="relu")(encoded)

decoded = layers.Dense(512, activation="relu")(encoded)
decoded = layers.Dense(input_dim, activation="sigmoid")(decoded)

autoencoder = keras.Model(inputs=input_layer, outputs=decoded)
autoencoder.compile(optimizer="adam", loss="mse")

autoencoder.summary()

# 4. Train autoencoder (unsupervised)
print("[*] Training autoencoder ...")
history = autoencoder.fit(
    X,
    X,
    epochs=20,
    batch_size=128,
    shuffle=True,
    validation_split=0.1,
    verbose=1
)

print("[+] Training complete.")

# 5. Save model and tfidf transformer
autoencoder.save("ae_model.keras")
joblib.dump(tfidf, "tfidf.pkl")

print("[+] Saved autoencoder -> ae_model.keras")
print("[+] Saved TF-IDF transformer -> tfidf.pkl")
