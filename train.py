import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout, Normalization
from tensorflow.keras.losses import BinaryCrossentropy
from tensorflow.keras.optimizers import Adam

# 1. Load and Clean Data
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df.dropna(inplace=True)

# Select high-impact, easy-to-input features for the web app
features = ["tenure", "MonthlyCharges", "TotalCharges", "Contract", "InternetService"]
X = pd.get_dummies(df[features], drop_first=True).astype("float32")
y = (df["Churn"] == "Yes").astype("float32").values

# Save feature column names for inference in the web app
pd.Series(X.columns).to_json("feature_columns.json")

# 2. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X.values, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Feature Normalization Layer (learns mean & variance from training data only)
norm_layer = Normalization(axis=-1)
norm_layer.adapt(X_train)

# 4. Build Neural Network
model = Sequential([
    norm_layer,
    Dense(units=32, activation="relu"),
    Dropout(0.2),
    Dense(units=16, activation="relu"),
    Dense(units=1, activation="linear")  # Raw logits for numerical stability
])

model.compile(
    loss=BinaryCrossentropy(from_logits=True),
    optimizer=Adam(learning_rate=1e-3),
    metrics=["accuracy"]
)

# 5. Train Model
model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=40,
    batch_size=32,
    verbose=1
)

# 6. Evaluate on Test Set
logits = model.predict(X_test, verbose=0)
probs = tf.nn.sigmoid(logits).numpy().flatten()
preds = (probs >= 0.5).astype(int)

print("\nROC-AUC Score:", round(roc_auc_score(y_test, probs), 4))
print(classification_report(y_test, preds))

# 7. Save Model
model.save("churn_model.keras")
print("Model saved successfully as churn_model.keras")