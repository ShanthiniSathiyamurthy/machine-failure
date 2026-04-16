# =========================
# MACHINE FAILURE MODEL
# =========================

import pandas as pd
import joblib

# Load dataset
df = pd.read_csv("machine.csv")

# Clean column names
df.columns = df.columns.str.strip()

# 🔍 Use only numeric features (drop date & device)
X = df.drop(['date', 'device', 'failure'], axis=1)
y = df['failure']

# Handle missing values (just in case)
X = X.fillna(0)

# Train-test split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model (fast + good)
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=50,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)

# Evaluation
from sklearn.metrics import classification_report

preds = model.predict(X_test)
print(classification_report(y_test, preds))

# Save model
joblib.dump(model, "machine_model.pkl")

print("✅ Model saved as machine_model.pkl")