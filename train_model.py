"""
train_model.py
--------------
Loads the placement dataset, trains a Random Forest classifier to predict
whether a student will be placed, prints the accuracy, and saves the trained
model to placement_model.pkl using joblib.

Run with:  python train_model.py
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ---------------------------------------------------------------------------
# 1. Load the dataset
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

print("Loading dataset from placement.csv ...")
data = pd.read_csv(BASE_DIR / "placement.csv")

# The five input columns the model learns from.
feature_columns = [
    "CGPA",
    "Aptitude_Score",
    "Communication_Score",
    "Projects_Completed",
    "Internships_Completed",
]

X = data[feature_columns]   # features
y = data["Placed"]          # target (0 = Not Placed, 1 = Placed)

print(f"Dataset loaded: {len(data)} student records.\n")

# ---------------------------------------------------------------------------
# 2. Split into training and testing sets
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------------------------------------------------------
# 3. Train the Random Forest model
# ---------------------------------------------------------------------------
print("Training Random Forest model ...")
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# ---------------------------------------------------------------------------
# 4. Evaluate the model
# ---------------------------------------------------------------------------
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

# ---------------------------------------------------------------------------
# 5. Save the trained model to disk
# ---------------------------------------------------------------------------
joblib.dump(model, BASE_DIR / "placement_model.pkl")
print("\nTrained model saved as placement_model.pkl")
