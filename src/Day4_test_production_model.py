
from pathlib import Path
import sys
import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.Day3_preprocessing import load_dataset, split_dataset

# 1. Load saved production model

MODEL_PATH = ROOT_DIR / "models" / "day4_xgboost_ensemble.joblib"
OUTPUT_DIR = ROOT_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = OUTPUT_DIR / "day4_production_predictions.csv"

model = joblib.load(MODEL_PATH)

print("Production model loaded successfully!")


# 2. Load test data

X, y = load_dataset()

X_train, X_test, y_train, y_test = split_dataset(X, y)


# 3. Predict using saved model

predictions = model.predict(X_test.head(5))

probabilities = model.predict_proba(X_test.head(5))[:, 1]


# 4. Display predictions

print("\nCUSTOMER CHURN PREDICTIONS")
print("=" * 50)

prediction_rows = []
for i, (prediction, probability) in enumerate(
    zip(predictions, probabilities)
):

    churn_status = "Yes" if prediction == 1 else "No"

    print(f"\nCustomer {i + 1}")
    print("Predicted Churn:", churn_status)
    print("Churn Probability:", round(float(probability), 4))

    prediction_rows.append({
        "Customer": i + 1,
        "Predicted_Churn": churn_status,
        "Churn_Probability": round(float(probability), 4)
    })

pd.DataFrame(prediction_rows).to_csv(OUTPUT_PATH, index=False)
print("\nPredictions saved:", OUTPUT_PATH)

print("\nProduction model verification completed!")
