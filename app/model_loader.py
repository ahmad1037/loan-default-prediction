import joblib

import joblib

MODEL = joblib.load(
    "models/best_model.joblib"
)

PREPROCESSOR = joblib.load(
    "artifacts/preprocessor.joblib"
)