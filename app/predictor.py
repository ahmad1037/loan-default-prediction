import pandas as pd

from app.model_loader import (
    MODEL,
    PREPROCESSOR
)

from src.feature_engineering import engineer_features

from src.business_rules import (
    risk_level,
    recommendation
)

def predict(data):

    df = pd.DataFrame([data])

    df = engineer_features(df)

    processed = PREPROCESSOR.transform(df)

    probability = MODEL.predict_proba(
        processed
    )[0][1]

    prediction = int(probability >= 0.50)
    prediction = int(prediction)
    probability = float(probability)
    return {

        "prediction": prediction,

        "default_probability": round(probability,4),

        "risk_level": risk_level(probability),

        "recommendation": recommendation(probability)

    }