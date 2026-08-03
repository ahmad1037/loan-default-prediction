import pandas as pd
import joblib
import json
from src.data_loader import load_data
from src.preprocessing import remove_identifiers, encode_target, feature_types, build_preprocessor, split_feature_target
from src.feature_engineering import engineer_features
from src.split_data import split_dataset
from src.config import ARTIFACTS_DIR

df = load_data()
df = remove_identifiers(df)
df = encode_target(df)
df = engineer_features(df)
X, y = split_feature_target(df)
categorical_features, numerical_features = feature_types(X)
preprocessor = build_preprocessor(categorical_features, numerical_features)
(X_train, X_valid, X_test, y_train, y_valid, y_test) = split_dataset(X, y)
X_train_preprocessed = preprocessor.fit_transform(X_train)
X_valid_preprocessed = preprocessor.transform(X_valid)
X_test_preprocessed = preprocessor.transform(X_test)
joblib.dump(preprocessor, ARTIFACTS_DIR / "preprocessor.joblib")

with open(
    ARTIFACTS_DIR / "feature_names.json",
    "w"
) as f:
    json.dump(
        {
            "numerical": numerical_features,
            "categorical": categorical_features
        },
        f,
        indent=4
    )

metadata = {
    "target": "Current_loan_status",
    "train_size": 0.70,
    "validation_size": 0.15,
    "test_size": 0.15,
    "engineered_features": [
        "loan_income_ratio",
        "estimated_interest",
        "age_group",
        "income_group",
        "credit_experience"
    ]
}

with open(
    ARTIFACTS_DIR / "metadata.json",
    "w"
) as f:
    json.dump(metadata, f, indent=4)