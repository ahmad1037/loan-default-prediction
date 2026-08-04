import json
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

def get_feature_names(preprocessor: ColumnTransformer):
    """
    Return feature names after preprocessing.

    Parameters
    ----------
    preprocessor : ColumnTransformer
        A fitted ColumnTransformer.

    Returns
    -------
    list
        List of transformed feature names.
    """
    feature_names = []

    for name, transformer, columns in preprocessor.transformers_:
        if transformer == "drop":
            continue

        if transformer == "passthrough":
            feature_names.extend(columns)
            continue

        # Handle Pipelines
        if hasattr(transformer, "named_steps"):
            transformer = list(transformer.named_steps.values())[-1]

        # Transformers that implement get_feature_names_out()
        if hasattr(transformer, "get_feature_names_out"):
            try:
                names = transformer.get_feature_names_out(columns)
            except TypeError:
                names = transformer.get_feature_names_out()
            feature_names.extend(names)

        else:
            feature_names.extend(columns)

    return list(feature_names)

def remove_identifiers(df):
    """
    Remove identifier columns from the DataFrame.

    Parameters:
    df (pd.DataFrame): The input DataFrame.
    identifier_columns (list): List of identifier column names to remove.

    Returns:
    pd.DataFrame: DataFrame without identifier columns.
    """
    return df.drop(columns=["customer_id"], errors='ignore')

def split_feature_target(df):
    """
    Split the DataFrame into features (X) and target (y).

    Parameters:
    df (pd.DataFrame): The input DataFrame.

    Returns:
    tuple: A tuple containing features (X) and target (y).
    """
    df = df.dropna(subset=["Current_loan_status"])

    X = df.drop(columns=["Current_loan_status"], errors='ignore')
    y = df["Current_loan_status"].copy()

    return X, y

TARGET = "Current_loan_status"

def encode_target(df):
    """
    Encode the target variable 'Current_loan_status' into binary format.

    Parameters:
    df (pd.DataFrame): The input DataFrame.

    Returns:
    pd.DataFrame: DataFrame with encoded target variable.
    """
    if TARGET in df.columns:
        df[TARGET] = df[TARGET].map({"NO DEFAULT": 0, "DEFAULT": 1})
    return df

def feature_types(df):
    """
    Identify numerical and categorical features in the DataFrame.

    Parameters:
    df (pd.DataFrame): The input DataFrame.

    Returns:
    tuple: A tuple containing lists of numerical and categorical feature names.
    """
    numerical = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical = df.select_dtypes(include=["object","category"]).columns.tolist()
    return numerical, categorical

def numerical_pipeline():
    """
    Create a pipeline for numerical features including imputation and scaling.

    Returns:
    sklearn.pipeline.Pipeline: A pipeline for processing numerical features.
    """
    return Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler())
    ])

def categorical_pipeline():
    """
    Create a pipeline for categorical features including imputation and one-hot encoding.

    Returns:
    sklearn.pipeline.Pipeline: A pipeline for processing categorical features.
    """
    return Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

def build_preprocessor(numerical, categorical):
     return ColumnTransformer(
        [   (
                "num",
                numerical_pipeline(),
                numerical
            ),
            (
                "cat",
                categorical_pipeline(),
                categorical
            )
        ]
    )