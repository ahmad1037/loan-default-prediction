import pandas as pd

def dataset_overview(df):

    print("=" * 60)
    print("Dataset Shape")
    print(df.shape)

    print("\nColumn Names")
    print(df.columns.tolist())

    print("\nData Types")
    print(df.dtypes)

    print("\nMissing Values")
    print(df.isnull().sum())

def summary_statistics(df):

    return df.describe(include="all").T

def duplicate_rows(df):

    duplicates = df.duplicated().sum()

    print(f"Duplicate Rows: {duplicates}")

    return duplicates

def missing_values(df):

    missing = df.isnull().sum()

    missing = missing[missing > 0]

    missing = missing.sort_values(
        ascending=False
    )

    return missing

def feature_types(df):

    categorical = df.select_dtypes(
        include=["object"]
    ).columns.tolist()

    numerical = df.select_dtypes(
        include=["number"]
    ).columns.tolist()

    return categorical, numerical

def target_distribution(df):

    distribution = (
        df["Current_loan_status"]
        .value_counts()
    )

    percentage = (
        df["Current_loan_status"]
        .value_counts(normalize=True)
        * 100
    )

    print(distribution)
    print()
    print(percentage)

    return distribution