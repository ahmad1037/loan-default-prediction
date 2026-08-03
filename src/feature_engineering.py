import pandas as pd

def create_loan_income_ratio(df):
    """
    Create a new feature 'LoanIncomeRatio' by dividing 'LoanAmount' by 'ApplicantIncome'.
    """
    df["loan_amnt"] = (
    df["loan_amnt"]
    .astype(str)
    .str.replace("£", "", regex=False)
    .str.replace(",", "", regex=False)
    .str.strip()
)

    df["loan_amnt"] = pd.to_numeric(
    df["loan_amnt"],
    errors="coerce"
)
    df["loan_amnt"] = pd.to_numeric(df["loan_amnt"], errors="coerce")
    df["customer_income"] = pd.to_numeric(df["customer_income"], errors="coerce")
    if "loan_amnt" in df.columns and "customer_income" in df.columns:
        df['Loan_Income_Ratio'] = df['loan_amnt'] / df['customer_income']
    return df

def estimated_interest_rate(df):
    """
    Create a new feature 'EstimatedInterestRate' by estimating the interest rate based on 'loan_amnt' and 'loan_term'.
    """
    if "loan_amnt" in df.columns and "loan_term" in df.columns:
        df['Estimated_Interest_Rate'] = (df['loan_amnt'] / df['loan_int_rate']) * 100
    return df

def age_group(df):
    """
    Create a new feature 'AgeGroup' by categorizing 'customer_age' into age groups.
    """
    if "customer_age" in df.columns:
        bins = [25, 35, 50, 65, 100]
        labels = ["Young", "Adult", "Middle-aged", "Senior"]
        df['Age_Group'] = pd.cut(df['customer_age'], bins=bins, labels=labels)
    return df

def income_group(df):
    """
    Create a new feature 'IncomeGroup' by categorizing 'customer_income' into income groups.
    """
    if "customer_income" in df.columns:
        bins = [0, 30000, 60000, 100000, 6000000]
        labels = ["Low", "Medium", "High", "Very High"]
        df['Income_Group'] = pd.cut(df['customer_income'], bins=bins, labels=labels)
    return df
def credit_experience(df):
    """
    Create a new feature 'CreditExperience' by categorizing 'credit_history_length' into experience groups.
    """
    if "cred_hist_length" in df.columns:
        df['Credit_Experience'] = (
            df["customer_age"] - df["cred_hist_length"]
        )
    return df

def engineer_features(df):
    """
    Apply all feature engineering functions to the DataFrame.
    """
    df = create_loan_income_ratio(df)
    df = estimated_interest_rate(df)
    df = age_group(df)
    df = income_group(df)
    df = credit_experience(df)
    return df