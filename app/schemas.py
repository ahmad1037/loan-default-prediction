from pydantic import BaseModel

class LoanApplicant(BaseModel):

    customer_age: float

    customer_income: float

    home_ownership: str

    employment_duration: float

    loan_intent: str

    loan_grade: str

    loan_amnt: float

    loan_int_rate: float

    term_years: float

    historical_default: str

    cred_hist_length: float