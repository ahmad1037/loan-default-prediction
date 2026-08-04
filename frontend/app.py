import streamlit as st

from api import predict

st.title("🏦 Loan Default Prediction")

customer_age = st.number_input(
    "Customer Age",
    18,
    100,
    30
)

customer_income = st.number_input(
    "Annual Income",
    1000,
    500000,
    50000
)

home_ownership = st.selectbox(

    "Home Ownership",

    [

        "RENT",

        "OWN",

        "MORTGAGE",

        "OTHER"

    ]

)

employment_duration = st.number_input(

    "Employment Duration",

    0,

    50,

    5

)

loan_intent = st.selectbox(

    "Loan Purpose",

    [

        "PERSONAL",

        "EDUCATION",

        "MEDICAL",

        "VENTURE",

        "HOMEIMPROVEMENT",

        "DEBTCONSOLIDATION"

    ]

)

loan_grade = st.selectbox(

    "Loan Grade",

    [

        "A","B","C","D","E","F","G"

    ]

)

loan_amnt = st.number_input(

    "Loan Amount",

    100,

    100000,

    10000

)

loan_int_rate = st.number_input(

    "Interest Rate",

    0.0,

    50.0,

    10.0

)

term_years = st.number_input(

    "Loan Term (Years)",

    1,

    30,

    5

)

historical_default = st.selectbox(

    "Historical Default",

    [

        "Yes",

        "No"

    ]

)

cred_hist_length = st.number_input(

    "Credit History Length",

    0,

    50,

    8

)
if st.button("Predict"):

    applicant = {

        "customer_age": customer_age,

        "customer_income": customer_income,

        "home_ownership": home_ownership,

        "employment_duration": employment_duration,

        "loan_intent": loan_intent,

        "loan_grade": loan_grade,

        "loan_amnt": loan_amnt,

        "loan_int_rate": loan_int_rate,

        "term_years": term_years,

        "historical_default": historical_default,

        "cred_hist_length": cred_hist_length

    }

    result = predict(applicant)

    st.success(result)

    st.metric(
        "Default Probability",
        f"{result['default_probability']:.2%}"
    )

    st.write(f"**Risk Level:** {result['risk_level']}")
    st.write(f"**Recommendation:** {result['recommendation']}")