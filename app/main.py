from fastapi import FastAPI

from app.schemas import LoanApplicant

from app.predictor import predict

app = FastAPI(
    title="Loan Default Prediction API"
)

@app.get("/")
def home():

    return {

        "message":
        "Loan Default Prediction API"

    }

@app.post("/predict")
def make_prediction(

    applicant: LoanApplicant

):

    return predict(

        applicant.model_dump()

    )