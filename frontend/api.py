import requests

API_URL = "http://localhost:8000/predict"

def predict(data):

    response = requests.post(

        API_URL,

        json=data

    )

    return response.json()