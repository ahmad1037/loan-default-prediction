import requests

API_URL = "http://api:8000/predict"

def predict(data):

    response = requests.post(

        API_URL,

        json=data

    )

    return response.json()