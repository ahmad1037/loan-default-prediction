import pandas as pd

from src.metrics import calculate_metrics

def evaluate_models(

    models,

    X_train,

    y_train,

    X_valid,

    y_valid

):

    results=[]

    trained_models={}

    for name, model in models.items():

        print(f"Training {name}...")

        model.fit(

            X_train,

            y_train

        )

        metrics = calculate_metrics(

            model,

            X_valid,

            y_valid

        )

        metrics["Model"]=name

        results.append(metrics)

        trained_models[name]=model

    results = pd.DataFrame(results)

    return results, trained_models