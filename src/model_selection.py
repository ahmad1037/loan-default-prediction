import joblib
from pathlib import Path

def select_best_model( trained_models, results ):
    best_name = results.sort_values(

        "pr-auc",

        ascending=False

    ).iloc[0]["Model"]

    best_model = trained_models[best_name]

    Path("models").mkdir(exist_ok=True)

    joblib.dump(

        best_model,

        "models/best_model.joblib"

    )

    print(f"Best Model: {best_name}")
    print(best_model)
    print(best_model.get_params())

    return best_model
