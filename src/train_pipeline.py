from src.train import get_models
from src.evaluate import evaluate_models
from src.model_selection import select_best_model

def train_pipeline(X_train, y_train, X_valid, y_valid):
    model = get_models()
    results, trained_models = evaluate_models(model, X_train, y_train, X_valid, y_valid)
    results.to_csv("../reports/model_results.csv", index=False)
    best_model = select_best_model(trained_models, results)

    return best_model, results

