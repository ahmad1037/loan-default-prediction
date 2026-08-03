from sklearn.model_selection import GridSearchCV

def tune_random_forest(model, X, y):
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
    }
    grid = GridSearchCV(estimator=model, param_grid=param_grid, cv=5, scoring='average_precision', n_jobs=-1)
    grid.fit(X, y)
    return grid.best_estimator_

def tune_xgboost(model, X, y):
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.05],
    }
    grid = GridSearchCV(estimator=model, param_grid=param_grid, cv=5, scoring='average_precision', n_jobs=-1)
    grid.fit(X, y)
    return grid.best_estimator_

def tune_gradient_boosting(model, X, y):
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.05],
    }
    grid = GridSearchCV(estimator=model, param_grid=param_grid, cv=5, scoring='average_precision', n_jobs=-1)
    grid.fit(X, y)
    return grid.best_estimator_