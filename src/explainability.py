import shap
import matplotlib.pyplot as plt

from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay

from src.prepare_data import X_valid, X_train

import shap

def shap_summary(model, X_train, X_valid):

    explainer = shap.Explainer(model, X_train)

    shap_values = explainer(X_valid)   # <-- Explanation object

    shap.plots.beeswarm(shap_values, show=False)

    return explainer, shap_values

import matplotlib.pyplot as plt
import shap

def explain_customer(shap_values, index=0):

    shap.plots.waterfall(
        shap_values[index],
        show=False,
    )

    plt.tight_layout()
    plt.show()

def feature_importance(

    model,

    feature_names

):

    importance = model.feature_importances_

    plt.figure(

        figsize=(10,6)

    )

    plt.barh(

        feature_names,

        importance

    )

    plt.tight_layout()

    plt.savefig(

        "../images/feature_importance.png",

        dpi=300

    )

    plt.close()

def plot_confusion_matrix(

    model,

    X,

    y

):

    ConfusionMatrixDisplay.from_estimator(

        model,

        X,

        y

    )

    plt.tight_layout()

    plt.savefig(

        "../images/confusion_matrix.png",

        dpi=300

    )

    plt.close()

def plot_roc(

    model,

    X,

    y

):

    RocCurveDisplay.from_estimator(

        model,

        X,

        y

    )

    plt.tight_layout()

    plt.savefig(

        "../images/roc_curve.png",

        dpi=300

    )

    plt.close()

def plot_pr(

    model,

    X,

    y

):

    PrecisionRecallDisplay.from_estimator(

        model,

        X,

        y

    )

    plt.tight_layout()

    plt.savefig(

        "../images/precision_recall_curve.png",

        dpi=300

    )

    plt.close()
