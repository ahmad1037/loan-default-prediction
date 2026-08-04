import numpy as np

import matplotlib.pyplot as plt

from sklearn.metrics import (

    precision_score,

    recall_score,

    f1_score

)

def optimize_threshold(

    model,

    X,

    y

):

    probabilities = model.predict_proba(

        X

    )[:,1]

    thresholds = np.arange(

        0.10,

        0.95,

        0.05

    )

    scores = []

    for threshold in thresholds:

        predictions = (

            probabilities >= threshold

        ).astype(int)

        scores.append({

            "threshold": threshold,

            "precision": precision_score(y, predictions),

            "recall": recall_score(y, predictions),

            "f1": f1_score(y, predictions)

        })

    return scores

def plot_threshold(

    scores

):

    thresholds = [

        x["threshold"]

        for x in scores

    ]

    precision = [

        x["precision"]

        for x in scores

    ]

    recall = [

        x["recall"]

        for x in scores

    ]

    f1 = [

        x["f1"]

        for x in scores

    ]

    plt.figure(figsize=(8,5))

    plt.plot(thresholds, precision, label="Precision")
    plt.plot(thresholds, recall, label="Recall")
    plt.plot(thresholds, f1, label="F1")

    plt.legend()

    plt.xlabel("Threshold")

    plt.ylabel("Score")

    plt.tight_layout()

    plt.savefig(

        "../images/threshold_curve.png",

        dpi=300

    )

    plt.close()

