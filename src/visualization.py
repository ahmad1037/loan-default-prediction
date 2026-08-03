import matplotlib.pyplot as plt

def plot_target(df):

    plt.figure(figsize=(6,5))

    df["Current_loan_status"].value_counts().plot(
        kind="bar"
    )

    plt.title("Loan Status Distribution")

    plt.xlabel("Loan Status")

    plt.ylabel("Count")

    plt.tight_layout()

    plt.savefig(
        "../images/loan_status.png",
        dpi=300
    )

    plt.show()

def plot_histograms(df, numerical):

    df[numerical].hist(
        figsize=(15,12),
        bins=30
    )

    plt.tight_layout()

    plt.savefig(
        "../images/numerical_features.png",
        dpi=300
    )

    plt.show()

def plot_categorical(df, categorical):

    for column in categorical:

        plt.figure(figsize=(6,4))

        df[column].value_counts().plot(
            kind="bar"
        )

        plt.title(column)

        plt.tight_layout()

        plt.savefig(
            f"../images/{column}.png",
            dpi=300
        )

        plt.show()

def correlation_heatmap(df):

    corr = df.corr(numeric_only=True)

    plt.figure(figsize=(10,8))

    plt.imshow(corr)

    plt.colorbar()

    plt.xticks(
        range(len(corr.columns)),
        corr.columns,
        rotation=90
    )

    plt.yticks(
        range(len(corr.columns)),
        corr.columns
    )

    plt.tight_layout()

    plt.savefig(
        "../images/correlation_heatmap.png",
        dpi=300
    )

    plt.show()