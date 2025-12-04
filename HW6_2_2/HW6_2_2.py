import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from tabulate import tabulate
from scipy.spatial import distance

np.random.seed(42)

cancer = load_breast_cancer()
print(
    dir(cancer)
)  # ['DESCR', 'data', 'data_module', 'feature_names', 'filename', 'frame', 'target', 'target_names']
print("\n" + "=" * 100 + "\n")

# ===========Check feature names=============
print("Dataset feature names:")
print(type(cancer.feature_names))
for i, name in enumerate(cancer.feature_names, 1):
    print(f"{i}: {name}")
print("\n" + "=" * 100 + "\n")

# ============Check target names================
print("Dataset target names:")
print(type(cancer.target_names))
for i, name in enumerate(cancer.target_names):
    print(f"{i}: {name}")  # ['malignant', 'benign']
print("\n" + "=" * 100 + "\n")

# ==============Check  DESCR=================
if hasattr(cancer, "DESCR"):
    desc = cancer.DESCR.split("\n")
    for i, note in enumerate(desc, 1):
        print(f"{i}:    {note}")
print("\n" + "=" * 100 + "\n")

# ============Create DataFrame==============
df = pd.DataFrame(
    np.c_[cancer["data"], cancer["target"]],
    columns=np.append(cancer["feature_names"], "target"),
)
df["mark"] = cancer.target_names[cancer.target]
print("DataFrame Information:")
print(df.info())
print("\n" + "=" * 100 + "\n")
print("The orgonal DataFrame")
print(tabulate(df.head().T, headers="keys", tablefmt="fancy_grid"))
print("\n" + "=" * 100 + "\n")

# =======================================

bening_idx = df[df["mark"] == "benign"].index
malignant_idx = df[df["mark"] == "malignant"].index

selected_benign = np.random.choice(bening_idx, 3, replace=False)
selected_malignant = np.random.choice(malignant_idx, 3, replace=False)

print("The chosen marks == benign:")
print(tabulate(df.loc[selected_benign].T, headers="keys", tablefmt="fancy_grid"))
print("\n" + "=" * 100 + "\n")
print("The chosen marks == malignant:")
print(tabulate(df.loc[selected_malignant].T, headers="keys", tablefmt="fancy_grid"))


pairs = [(b_idx, m_idx) for b_idx in selected_benign for m_idx in selected_malignant]


def scipy_distance(pairs_list):

    cov_matrix = df[cancer.feature_names].cov()
    inv_cov_matrix = np.linalg.pinv(cov_matrix)

    return list(
        map(
            lambda pair: {
                "pair": pair,
                "euclidean_dist": distance.euclidean(
                    df.loc[pair[0], cancer.feature_names].values,
                    df.loc[pair[1], cancer.feature_names].values,
                ),
                "manhattan_dist": distance.cityblock(
                    df.loc[pair[0], cancer.feature_names].values,
                    df.loc[pair[1], cancer.feature_names].values,
                ),
                "chebyshev_dist": distance.chebyshev(
                    df.loc[pair[0], cancer.feature_names].values,
                    df.loc[pair[1], cancer.feature_names].values,
                ),
                "cosine_dist": distance.cosine(
                    df.loc[pair[0], cancer.feature_names].values,
                    df.loc[pair[1], cancer.feature_names].values,
                ),
                "mahalanobis_dist": distance.mahalanobis(
                    df.loc[pair[0], cancer.feature_names].values,
                    df.loc[pair[1], cancer.feature_names].values,
                    inv_cov_matrix,
                ),
            },
            pairs_list,
        )
    )


results = scipy_distance(pairs)
summary_data = []
for i, result in enumerate(results):
    benign_idx, malignant_idx = result["pair"]
    summary_data.append(
        {
            "Sample Pair": f"benign{benign_idx}-malignant{malignant_idx}",
            "Euclidean": f"{result['euclidean_dist']:.2f}",
            "Manhattan": f"{result['manhattan_dist']:.2f}",
            "Chebyshev": f"{result['chebyshev_dist']:.2f}",
            "Cosine": f"{result['cosine_dist']:.2f}",
            "Mahalanobis": f"{result['mahalanobis_dist']:.2f}",
        }
    )

summary_df = pd.DataFrame(summary_data)

print(tabulate(summary_df, headers="keys", tablefmt="fancy_grid", showindex=False))
print("\n" + "=" * 100 + "\n")
