"""Measure accuracy on test samples that do not appear in the training set.

Many published test rows are exact copies of training rows, so accuracy on the
full test set is partly a memory test. This script reports both numbers.

Usage:
    python evaluate_unseen.py                    # every model except Gradient Boosting
    python evaluate_unseen.py --models gb        # Gradient Boosting only (slow)
    python evaluate_unseen.py --grid-search      # SVM and Random Forest, tuned
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "KERTASpaleographer")
FEATURES = {
    "ChainCode": (
        "training/features_training_ChainCodeGlobalFE.csv",
        "testing/features_testing_chainCodeGlobalFE.csv",
    ),
    "Polygon": (
        "training/features_training_PolygonFE.csv",
        "testing/features_testing_PolygonFE.csv",
    ),
}

# Same settings as main.py without Grid Search. SVM takes no seed here because
# its result does not depend on one.
MODELS = {
    "svm": ("SVM", lambda seed: SVC(kernel="rbf", C=10000, gamma=500)),
    "rf": (
        "Random Forest",
        lambda seed: RandomForestClassifier(
            n_estimators=100, max_depth=20, random_state=seed
        ),
    ),
    "gb": (
        "Gradient Boosting",
        lambda seed: GradientBoostingClassifier(
            n_estimators=300, learning_rate=0.1, random_state=seed
        ),
    ),
    "ada": (
        "AdaBoost",
        lambda seed: AdaBoostClassifier(
            estimator=DecisionTreeClassifier(
                random_state=11, max_features=0.8, class_weight="balanced"
            ),
            random_state=seed,
        ),
    ),
}

# Same grids as main.py.
GRIDS = {
    "svm": {"C": [500, 1000, 5000, 10000, 50000], "gamma": [50000, 5000, 500, 50, 5]},
    "rf": {"n_estimators": [5, 10, 20, 100], "max_depth": [1, 5, 10, 20]},
}


def read(name):
    # The files have no header row.
    return pd.read_csv(os.path.join(DATA, name), header=None).values


def unseen_mask(x_train, x_test):
    """True for each test row that has no exact copy in the training set."""
    seen = {tuple(row) for row in x_train}
    return np.array([tuple(row) not in seen for row in x_test])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=["svm", "rf", "ada"])
    parser.add_argument("--features", nargs="+", choices=FEATURES, default=list(FEATURES))
    parser.add_argument("--seeds", type=int, default=5, help="runs per random model")
    parser.add_argument(
        "--grid-search", action="store_true", help="tune SVM and Random Forest, one run each"
    )
    args = parser.parse_args()
    if args.grid_search:
        args.models = list(GRIDS)
        args.seeds = 1

    y_train = read("training/label_training.csv").ravel()
    y_test = read("testing/label_testing.csv").ravel()

    for feature in args.features:
        x_train, x_test = (read(name) for name in FEATURES[feature])
        unseen = unseen_mask(x_train, x_test)
        print(
            f"\n{feature}: {len(x_train)} training rows, {len(x_test)} test rows, "
            f"{unseen.sum()} of them unseen, {x_train.shape[1]} features"
        )
        majority = pd.Series(y_test[unseen]).value_counts(normalize=True).iloc[0]
        print(f"  Always guessing the most common class: {majority:.1%} on unseen rows")

        for key in args.models:
            label, build = MODELS[key]
            full, new = [], []
            for seed in range(1 if key == "svm" else args.seeds):
                model = build(seed)
                if args.grid_search:
                    model = GridSearchCV(model, GRIDS[key], cv=3, n_jobs=2)
                correct = model.fit(x_train, y_train).predict(x_test) == y_test
                full.append(correct.mean())
                new.append(correct[unseen].mean())
            print(
                f"  {label:<18} full test set {np.mean(full):.1%}   "
                f"unseen rows {np.mean(new):.1%}",
                flush=True,
            )


if __name__ == "__main__":
    main()
