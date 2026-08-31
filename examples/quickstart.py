"""One worked example per public class.

Run from the project root::

    python examples/quickstart.py
"""

import numpy as np

from imbalanced_spdf import (HAVE_CYTHON_KERNEL, SPBaDF, SPBoDF,
                             SVRTree)


def make_imbalanced(n=800, d=5, minority=0.15, seed=0):
    """A separable-ish problem with a genuine minority class."""
    rng = np.random.RandomState(seed)
    X = rng.rand(n, d)
    score = X[:, 0] + X[:, 1] - 0.5 * X[:, 2]
    y = (score > np.quantile(score, 1 - minority)).astype(int)
    return X, y


def split(X, y, n_train=600):
    return X[:n_train], X[n_train:], y[:n_train], y[n_train:]


def main():
    print("compiled kernel active:", HAVE_CYTHON_KERNEL)
    X, y = make_imbalanced()
    Xtr, Xte, ytr, yte = split(X, y)
    print("train %d samples, %.0f%% minority\n" % (len(ytr), 100 * ytr.mean()))

    # ------------------------------------------------------------- single tree
    tree_model = SVRTree(pen=0.01, weight=2, max_leaf_nodes=12).fit(Xtr, ytr)
    print("SVRTree            accuracy %.3f" % tree_model.score(Xte, yte))

    # The leaf label comes from the global risk minimisation, not a vote, so it
    # can disagree with what a vote would have said. A heavier penalty and a
    # larger class weight pull the two apart; at pen=0 and weight=1 they must
    # coincide, since nothing is left to disagree about.
    def leaves(node):
        return [node] if node.leaf else leaves(node.left) + leaves(node.right)

    for pen, weight in [(0.0, 1), (0.05, 3)]:
        shaped = SVRTree(pen=pen, weight=weight, max_leaf_nodes=12).fit(Xtr, ytr)
        disagree = sum(1 for leaf in leaves(shaped.tree_)
                       if leaf.class_label != leaf.majority_label)
        print("  pen=%-5s weight=%d: risk label differs from the majority at "
              "%d/%d leaves" % (pen, weight, disagree, len(leaves(shaped.tree_))))

    # ---------------------------------------------------------- the ensembles
    print()
    for name, model in [
        ("SPBaDF (bagging)", SPBaDF(n_estimators=25, weight=2, pen=0.01, random_state=0)),
        ("SPBoDF (boosting)", SPBoDF(n_estimators=25, weight=2, pen=0.01, random_state=0)),
    ]:
        model.fit(Xtr, ytr)
        proba = model.predict_proba(Xte)
        print("%-18s accuracy %.3f   proba is a vote fraction: %s"
              % (name, model.score(Xte, yte),
                 set(np.round(proba[:, 1] * 25, 6)) <= set(range(26))))

    # ------------------------------------------------------- the option matrix
    print("\ngrowth_policy x split_search (SVRTree, 12 leaves):")
    for policy in ("breadth-first", "depth-first", "best-first"):
        row = []
        for search in ("exact", "histogram"):
            model = SVRTree(pen=0.01, weight=2, max_leaf_nodes=12,
                            growth_policy=policy, split_search=search,
                            random_state=0).fit(Xtr, ytr)
            row.append("%s %.3f" % (search, model.score(Xte, yte)))
        print("  %-14s %s" % (policy, "   ".join(row)))

    # ------------------------------------------------- scikit-learn interop
    from sklearn.model_selection import GridSearchCV

    grid = GridSearchCV(SVRTree(max_leaf_nodes=10),
                        {"pen": [0.0, 0.01, 0.05], "weight": [1, 2, 3]},
                        cv=3).fit(Xtr, ytr)
    print("\nGridSearchCV best: %s  (cv score %.3f)"
          % (grid.best_params_, grid.best_score_))


if __name__ == "__main__":
    main()
