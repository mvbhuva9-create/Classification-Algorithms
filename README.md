# COL2010: Data Science — Homework 4 (Module 4: Classification)

This repository contains from-scratch NumPy implementations of classification evaluation metrics, feature standardization, probabilistic classifiers, linear/kernel objectives, decision trees, and ensemble methods for **Homework 4** of **COL2010 (Data Science)**.

---

## Repository Structure

- `solutions.py` — Complete implementations of all 23 required tasks (Tasks 1–10 and 13–25).
- `setup.py` & `dataset_suite.py` — Generates the local test data archive (`module4_data.npz`).
- `inputs.py` & `support.py` — Supplied helper utilities providing `get_taskN_inputs()` local test cases.
- `skeleton-solutions.py` — Reference template defining required function signatures.

---

## Constraints & Dependencies

- **Python**: Python 3.10+
- **Allowed Libraries**:
  - **Tasks 1–10 & 13–24**: Python standard library and **NumPy** only.
  - **Task 25**: `sklearn.tree.DecisionTreeClassifier` is used strictly as the base weak learner inside the custom bootstrap/OOB random forest implementation.
- **Scope**: Implements all 23 required tasks (optional bonus Tasks 11–12 and exploratory dataset experiments are excluded).
- **Input Immutability**: All functions avoid mutating input arrays and return exact specified types and shapes.

---

## Implemented Tasks

### Part I: Foundational Components (Tasks 1–10, 13–20)
1. **`confusion_matrix(y_true, y_pred, classes)`** — Integer $C \times C$ confusion matrix ordered by sorted `classes`.
2. **`binary_metrics(y_true, y_pred)`** — Binary `accuracy`, `precision`, `recall`, and `f1` with zero-denominator guards.
3. **`standardize_train_apply(X_train, X_other)`** — Training-only population standardization (`ddof=0`) applied to both splits.
4. **`knn_posterior(x, X_train, y_train, K, classes)`** — Euclidean $K$-nearest-neighbor class probability distribution with lower-index tie-breaking.
5. **`bayes_and_one_nn_error(p)`** — Pointwise Bayes error $\min(p, 1-p)$ and asymptotic $1$-NN error $2p(1-p)$.
6. **`gaussian_log_likelihood(x, mean, var)`** — Independent feature Gaussian log-density with variance floor $10^{-9}$.
7. **`gaussian_nb_parameters(X, y)`** — Empirical class priors, means, and floored population variances.
8. **`bernoulli_nb_parameters(X, y, alpha=1.)`** — Empirical class priors and Laplace-smoothed binary feature probabilities.
9. **`stable_sigmoid(z)`** — Branch-stabilized logistic sigmoid $\sigma(z)$ avoiding numerical overflow.
10. **`binary_cross_entropy(y, p)`** — Mean clipped binary cross-entropy loss.
13. **`softmax_loss_probabilities(X, W, t)`** — Row-max-stabilized softmax probabilities and log-sum-exp multiclass cross-entropy.
14. **`svm_primal_objective(X, y_pm1, w, b, C)`** — Soft-margin SVM summed hinge loss and primal objective value.
15. **`rbf_kernel(X, Z, gamma)`** — Radial Basis Function kernel matrix $K_{ij} = \exp(-\gamma \Vert{}X_i - Z_j\Vert{}^2)$.
16. **`node_impurities(class_counts)`** — Gini impurity and base-2 Shannon entropy.
17. **`best_gini_split(X, y)`** — Exhaustive midpoint split search maximizing Gini impurity reduction.
18. **`bootstrap_oob(n_samples, seed=42)`** — Reproducible bootstrap draw and sorted Out-Of-Bag (OOB) sample indices.
19. **`majority_vote(predictions, classes)`** — Ensemble majority voting across models with smallest-label tie-breaking.
20. **`select_f1_threshold(y_validation, p_validation, thresholds)`** — Probability threshold selection maximizing validation F1 score.

### Part II: Complete Classifiers (Tasks 21–25)
21. **`knn_model_selection(X_train, y_train, X_validation, y_validation, k_values)`** — Validation-based hyperparameter selection for $K$-NN.
22. **`naive_bayes_predict(X_train, y_train, X_query, kind='gaussian', alpha=1.)`** — Full Gaussian and Bernoulli Naive Bayes classifier returning predictions, normalized posteriors, and classes.
23. **`logistic_gradient_descent(X, y, learning_rate=0.1, max_steps=500, tol=1e-6)`** — Batch gradient descent optimizer for unregularized binary logistic regression with `logaddexp` loss tracking.
24. **`decision_tree_train_predict(X_train, y_train, X_query, max_depth=4, min_samples_split=2)`** — Recursive greedy Gini classification tree builder and query predictor.
25. **`forest_oob(X, y, X_query, n_estimators=30, max_depth=None, max_features=None, seed=42)`** — Random forest ensemble with bootstrap sampling, feature subsampling, query majority voting, and OOB accuracy/coverage evaluation.

---

## Setup & Local Verification

1. Generate the local test data archive (`module4_data.npz`):
   ```bash
   python setup.py
2. Run local checks with the following code :
    ```bash 
    import solutions as sol
    from inputs import get_task23_inputs, get_task25_inputs

    w, loss_history = sol.logistic_gradient_descent(*get_task23_inputs())
    rf_results = sol.forest_oob(*get_task25_inputs())