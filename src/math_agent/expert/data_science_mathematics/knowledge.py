"""Knowledge base for the Data Science Mathematics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "data_science_mathematics": (
        "Data science mathematics applies statistics, linear algebra, optimization, probability, "
        "and numerical methods to extract structure and predictions from data."
    ),
    "feature_scaling": (
        "Feature scaling transforms numerical variables so models are not dominated by raw units or magnitude."
    ),
    "standardization": (
        "Standardization converts values to z-scores using (x-mean)/standard deviation."
    ),
    "min_max_scaling": (
        "Min-max scaling maps data to [0,1] using (x-min)/(max-min)."
    ),
    "z_score": (
        "A z-score measures how many standard deviations a value is from the mean."
    ),
    "distance_metrics": (
        "Distance metrics quantify separation between feature vectors, such as Euclidean and Manhattan distance."
    ),
    "cosine_similarity": (
        "Cosine similarity measures directional similarity between vectors using dot(x,y)/(||x||||y||)."
    ),
    "covariance": (
        "Covariance measures joint variation between two variables."
    ),
    "correlation": (
        "Correlation normalizes covariance to a scale from -1 to 1."
    ),
    "linear_regression": (
        "Simple linear regression fits y=intercept+slope*x by minimizing squared errors."
    ),
    "mean_squared_error": (
        "Mean squared error averages squared prediction errors."
    ),
    "root_mean_squared_error": (
        "Root mean squared error is the square root of MSE and has the same units as the target."
    ),
    "mean_absolute_error": (
        "Mean absolute error averages absolute prediction errors."
    ),
    "r2_score": (
        "R2 measures the fraction of target variance explained by model predictions."
    ),
    "confusion_matrix_metrics": (
        "Confusion-matrix metrics include accuracy, precision, recall, specificity, and F1 score."
    ),
    "entropy": (
        "Entropy measures impurity or uncertainty in labels."
    ),
    "gini_impurity": (
        "Gini impurity measures class mixing using 1-sum(p_i^2)."
    ),
    "information_gain": (
        "Information gain measures reduction in entropy after a split."
    ),
    "principal_component_analysis": (
        "PCA finds orthogonal directions of maximum variance using covariance eigenvectors."
    ),
    "k_means": (
        "K-means updates centroids by averaging points assigned to each cluster."
    ),
    "train_test_split": (
        "A train/test split separates data for model fitting and evaluation."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["data_science_mathematics", "feature_scaling", "linear_regression"],
    "mean": ["data_science_mathematics"],
    "standardize": ["standardization", "feature_scaling"],
    "min_max_scale": ["min_max_scaling", "feature_scaling"],
    "z_score": ["z_score", "standardization"],
    "euclidean_distance": ["distance_metrics"],
    "manhattan_distance": ["distance_metrics"],
    "cosine_similarity": ["cosine_similarity"],
    "dot_product": ["cosine_similarity"],
    "covariance": ["covariance"],
    "correlation": ["correlation", "covariance"],
    "linear_regression": ["linear_regression", "mean_squared_error"],
    "linear_prediction": ["linear_regression"],
    "mse": ["mean_squared_error"],
    "rmse": ["root_mean_squared_error", "mean_squared_error"],
    "mae": ["mean_absolute_error"],
    "r2_score": ["r2_score"],
    "confusion_metrics": ["confusion_matrix_metrics"],
    "label_entropy": ["entropy"],
    "gini_impurity": ["gini_impurity"],
    "information_gain": ["information_gain", "entropy"],
    "pca_2d_covariance": ["principal_component_analysis", "covariance"],
    "kmeans_centroid": ["k_means"],
    "train_test_counts": ["train_test_split"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "data_science_mathematics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
