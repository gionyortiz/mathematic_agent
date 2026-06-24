"""Tests for the data science mathematics expert."""

from __future__ import annotations

import math

from math_agent.expert import DataScienceMathematicsExpert


def test_define_data_science_mathematics() -> None:
    expert = DataScienceMathematicsExpert()
    result = expert.run("define data science mathematics")
    assert result.ok
    assert "definition" in result.answer.result


def test_mean() -> None:
    expert = DataScienceMathematicsExpert()
    result = expert.run("mean data 1 2 3 4 5")
    assert result.ok
    assert result.answer.result["mean"] == 3


def test_standardize() -> None:
    expert = DataScienceMathematicsExpert()
    result = expert.run("standardize data 1 2 3 4 5")
    assert result.ok
    assert len(result.answer.result["standardized"]) == 5
    assert math.isclose(sum(result.answer.result["standardized"]), 0.0, abs_tol=1e-9)


def test_min_max_scale() -> None:
    expert = DataScienceMathematicsExpert()
    result = expert.run("min max scale data 10 20 30")
    assert result.ok
    assert result.answer.result["scaled"] == [0.0, 0.5, 1.0]


def test_z_score() -> None:
    expert = DataScienceMathematicsExpert()
    result = expert.run("z score value 85 mean 70 sd 10")
    assert result.ok
    assert math.isclose(result.answer.result["z_score"], 1.5)


def test_euclidean_distance() -> None:
    expert = DataScienceMathematicsExpert()
    result = expert.run("euclidean distance x 1 2 3 y 4 5 6")
    assert result.ok
    assert math.isclose(result.answer.result["distance"], math.sqrt(27))


def test_manhattan_distance() -> None:
    expert = DataScienceMathematicsExpert()
    result = expert.run("manhattan distance x 1 2 3 y 4 5 6")
    assert result.ok
    assert math.isclose(result.answer.result["distance"], 9)


def test_cosine_similarity() -> None:
    expert = DataScienceMathematicsExpert()
    result = expert.run("cosine similarity x 1 0 1 y 0 1 1")
    assert result.ok
    assert math.isclose(result.answer.result["cosine_similarity"], 0.5)


def test_dot_product() -> None:
    expert = DataScienceMathematicsExpert()
    result = expert.run("dot product x 1 2 3 y 4 5 6")
    assert result.ok
    assert result.answer.result["dot_product"] == 32


def test_covariance() -> None:
    expert = DataScienceMathematicsExpert()
    result = expert.run("covariance x 1 2 3 y 2 4 6 sample true")
    assert result.ok
    assert math.isclose(result.answer.result["covariance"], 2.0)


def test_correlation() -> None:
    expert = DataScienceMathematicsExpert()
    result = expert.run("correlation x 1 2 3 y 2 4 6")
    assert result.ok
    assert math.isclose(result.answer.result["correlation"], 1.0)


def test_linear_regression() -> None:
    expert = DataScienceMathematicsExpert()
    result = expert.run("linear regression x 1 2 3 y 2 4 6")
    assert result.ok
    assert result.answer.result["slope"] == 2
    assert result.answer.result["intercept"] == 0


def test_linear_prediction() -> None:
    expert = DataScienceMathematicsExpert()
    result = expert.run("predict linear slope 2 intercept 1 x 5")
    assert result.ok
    assert result.answer.result["prediction"] == 11


def test_mse() -> None:
    expert = DataScienceMathematicsExpert()
    result = expert.run("mse predictions 2 4 6 actual 2 5 5")
    assert result.ok
    assert math.isclose(result.answer.result["mse"], 2 / 3)


def test_rmse() -> None:
    expert = DataScienceMathematicsExpert()
    result = expert.run("rmse predictions 2 4 6 actual 2 5 5")
    assert result.ok
    assert math.isclose(result.answer.result["rmse"], math.sqrt(2 / 3))


def test_mae() -> None:
    expert = DataScienceMathematicsExpert()
    result = expert.run("mae predictions 2 4 6 actual 2 5 5")
    assert result.ok
    assert math.isclose(result.answer.result["mae"], 2 / 3)


def test_r2_score() -> None:
    expert = DataScienceMathematicsExpert()
    result = expert.run("r2 actual 2 4 6 predictions 2 5 5")
    assert result.ok
    assert "r2" in result.answer.result


def test_confusion_metrics() -> None:
    expert = DataScienceMathematicsExpert()
    result = expert.run("confusion metrics tp 50 fp 10 tn 80 fn 5")
    assert result.ok
    assert math.isclose(result.answer.result["precision"], 50 / 60)
    assert math.isclose(result.answer.result["recall"], 50 / 55)


def test_entropy() -> None:
    expert = DataScienceMathematicsExpert()
    result = expert.run("entropy labels 0 0 1 1 1")
    assert result.ok
    assert result.answer.result["entropy"] > 0


def test_gini() -> None:
    expert = DataScienceMathematicsExpert()
    result = expert.run("gini labels 0 0 1 1 1")
    assert result.ok
    assert math.isclose(result.answer.result["gini"], 0.48)


def test_information_gain() -> None:
    expert = DataScienceMathematicsExpert()
    result = expert.run("information gain parent 0 0 1 1 1 left 0 0 right 1 1 1")
    assert result.ok
    assert result.answer.result["information_gain"] > 0


def test_pca_2d_covariance() -> None:
    expert = DataScienceMathematicsExpert()
    result = expert.run("pca 2d covariance xx 4 xy 2 yy 3")
    assert result.ok
    assert result.answer.result["eigenvalues"][0] >= result.answer.result["eigenvalues"][1]


def test_kmeans_centroid() -> None:
    expert = DataScienceMathematicsExpert()
    result = expert.run("kmeans centroid points 0 0;2 0;2 2")
    assert result.ok
    assert result.answer.result["centroid"] == [4 / 3, 2 / 3]


def test_train_test_counts() -> None:
    expert = DataScienceMathematicsExpert()
    result = expert.run("train test counts total 100 test fraction 0.2")
    assert result.ok
    assert result.answer.result["train_count"] == 80
    assert result.answer.result["test_count"] == 20
