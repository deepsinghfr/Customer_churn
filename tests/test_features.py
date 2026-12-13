import pandas as pd

from churn_prediction.features import prepare_features, split_features_target


def test_prepare_features_removes_identifier_and_target_and_engineers_columns():
    frame = pd.DataFrame({"customerID": ["A1", "A2"], "tenure": [0, 12], "TotalCharges": [" ", "840"], "Churn": ["No", "Yes"]})
    result = prepare_features(frame)
    assert "customerID" not in result.columns
    assert "Churn" not in result.columns
    assert "AverageMonthlySpend" in result.columns
    assert "TenureGroup" in result.columns
    assert pd.isna(result.loc[0, "TotalCharges"])


def test_split_features_target_maps_yes_no_to_binary():
    frame = pd.DataFrame({"tenure": [2, 30], "MonthlyCharges": [80.0, 45.0], "Churn": ["Yes", "No"]})
    features, target = split_features_target(frame)
    assert target.tolist() == [1, 0]
    assert "Churn" not in features.columns
