"""Data cleaning and feature engineering for the Telco churn dataset."""
import pandas as pd

TARGET_COLUMN = "Churn"


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    """Return model-ready predictors without target or customer identifier."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    frame = data.copy()
    frame.columns = [str(c).strip() for c in frame.columns]
    frame = frame.drop(columns=["customerID", TARGET_COLUMN], errors="ignore")
    if "TotalCharges" in frame.columns:
        frame["TotalCharges"] = pd.to_numeric(frame["TotalCharges"], errors="coerce")
    if "tenure" in frame.columns:
        tenure = pd.to_numeric(frame["tenure"], errors="coerce")
        if "TotalCharges" in frame.columns:
            frame["AverageMonthlySpend"] = frame["TotalCharges"] / tenure.replace(0, float("nan"))
        frame["TenureGroup"] = pd.cut(
            tenure, bins=[-1, 12, 24, 48, 72],
            labels=["0-12", "13-24", "25-48", "49-72"]
        ).astype("object")
    return frame


def split_features_target(data: pd.DataFrame):
    """Separate predictors and binary churn target."""
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Dataset must contain a '{TARGET_COLUMN}' column")
    target = data[TARGET_COLUMN].astype(str).str.strip().map({"Yes": 1, "No": 0, "1": 1, "0": 0})
    if target.isna().any():
        invalid = sorted(data.loc[target.isna(), TARGET_COLUMN].astype(str).unique())
        raise ValueError(f"Unexpected values in {TARGET_COLUMN}: {invalid}")
    return prepare_features(data), target.astype(int)
