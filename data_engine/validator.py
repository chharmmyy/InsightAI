
import pandas as pd


def validate_dataset(df: pd.DataFrame) -> dict:
    """
    Validate a dataset and identify potential problems.

    Args:
        df: Input Pandas DataFrame.

    Returns:
        Dictionary containing validation results.
    """

    issues = []

    if df.empty:
        issues.append("Dataset is empty.")

    if len(df.columns) == 0:
        issues.append("Dataset has no columns.")

    if df.columns.duplicated().any():
        issues.append("Dataset contains duplicate column names.")

    if df.isnull().all().any():
        issues.append("Dataset contains columns with all missing values.")

    return {
        "is_valid": len(issues) == 0,
        "issues": issues
    }
