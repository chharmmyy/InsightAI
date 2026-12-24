
import pandas as pd


def generate_profile(df: pd.DataFrame) -> dict:
    """
    Generate a basic profile of a dataset.

    Args:
        df: Input Pandas DataFrame.

    Returns:
        Dictionary containing dataset information.
    """

    profile = {
        "rows": df.shape[0],

        "columns": df.shape[1],

        "column_names": df.columns.tolist(),

        "data_types": df.dtypes.astype(str).to_dict(),

        "missing_values": df.isnull().sum().to_dict(),

        "duplicate_rows": int(df.duplicated().sum()),

        "numerical_summary": df.describe().to_dict()
    }

    return profile
