
import pandas as pd


def _create_column_labels(columns) -> list:
    """
    Create unique labels for profiling output.

    Duplicate column names receive positional labels so that
    information from different columns is not overwritten.
    """

    counts = {}

    for column in columns:
        counts[column] = counts.get(column, 0) + 1

    used_labels = set()
    labels = []

    for position, column in enumerate(columns):

        if counts[column] > 1:
            label = f"{column} (column {position + 1})"
        else:
            label = column

        # Prevent collisions with other original or generated labels.
        if label in used_labels:
            label = f"{label} [{position + 1}]"

        used_labels.add(label)
        labels.append(label)

    return labels


def generate_profile(df: pd.DataFrame) -> dict:
    """
    Generate a basic profile of a dataset.

    Returns:
        Dictionary containing dataset information.
    """

    column_labels = _create_column_labels(df.columns)

    data_types = {}
    missing_values = {}
    numerical_summary = {}

    for position, label in enumerate(column_labels):

        series = df.iloc[:, position]

        data_types[label] = str(series.dtype)

        missing_values[label] = int(series.isnull().sum())

        if (
            pd.api.types.is_numeric_dtype(series)
            and not pd.api.types.is_bool_dtype(series)
            and not pd.api.types.is_complex_dtype(series)
        ):
            numerical_summary[label] = series.describe().to_dict()

    profile = {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "column_names": df.columns.tolist(),
        "data_types": data_types,
        "missing_values": missing_values,
        "duplicate_rows": int(df.duplicated().sum()),
        "numerical_summary": numerical_summary
    }

    return profile
