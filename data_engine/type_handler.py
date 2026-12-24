
import pandas as pd


SUPPORTED_TYPES = {
    "integer",
    "float",
    "string",
    "datetime",
    "boolean"
}


def _infer_suggested_type(series: pd.Series) -> str:
    """Conservatively suggest a type for a column."""

    non_missing = series.dropna()

    if non_missing.empty:
        return "unknown"

    # Check whether values represent booleans.
    if pd.api.types.is_bool_dtype(series):
        return "boolean"

    if pd.api.types.is_numeric_dtype(series):
        if pd.api.types.is_integer_dtype(series):
            return "integer"
        return "float"

    # Only suggest boolean when every non-missing value matches
    # one of the explicitly recognized boolean representations.
    boolean_values = {
        "true", "false", "yes", "no", "1", "0"
    }

    normalized = non_missing.astype(str).str.strip().str.lower()

    if normalized.isin(boolean_values).all():
        return "boolean"

    # Check whether text values can be interpreted as numbers.
    numeric_values = pd.to_numeric(
        non_missing.astype(str).str.replace(",", "", regex=False),
        errors="coerce"
    )

    if numeric_values.notna().all():
        if (numeric_values % 1 == 0).all():
            return "integer"
        return "float"

    return "string"


def detect_data_types(df: pd.DataFrame) -> dict:
    """
    Inspect the current and suggested data type of each column.

    Returns:
        Dictionary containing column-level type information.
    """

    column_results = {}

    for column in df.columns:
        current_type = str(df[column].dtype)
        suggested_type = _infer_suggested_type(df[column])

        column_results[column] = {
            "current_type": current_type,
            "suggested_type": suggested_type,
            "needs_conversion": (
                suggested_type != "unknown"
                and current_type != suggested_type
            )
        }

    return {
        "column_count": len(df.columns),
        "columns": column_results
    }


def convert_column_type(
    df: pd.DataFrame,
    column: str,
    target_type: str
) -> pd.DataFrame:
    """
    Convert a selected column to a requested data type.

    The original DataFrame is never modified.
    Invalid values raise an error instead of being silently discarded.
    """

    if column not in df.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    if target_type not in SUPPORTED_TYPES:
        raise ValueError(
            f"Unsupported target type: {target_type}"
        )

    cleaned_df = df.copy()
    series = cleaned_df[column]

    try:
        if target_type == "integer":
            numeric = pd.to_numeric(series, errors="raise")

            non_missing = numeric.dropna()

            if not (non_missing % 1 == 0).all():
                raise ValueError(
                    "Column contains decimal values and cannot be converted to integer."
                )

            cleaned_df[column] = numeric.astype("Int64")

        elif target_type == "float":
            cleaned_df[column] = pd.to_numeric(
                series,
                errors="raise"
            ).astype("Float64")

        elif target_type == "string":
            cleaned_df[column] = series.astype("string")

        elif target_type == "datetime":
            cleaned_df[column] = pd.to_datetime(
                series,
                errors="raise"
            )

        elif target_type == "boolean":
            boolean_mapping = {
                "true": True,
                "false": False,
                "yes": True,
                "no": False,
                "1": True,
                "0": False
            }

            def convert_boolean(value):
                if pd.isna(value):
                    return pd.NA

                if isinstance(value, bool):
                    return value

                normalized = str(value).strip().lower()

                if normalized not in boolean_mapping:
                    raise ValueError(
                        f"Cannot convert value '{value}' to boolean."
                    )

                return boolean_mapping[normalized]

            cleaned_df[column] = (
                series.map(convert_boolean).astype("boolean")
            )

    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError(
            f"Cannot convert column '{column}' to {target_type}: {error}"
        ) from error

    return cleaned_df
