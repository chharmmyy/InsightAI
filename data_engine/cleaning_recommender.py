
import pandas as pd

from data_engine.outlier_detector import detect_outliers
from data_engine.type_handler import detect_data_types


def generate_cleaning_recommendations(
    df: pd.DataFrame
) -> dict:
    """
    Inspect a DataFrame and generate cleaning recommendations.

    The function only analyzes data. It never modifies the
    original DataFrame or applies cleaning operations.

    Returns:
        Dictionary containing a list of recommendations
        and a summary of detected issues.
    """

    if df.columns.duplicated().any():
        raise ValueError(
            "Cannot generate recommendations with duplicate column names."
        )

    recommendations = []

    # 1. Inspect missing values.
    for column in df.columns:

        missing_count = int(df[column].isna().sum())

        if missing_count == 0:
            continue

        missing_percentage = (
            missing_count / len(df) * 100
            if len(df) > 0 else 0
        )

        if missing_count == len(df):
            severity = "high"
            action = "Review the column; consider removing it or supplying valid values."
            description = "The entire column contains missing values."

        elif missing_percentage >= 50:
            severity = "high"
            action = "Investigate the missing data before choosing an imputation strategy."
            description = (
                f"{missing_count} values are missing "
                f"({missing_percentage:.1f}% of the column)."
            )

        elif missing_percentage >= 10:
            severity = "medium"
            action = "Consider an appropriate imputation strategy."
            description = (
                f"{missing_count} values are missing "
                f"({missing_percentage:.1f}% of the column)."
            )

        else:
            severity = "low"
            action = "Review the missing records and consider suitable imputation."
            description = (
                f"{missing_count} values are missing "
                f"({missing_percentage:.1f}% of the column)."
            )

        recommendations.append({
            "issue_type": "missing_values",
            "column": column,
            "severity": severity,
            "description": description,
            "suggested_action": action,
            "reason": (
                "Missing values can affect calculations, "
                "summaries, and downstream analysis."
            )
        })

    # 2. Inspect duplicate records.
    duplicate_count = int(df.duplicated().sum())

    if duplicate_count > 0:
        recommendations.append({
            "issue_type": "duplicate_rows",
            "column": None,
            "severity": "medium",
            "description": (
                f"The dataset contains {duplicate_count} "
                "duplicate row(s), excluding the first occurrence."
            ),
            "suggested_action": (
                "Review duplicate records and consider removing "
                "redundant rows."
            ),
            "reason": (
                "Duplicate records can inflate counts, totals, "
                "and other analytical results."
            )
        })

    # 3. Inspect possible type inconsistencies.
    type_results = detect_data_types(df)

    for column, details in type_results["columns"].items():

        suggested_type = details["suggested_type"]
        current_series = df[column]

        # A numeric column already stored as a numeric dtype
        # does not need a numeric conversion recommendation.
        if suggested_type in ("integer", "float"):
            if pd.api.types.is_numeric_dtype(current_series):
                continue

        elif suggested_type == "boolean":
            if pd.api.types.is_bool_dtype(current_series):
                continue

        else:
            continue

        recommendations.append({
            "issue_type": "data_type",
            "column": column,
            "severity": "medium",
            "description": (
                f"Column values appear compatible with "
                f"'{suggested_type}', but the current type is "
                f"'{current_series.dtype}'."
            ),
            "suggested_action": (
                f"Review and consider converting the column "
                f"to {suggested_type}."
            ),
            "reason": (
                "Correct data types help ensure that calculations "
                "and operations behave as expected."
            )
        })

    # 4. Inspect potential outliers in numerical columns.
    numeric_columns = [
        column
        for column in df.select_dtypes(include="number").columns
        if not pd.api.types.is_bool_dtype(df[column])
        and not pd.api.types.is_complex_dtype(df[column])
    ]

    if numeric_columns:

        outlier_results = detect_outliers(
            df,
            columns=numeric_columns
        )

        for column, details in outlier_results["column_results"].items():

            outlier_count = details["outlier_count"]

            if outlier_count == 0:
                continue

            recommendations.append({
                "issue_type": "potential_outliers",
                "column": column,
                "severity": "medium",
                "description": (
                    f"{outlier_count} potential outlier(s) "
                    "were identified using the IQR method."
                ),
                "suggested_action": (
                    "Inspect the flagged values and verify whether "
                    "they are genuine observations or data errors."
                ),
                "reason": (
                    "Unusual values may influence statistical summaries "
                    "and analytical models."
                )
            })

    # 5. Summarize the results.
    issue_counts = {}

    for recommendation in recommendations:
        issue_type = recommendation["issue_type"]

        issue_counts[issue_type] = (
            issue_counts.get(issue_type, 0) + 1
        )

    return {
        "total_recommendations": len(recommendations),
        "issue_counts": issue_counts,
        "recommendations": recommendations,
        "has_issues": len(recommendations) > 0
    }
