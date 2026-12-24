from data_engine.type_handler import (
    detect_data_types,
    convert_column_type
)
import pandas as pd

from data_engine.cleaning_recommender import (
    generate_cleaning_recommendations
)


SEVERITY_SCORES = {
    "high": 100,
    "medium": 65,
    "low": 30
}

ISSUE_IMPACT_SCORES = {
    "missing_values": 80,
    "duplicate_rows": 90,
    "data_type": 85,
    "potential_outliers": 65
}

ISSUE_RISK_SCORES = {
    "missing_values": 90,
    "duplicate_rows": 60,
    "data_type": 50,
    "potential_outliers": 80
}


def _validate_dataframe(df):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if df.empty:
        raise ValueError("Cannot analyze an empty dataset.")

    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names are not supported.")


def _calculate_affected_records(df, recommendation):
    issue_type = recommendation["issue_type"]
    column = recommendation["column"]

    if issue_type == "duplicate_rows":
        affected_count = int(df.duplicated().sum())

    elif issue_type == "missing_values":
        affected_count = int(df[column].isna().sum())

    elif issue_type == "data_type":
        affected_count = int(df[column].notna().sum())

    elif issue_type == "potential_outliers":
        from data_engine.outlier_detector import detect_outliers

        result = detect_outliers(df, columns=[column])
        affected_count = result["column_results"][column][
            "outlier_count"
        ]

    else:
        affected_count = 0

    percentage = (
        affected_count / len(df) * 100
        if len(df) else 0
    )

    return affected_count, round(percentage, 2)


def _calculate_priority_score(
    severity_score,
    affected_percentage,
    impact_score,
    risk_score
):
    affected_score = min(affected_percentage, 100)

    score = (
        severity_score * 0.30
        + affected_score * 0.25
        + impact_score * 0.30
        + risk_score * 0.15
    )

    return round(score, 2)


def _classify_priority(score):
    if score >= 80:
        return "Critical"
    elif score >= 60:
        return "High"
    elif score >= 35:
        return "Medium"

    return "Low"


def generate_cleaning_priority_report(df):
    """
    Generate a prioritized data-cleaning report.

    This function analyzes data-quality recommendations,
    assigns priority scores, and ranks issues.

    It never modifies the original DataFrame.
    """

    _validate_dataframe(df)

    recommendations_result = generate_cleaning_recommendations(df)

    prioritized_recommendations = []

    for recommendation in recommendations_result["recommendations"]:

        issue_type = recommendation["issue_type"]

        affected_count, affected_percentage = (
            _calculate_affected_records(df, recommendation)
        )

        severity_score = SEVERITY_SCORES.get(
            recommendation["severity"], 30
        )

        impact_score = ISSUE_IMPACT_SCORES.get(issue_type, 50)

        risk_score = ISSUE_RISK_SCORES.get(issue_type, 50)

        priority_score = _calculate_priority_score(
            severity_score,
            affected_percentage,
            impact_score,
            risk_score
        )

        enriched_recommendation = recommendation.copy()

        enriched_recommendation.update({
            "affected_count": affected_count,
            "affected_percentage": affected_percentage,
            "severity_score": severity_score,
            "impact_score": impact_score,
            "risk_score": risk_score,
            "priority_score": priority_score,
            "priority": _classify_priority(priority_score)
        })

        prioritized_recommendations.append(
            enriched_recommendation
        )

    prioritized_recommendations.sort(
        key=lambda item: item["priority_score"],
        reverse=True
    )

    return {
        "total_recommendations": len(prioritized_recommendations),
        "recommendations": prioritized_recommendations,
        "has_issues": bool(prioritized_recommendations)
    }


def _select_missing_value_strategy(df, column):
    """Choose an appropriate missing-value strategy."""

    series = df[column]
    valid_values = series.dropna()

    if valid_values.empty:
        return {
            "action": None,
            "parameters": {},
            "strategy": "manual_review",
            "status": "manual_review",
            "reason": (
                "The entire column is missing. "
                "There are no valid observations for imputation."
            )
        }

    # Numerical columns: choose mean or median.
    if (
        pd.api.types.is_numeric_dtype(series)
        and not pd.api.types.is_bool_dtype(series)
    ):
        if len(valid_values) < 3:
            strategy = "fill_median"
            reason = (
                "The column has fewer than three valid "
                "observations. Median is selected as a "
                "conservative imputation strategy."
            )
        else:
            skewness = valid_values.skew()

            if pd.isna(skewness) or abs(skewness) > 1:
                strategy = "fill_median"
                reason = (
                    "The numerical distribution is highly "
                    "skewed or its skewness cannot be reliably "
                    "estimated. Median is less sensitive "
                    "to extreme values."
                )
            else:
                strategy = "fill_mean"
                reason = (
                    "The numerical distribution is not "
                    "strongly skewed. Mean imputation is "
                    "selected."
                )

        return {
            "action": "handle_missing_values",
            "parameters": {
                "column": column,
                "strategy": strategy
            },
            "strategy": strategy,
            "status": "ready_for_preview",
            "reason": reason
        }

    # Categorical or text columns: use the most frequent value.
    mode_values = valid_values.mode()

    if mode_values.empty:
        return {
            "action": None,
            "parameters": {},
            "strategy": "manual_review",
            "status": "manual_review",
            "reason": "No suitable replacement value was found."
        }

    replacement_value = mode_values.iloc[0]

    return {
        "action": "handle_missing_values",
        "parameters": {
            "column": column,
            "strategy": "fill_value",
            "value": replacement_value
        },
        "strategy": "mode_imputation",
        "status": "ready_for_preview",
        "reason": (
            "The most frequent observed category is selected "
            "to replace missing values."
        )
    }


def _select_data_type_strategy(df, column):
    """Choose and validate a suggested data-type conversion."""

    type_report = detect_data_types(df)
    details = type_report["columns"][column]

    target_type = details["suggested_type"]

    if not details["needs_conversion"]:
        return {
            "action": None,
            "parameters": {},
            "strategy": "no_conversion_needed",
            "status": "manual_review",
            "reason": "No data-type conversion is required."
        }

    try:
        # Validate conversion on a copy before recommending it.
        convert_column_type(
            df=df,
            column=column,
            target_type=target_type
        )

    except (ValueError, TypeError, OverflowError):
        return {
            "action": None,
            "parameters": {},
            "strategy": "manual_review",
            "status": "manual_review",
            "reason": (
                "The suggested type conversion could not be "
                "validated. Review the column values first."
            )
        }

    return {
        "action": "convert_column_type",
        "parameters": {
            "column": column,
            "target_type": target_type
        },
        "strategy": f"convert_to_{target_type}",
        "status": "ready_for_preview",
        "reason": (
            f"The values can be converted to {target_type} "
            "using the existing conversion function."
        )
    }


def select_cleaning_strategy(df, recommendation):
    """
    Select a suitable cleaning strategy for one recommendation.

    This function only analyzes the data. It never modifies
    the original DataFrame or applies a cleaning operation.
    """

    _validate_dataframe(df)

    if not isinstance(recommendation, dict):
        raise TypeError("Recommendation must be a dictionary.")

    issue_type = recommendation.get("issue_type")
    column = recommendation.get("column")

    if issue_type == "missing_values":
        if column not in df.columns:
            raise ValueError(f"Column '{column}' does not exist.")

        result = _select_missing_value_strategy(df, column)

    elif issue_type == "duplicate_rows":
        result = {
            "action": "remove_duplicates",
            "parameters": {
                "subset": None,
                "keep": "first"
            },
            "strategy": "remove_duplicate_rows",
            "status": "ready_for_preview",
            "reason": (
                "Keep the first occurrence of each duplicate "
                "record and remove subsequent duplicates."
            )
        }

    elif issue_type == "data_type":
        if column not in df.columns:
            raise ValueError(f"Column '{column}' does not exist.")

        result = _select_data_type_strategy(df, column)

    elif issue_type == "potential_outliers":
        result = {
            "action": None,
            "parameters": {},
            "strategy": "investigate_outliers",
            "status": "manual_review",
            "reason": (
                "Potential outliers require contextual "
                "investigation. The current cleaning workflow "
                "does not support an outlier treatment action."
            )
        }

    else:
        raise ValueError(
            f"Unsupported issue type: {issue_type}"
        )

    enriched = recommendation.copy()
    enriched.update(result)

    return enriched


def generate_cleaning_strategy_report(df):
    """
    Generate a prioritized report with selected cleaning strategies.

    No cleaning operation is applied.
    """

    _validate_dataframe(df)

    priority_report = generate_cleaning_priority_report(df)

    recommendations = []

    for recommendation in priority_report["recommendations"]:
        selected = select_cleaning_strategy(
            df,
            recommendation
        )

        recommendations.append(selected)

    return {
        "total_recommendations": len(recommendations),
        "recommendations": recommendations,
        "ready_for_preview": sum(
            item["status"] == "ready_for_preview"
            for item in recommendations
        ),
        "manual_review_required": sum(
            item["status"] == "manual_review"
            for item in recommendations
        ),
        "has_issues": bool(recommendations)
    }
