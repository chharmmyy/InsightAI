
import pandas as pd

from data_engine.profiler import generate_profile
from data_engine.validator import validate_dataset
from data_engine.cleaning_recommender import (
    generate_cleaning_recommendations
)


def generate_data_quality_report(df: pd.DataFrame) -> dict:
    """
    Generate a consolidated data quality report.

    This function combines profiling, validation, and
    cleaning recommendations.

    It does not modify the original DataFrame.

    Returns:
        A dictionary containing the complete quality report.
    """

    # 1. Generate the dataset profile.
    profile = generate_profile(df)

    # 2. Validate the dataset.
    validation = validate_dataset(df)

    # 3. Generate cleaning recommendations.
    # Duplicate column names make column-level recommendations
    # ambiguous, so skip that step in this situation.
    if df.columns.duplicated().any():

        recommendations = {
            "total_recommendations": 0,
            "issue_counts": {},
            "recommendations": [],
            "has_issues": False,
            "skipped": True,
            "reason": (
                "Cleaning recommendations were skipped because "
                "the dataset contains duplicate column names."
            )
        }

    else:

        recommendations = generate_cleaning_recommendations(df)

        recommendations["skipped"] = False
        recommendations["reason"] = None

    # 4. Determine the overall data quality status.
    if not validation["is_valid"]:
        overall_status = "invalid"

    elif recommendations["has_issues"]:
        overall_status = "needs_review"

    else:
        overall_status = "good"

    # 5. Return the consolidated report.
    return {
        "overall_status": overall_status,

        "dataset_profile": profile,

        "validation": validation,

        "cleaning_recommendations": recommendations
    }
