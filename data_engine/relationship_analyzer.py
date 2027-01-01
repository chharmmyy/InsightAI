
"""Relationship analysis utilities for numerical and categorical data."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from pandas.api.types import (
    is_bool_dtype,
    is_complex_dtype,
    is_numeric_dtype,
    is_object_dtype,
    is_string_dtype,
)


def _validate_dataframe(df):
    """Validate the input DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("DataFrame cannot be empty.")

    if not df.columns.is_unique:
        raise ValueError("DataFrame contains duplicate column names.")


def _validate_columns(df, *columns):
    """Check that requested columns exist."""
    missing = [column for column in columns if column not in df.columns]

    if missing:
        raise ValueError(f"Columns not found: {missing}")


def _validate_categorical_column(df, column):
    """Ensure the column is suitable for categorical analysis."""
    dtype = df[column].dtype

    if (
        is_numeric_dtype(dtype)
        or is_bool_dtype(dtype)
        or is_complex_dtype(dtype)
        or not (
            is_object_dtype(dtype)
            or is_string_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
        )
    ):
        raise ValueError(
            f"Column '{column}' must contain categorical or string data."
        )


def _validate_numeric_column(df, column):
    """Ensure the column contains eligible numerical data."""
    dtype = df[column].dtype

    if (
        not is_numeric_dtype(dtype)
        or is_bool_dtype(dtype)
        or is_complex_dtype(dtype)
    ):
        raise ValueError(
            f"Column '{column}' must contain numerical data."
        )


def analyze_categorical_numeric(
    df,
    category_column,
    metric_column,
):
    """
    Compare a numerical metric across categorical groups.

    Calculates count, mean, median, minimum, and maximum
    for each category.

    Missing and non-finite metric values are excluded.
    The original DataFrame is never modified.
    """
    _validate_dataframe(df)
    _validate_columns(df, category_column, metric_column)

    if category_column == metric_column:
        raise ValueError(
            "Category and metric columns must be different."
        )

    _validate_categorical_column(df, category_column)
    _validate_numeric_column(df, metric_column)

    working_df = df[[category_column, metric_column]].copy()

    numeric_values = pd.to_numeric(
        working_df[metric_column],
        errors="coerce",
    )

    finite_values = np.isfinite(
        numeric_values.to_numpy(
            dtype="float64",
            na_value=np.nan,
        )
    )

    valid_mask = (
        working_df[category_column].notna()
        & finite_values
    )

    valid_df = working_df.loc[valid_mask].copy()

    total_observations = len(valid_df)
    excluded_observations = len(df) - total_observations

    if total_observations == 0:
        return {
            "category_column": category_column,
            "metric_column": metric_column,
            "groups": {},
            "category_count": 0,
            "total_observations": 0,
            "excluded_observations": excluded_observations,
            "highest_mean_category": None,
            "lowest_mean_category": None,
            "mean_difference": None,
            "warning": (
                "No valid observations available for comparison."
            ),
        }

    valid_df[metric_column] = (
        numeric_values.loc[valid_mask].astype(float)
    )

    grouped = valid_df.groupby(
        category_column,
        sort=False,
        observed=True,
    )[metric_column]

    groups = {}

    for category, values in grouped:
        groups[category] = {
            "count": int(values.count()),
            "mean": float(values.mean()),
            "median": float(values.median()),
            "min": float(values.min()),
            "max": float(values.max()),
        }

    highest_mean_category = max(
        groups,
        key=lambda category: groups[category]["mean"],
    )

    lowest_mean_category = min(
        groups,
        key=lambda category: groups[category]["mean"],
    )

    highest_mean = groups[highest_mean_category]["mean"]
    lowest_mean = groups[lowest_mean_category]["mean"]

    return {
        "category_column": category_column,
        "metric_column": metric_column,
        "groups": groups,
        "category_count": len(groups),
        "total_observations": total_observations,
        "excluded_observations": excluded_observations,
        "highest_mean_category": highest_mean_category,
        "lowest_mean_category": lowest_mean_category,
        "mean_difference": float(highest_mean - lowest_mean),
        "warning": None,
    }


def analyze_categorical_relationship(
    df,
    column1,
    column2,
):
    """
    Analyze the association between two categorical columns.

    Uses the Chi-square test of independence and Cramér's V.

    Missing observations are excluded.
    The original DataFrame is never modified.
    """
    _validate_dataframe(df)
    _validate_columns(df, column1, column2)

    if column1 == column2:
        raise ValueError("Both columns must be different.")

    _validate_categorical_column(df, column1)
    _validate_categorical_column(df, column2)

    working_df = df[[column1, column2]].dropna().copy()

    total_observations = len(working_df)
    excluded_observations = len(df) - total_observations

    if total_observations == 0:
        raise ValueError(
            "No valid observations available for analysis."
        )

    contingency_table = pd.crosstab(
        working_df[column1],
        working_df[column2],
    )

    rows, columns = contingency_table.shape

    if rows < 2 or columns < 2:
        raise ValueError(
            "Both categorical columns must contain "
            "at least two observed categories."
        )

    chi2, p_value, degrees_of_freedom, expected = (
        chi2_contingency(
            contingency_table,
            correction=False,
        )
    )

    denominator = total_observations * min(
        rows - 1,
        columns - 1,
    )

    cramers_v = np.sqrt(chi2 / denominator)

    expected_below_5 = int((expected < 5).sum())
    expected_total = expected.size

    expected_below_5_percentage = (
        expected_below_5 / expected_total * 100
    )

    small_expected_frequency_warning = (
        bool((expected < 1).any())
        or expected_below_5_percentage > 20
    )

    warnings = []

    if small_expected_frequency_warning:
        warnings.append(
            "Chi-square approximation may be unreliable "
            "because expected cell frequencies are small."
        )

    return {
        "column1": column1,
        "column2": column2,
        "total_observations": total_observations,
        "excluded_observations": excluded_observations,
        "category_counts": {
            column1: int(rows),
            column2: int(columns),
        },
        "contingency_table": {
            str(index): {
                str(category): int(value)
                for category, value in row.items()
            }
            for index, row in contingency_table.iterrows()
        },
        "chi_square": float(chi2),
        "degrees_of_freedom": int(degrees_of_freedom),
        "p_value": float(p_value),
        "cramers_v": float(cramers_v),
        "expected_frequencies": {
            str(index): {
                str(category): float(value)
                for category, value in row.items()
            }
            for index, row in pd.DataFrame(
                expected,
                index=contingency_table.index,
                columns=contingency_table.columns,
            ).iterrows()
        },
        "expected_cells_below_5": expected_below_5,
        "expected_cells_below_5_percentage": float(
            expected_below_5_percentage
        ),
        "small_expected_frequency_warning": (
            small_expected_frequency_warning
        ),
        "warnings": warnings,
        "association_detected": bool(p_value < 0.05),
        "interpretation": (
            "Statistical evidence of an association was detected."
            if p_value < 0.05
            else "Insufficient statistical evidence of an association."
        ),
    }


def discover_relationships(
    df,
    max_categories=20,
    correlation_threshold=0.5,
):
    """
    Automatically discover relationships between dataset columns.

    Analyzes numerical-numerical, categorical-numerical,
    and categorical-categorical relationships.
    """
    from data_engine.analyzer import correlation_analysis

    _validate_dataframe(df)

    if (
        not isinstance(max_categories, int)
        or isinstance(max_categories, bool)
        or max_categories < 2
    ):
        raise ValueError(
            "max_categories must be an integer of at least 2."
        )

    if (
        not isinstance(correlation_threshold, (int, float))
        or isinstance(correlation_threshold, bool)
        or not np.isfinite(correlation_threshold)
        or not 0 <= correlation_threshold <= 1
    ):
        raise ValueError(
            "correlation_threshold must be between 0 and 1."
        )

    numerical_columns = []
    categorical_columns = []
    skipped_columns = []

    for column in df.columns:
        dtype = df[column].dtype

        if (
            is_numeric_dtype(dtype)
            and not is_bool_dtype(dtype)
            and not is_complex_dtype(dtype)
        ):
            numerical_columns.append(column)

        elif (
            is_object_dtype(dtype)
            or is_string_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
        ):
            category_count = df[column].nunique(dropna=True)

            if category_count > max_categories:
                skipped_columns.append({
                    "column": column,
                    "reason": "High cardinality",
                    "unique_categories": int(category_count),
                })

            elif category_count >= 2:
                categorical_columns.append(column)

            else:
                skipped_columns.append({
                    "column": column,
                    "reason": "Insufficient categories",
                    "unique_categories": int(category_count),
                })

        else:
            skipped_columns.append({
                "column": column,
                "reason": "Unsupported data type",
            })

    numerical_relationships = []
    categorical_numeric_relationships = []
    categorical_relationships = []

    # 1. Numerical-numerical relationships.
    for column1, column2 in combinations(
        numerical_columns,
        2,
    ):
        pearson_matrix = correlation_analysis(
            df,
            columns=[column1, column2],
            method="pearson",
        )

        pearson_value = pearson_matrix.loc[
            column1,
            column2,
        ]

        spearman_value = (
            df[[column1, column2]]
            .corr(method="spearman")
            .iloc[0, 1]
        )

        if pd.isna(pearson_value) or pd.isna(spearman_value):
            continue

        if (
            abs(pearson_value) < correlation_threshold
            and abs(spearman_value) < correlation_threshold
        ):
            continue

        pair_data = df[[column1, column2]].to_numpy(
            dtype="float64",
            na_value=np.nan,
        )

        valid_pairs = np.isfinite(pair_data).all(axis=1)
        total_observations = int(valid_pairs.sum())

        numerical_relationships.append({
            "column1": column1,
            "column2": column2,
            "relationship_type": "numerical_numerical",
            "pearson_correlation": float(pearson_value),
            "spearman_correlation": float(spearman_value),
            "total_observations": total_observations,
        })

    # 2. Categorical-numerical relationships.
    for category_column in categorical_columns:
        for metric_column in numerical_columns:
            result = analyze_categorical_numeric(
                df,
                category_column,
                metric_column,
            )

            if result["category_count"] >= 2:
                categorical_numeric_relationships.append({
                    "column1": category_column,
                    "column2": metric_column,
                    "relationship_type": "categorical_numerical",
                    **result,
                })

    # 3. Categorical-categorical relationships.
    for column1, column2 in combinations(
        categorical_columns,
        2,
    ):
        try:
            result = analyze_categorical_relationship(
                df,
                column1,
                column2,
            )

            categorical_relationships.append(result)

        except ValueError as error:
            categorical_relationships.append({
                "column1": column1,
                "column2": column2,
                "relationship_type": "categorical_categorical",
                "warning": str(error),
            })

    total_relationships = (
        len(numerical_relationships)
        + len(categorical_numeric_relationships)
        + len(categorical_relationships)
    )

    return {
        "numerical_relationships": numerical_relationships,
        "categorical_numeric_relationships": (
            categorical_numeric_relationships
        ),
        "categorical_relationships": categorical_relationships,
        "skipped_columns": skipped_columns,
        "summary": {
            "total_relationships": total_relationships,
            "total_skipped_columns": len(skipped_columns),
            "numerical_relationships": len(
                numerical_relationships
            ),
            "categorical_numeric_relationships": len(
                categorical_numeric_relationships
            ),
            "categorical_relationships": len(
                categorical_relationships
            ),
        },
    }


def generate_relationship_insights(
    df,
    max_categories=20,
    correlation_threshold=0.5,
):
    """
    Generate readable, evidence-backed insights from discovered
    relationships in a dataset.

    Numerical correlations describe associations, not causation.
    Categorical-numerical comparisons are descriptive and do not
    establish statistical significance.
    Categorical associations use the existing Chi-square results.

    Returns structured insights, warnings, and discovery results.
    """
    discovery = discover_relationships(
        df,
        max_categories=max_categories,
        correlation_threshold=correlation_threshold,
    )

    insights = []
    warnings = []

    # 1. Numerical-numerical insights.
    for relationship in discovery["numerical_relationships"]:
        column1 = relationship["column1"]
        column2 = relationship["column2"]

        pearson = relationship["pearson_correlation"]
        spearman = relationship["spearman_correlation"]

        strength = abs(pearson)

        if strength >= 0.7:
            strength_label = "strong"
        elif strength >= 0.4:
            strength_label = "moderate"
        else:
            strength_label = "weak"

        direction = "positive" if pearson > 0 else "negative"

        insights.append({
            "relationship_type": "numerical_numerical",
            "title": f"{column1} and {column2} are correlated",
            "description": (
                f"{column1} and {column2} show a "
                f"{strength_label} {direction} linear correlation. "
                f"When one variable increases, the other tends to "
                f"{'increase' if pearson > 0 else 'decrease'}."
            ),
            "evidence": {
                "pearson_correlation": pearson,
                "spearman_correlation": spearman,
                "correlation_strength": strength_label,
                "correlation_direction": direction,
                "total_observations": relationship["total_observations"],
            },
            "caution": (
                "Correlation does not establish causation. "
                "The observed relationship may be influenced by "
                "other variables."
            ),
        })

    # 2. Categorical-numerical insights.
    for relationship in discovery[
        "categorical_numeric_relationships"
    ]:
        category_column = relationship["category_column"]
        metric_column = relationship["metric_column"]

        highest = relationship["highest_mean_category"]
        lowest = relationship["lowest_mean_category"]
        difference = relationship["mean_difference"]

        if highest is None or lowest is None or difference is None:
            warnings.append({
                "relationship": (
                    f"{category_column} and {metric_column}"
                ),
                "reason": relationship.get(
                    "warning",
                    "Insufficient valid observations.",
                ),
            })
            continue

        insights.append({
            "relationship_type": "categorical_numerical",
            "title": (
                f"{metric_column} varies across {category_column}"
            ),
            "description": (
                f"The highest average {metric_column} is observed "
                f"for {highest!r}, while the lowest average is "
                f"observed for {lowest!r}. The difference between "
                f"these averages is {difference:.2f}."
            ),
            "evidence": {
                "category_column": category_column,
                "metric_column": metric_column,
                "highest_mean_category": highest,
                "highest_mean": relationship["groups"][highest]["mean"],
                "lowest_mean_category": lowest,
                "lowest_mean": relationship["groups"][lowest]["mean"],
                "mean_difference": difference,
                "total_observations": (
                    relationship["total_observations"]
                ),
                "groups": relationship["groups"],
            },
            "caution": (
                "This is a descriptive comparison of group averages. "
                "It does not establish statistical significance or "
                "prove that category membership causes the difference."
            ),
        })

    # 3. Categorical-categorical insights.
    for relationship in discovery["categorical_relationships"]:
        column1 = relationship["column1"]
        column2 = relationship["column2"]

        if "p_value" not in relationship:
            warnings.append({
                "relationship": f"{column1} and {column2}",
                "reason": relationship.get(
                    "warning",
                    "Unable to analyze this relationship.",
                ),
            })
            continue

        p_value = relationship["p_value"]
        cramers_v = relationship["cramers_v"]
        total_observations = relationship["total_observations"]

        if relationship["association_detected"]:
            description = (
                f"Statistical evidence of an association was detected "
                f"between {column1} and {column2} "
                f"(p = {p_value:.4f}). "
                f"The observed association strength, measured by "
                f"Cramér's V, is {cramers_v:.3f}."
            )
        else:
            description = (
                f"Insufficient statistical evidence of an association "
                f"was found between {column1} and {column2} "
                f"(p = {p_value:.4f}). "
                f"The observed association strength, measured by "
                f"Cramér's V, is {cramers_v:.3f}."
            )

        # Cramér's V can be unstable with small samples or
        # sparse expected cell frequencies.
        if (
            total_observations < 10
            or relationship.get(
                "small_expected_frequency_warning",
                False,
            )
        ):
            description += (
                " However, the estimated association strength should "
                "be interpreted cautiously because the sample size "
                "is small or expected cell frequencies are sparse. "
                "The observed Cramér's V may be unstable."
            )

        insights.append({
            "relationship_type": "categorical_categorical",
            "title": (
                f"Association analysis: {column1} and {column2}"
            ),
            "description": description,
            "evidence": {
                "chi_square": relationship["chi_square"],
                "p_value": p_value,
                "degrees_of_freedom": (
                    relationship["degrees_of_freedom"]
                ),
                "cramers_v": cramers_v,
                "association_detected": (
                    relationship["association_detected"]
                ),
                "total_observations": total_observations,
            },
            "caution": (
                "An association does not establish causation. "
                "Cramér's V describes association strength, while "
                "the p-value measures evidence against independence."
            ),
        })

        warnings.extend(
            {
                "relationship": f"{column1} and {column2}",
                "reason": warning,
            }
            for warning in relationship.get("warnings", [])
        )

    # 4. Add a caution about testing multiple relationships.
    total_tests = (
        discovery["summary"]["numerical_relationships"]
        + discovery["summary"]["categorical_relationships"]
    )

    if total_tests > 1:
        warnings.append({
            "relationship": "Overall analysis",
            "reason": (
                f"{total_tests} numerical or categorical "
                "relationship analyses were performed. "
                "P-values have not been adjusted for multiple "
                "comparisons, so some significant results may "
                "occur by chance."
            ),
        })

    # 5. Return structured results.
    return {
        "insights": insights,
        "warnings": warnings,
        "summary": {
            "total_insights": len(insights),
            "total_warnings": len(warnings),
            "numerical_insights": sum(
                item["relationship_type"] == "numerical_numerical"
                for item in insights
            ),
            "categorical_numeric_insights": sum(
                item["relationship_type"] == "categorical_numerical"
                for item in insights
            ),
            "categorical_insights": sum(
                item["relationship_type"] == "categorical_categorical"
                for item in insights
            ),
        },
        "discovery": discovery,
    }
