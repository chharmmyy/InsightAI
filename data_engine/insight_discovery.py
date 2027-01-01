
import pandas as pd

from pandas.api.types import (
    is_datetime64_any_dtype,
    is_numeric_dtype,
)

from data_engine.trend_analyzer import analyze_trend
from data_engine.statistical_analyzer import generate_anomaly_insights
from data_engine.relationship_analyzer import generate_relationship_insights
from data_engine.quality_report import generate_data_quality_report


class InsightDiscoveryEngine:
    """
    Automatically discovers evidence-backed insights
    from a Pandas DataFrame.

    Uses existing analytical modules instead of
    duplicating statistical calculations.
    """

    def __init__(
        self,
        anomaly_threshold=3.0,
        max_categories=20,
        correlation_threshold=0.5,
        minimum_group_observations=5,
        minimum_trend_periods=5,
        minimum_relationship_observations=10,
    ):
        self.anomaly_threshold = anomaly_threshold
        self.max_categories = max_categories
        self.correlation_threshold = correlation_threshold

        self.minimum_group_observations = minimum_group_observations
        self.minimum_trend_periods = minimum_trend_periods
        self.minimum_relationship_observations = (
            minimum_relationship_observations
        )

    def _validate_dataframe(self, df):
        """Validate the input dataset."""

        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a Pandas DataFrame.")

        if df.empty:
            raise ValueError(
                "Cannot discover insights from an empty dataset."
            )

        if df.columns.duplicated().any():
            raise ValueError(
                "Dataset contains duplicate column names."
            )

    def _create_insight(
        self,
        insight_type,
        title,
        description,
        evidence,
        severity="informational",
        limitations=None,
    ):
        """Create a standardized insight."""

        return {
            "type": insight_type,
            "title": title,
            "description": description,
            "evidence": evidence,
            "severity": severity,
            "limitations": limitations or [],
        }

    def _discover_performance_insights(self, df):
        """Discover performance differences across categories."""

        insights = []
        warnings = []

        try:
            result = generate_relationship_insights(
                df,
                max_categories=self.max_categories,
                correlation_threshold=self.correlation_threshold,
            )

            for item in result.get("insights", []):

                if item.get("relationship_type") != "categorical_numerical":
                    continue

                evidence = item.get("evidence", {})

                if not evidence:
                    continue

                highest = evidence.get("highest_mean_category")
                lowest = evidence.get("lowest_mean_category")

                if highest is None or lowest is None:
                    continue

                insights.append(
                    self._create_insight(
                        insight_type="performance",
                        title=item.get(
                            "title",
                            "Category performance difference",
                        ),
                        description=item.get("description", ""),
                        evidence=evidence,
                        severity="medium",
                        limitations=[
                            item.get(
                                "caution",
                                "This is a descriptive comparison.",
                            )
                        ],
                    )
                )

            warnings.extend(result.get("warnings", []))

        except Exception as error:
            warnings.append(
                f"Performance discovery could not be completed: {error}"
            )

        return insights, warnings

    def _discover_trend_insights(self, df):
        """Discover trends using available datetime and numeric columns."""

        insights = []
        warnings = []

        date_columns = [
            column
            for column in df.columns
            if is_datetime64_any_dtype(df[column])
        ]

        numeric_columns = [
            column
            for column in df.columns
            if is_numeric_dtype(df[column])
            and not pd.api.types.is_bool_dtype(df[column])
        ]

        if not date_columns:
            return insights, [
                "Trend analysis skipped: no datetime column found."
            ]

        if not numeric_columns:
            return insights, [
                "Trend analysis skipped: no numeric columns found."
            ]

        for date_column in date_columns:

            for metric in numeric_columns:

                try:
                    result = analyze_trend(
                        df,
                        date_column=date_column,
                        metric=metric,
                    )

                    direction_info = result.get("trend_direction", {})

                    if not direction_info:
                        continue

                    direction = direction_info.get("direction")

                    if direction not in {
                        "increasing",
                        "decreasing",
                        "stable",
                    }:
                        continue

                    evidence = {
                        "date_column": date_column,
                        "metric": metric,
                        "frequency": result.get("frequency"),
                        "aggregation": result.get("aggregation"),
                        "period_count": result.get("period_count"),
                        "trend_direction": direction_info,
                    }

                    insights.append(
                        self._create_insight(
                            insight_type="trend",
                            title=f"{metric} shows a {direction} trend",
                            description=(
                                f"The analyzed {metric} values show an "
                                f"overall {direction} trend over time."
                            ),
                            evidence=evidence,
                            severity="medium",
                            limitations=[
                                "The overall trend does not establish its cause.",
                                "The trend classification is descriptive, not a forecast.",
                            ],
                        )
                    )

                except Exception as error:
                    warnings.append(
                        f"Trend analysis skipped for {metric} "
                        f"using {date_column}: {error}"
                    )

        return insights, warnings

    def _discover_anomaly_insights(self, df):
        """Discover statistical anomalies."""

        insights = []
        warnings = []

        try:
            result = generate_anomaly_insights(
                df,
                threshold=self.anomaly_threshold,
            )

            column_insights = result.get("column_insights", {})

            for column, details in column_insights.items():

                anomaly_count = details.get("anomaly_count", 0)

                if anomaly_count <= 0:

                    if details.get("warning"):
                        warnings.append(
                            f"Anomaly analysis warning for {column}: "
                            f"{details['warning']}"
                        )

                    continue

                insights.append(
                    self._create_insight(
                        insight_type="anomaly",
                        title=f"Unusual observations detected in {column}",
                        description=details.get("explanation", ""),
                        evidence={
                            "column": column,
                            "method": result.get("method"),
                            "threshold": result.get("threshold"),
                            "anomaly_count": anomaly_count,
                            "total_observations": details.get(
                                "total_observations"
                            ),
                            "anomaly_percentage": details.get(
                                "anomaly_percentage"
                            ),
                            "anomaly_indices": details.get(
                                "anomaly_indices", []
                            ),
                        },
                        severity="medium",
                        limitations=[
                            "Statistical anomalies are candidates for investigation.",
                            "An unusual value is not automatically a data error.",
                        ],
                    )
                )

            warnings.extend(result.get("warnings", []))

        except Exception as error:
            warnings.append(
                f"Anomaly discovery could not be completed: {error}"
            )

        return insights, warnings

    def _discover_relationship_insights(self, df):
        """Discover numerical and categorical relationships."""

        insights = []
        warnings = []

        try:
            result = generate_relationship_insights(
                df,
                max_categories=self.max_categories,
                correlation_threshold=self.correlation_threshold,
            )

            for item in result.get("insights", []):

                relationship_type = item.get("relationship_type")

                # Categorical-numerical comparisons are already
                # represented as performance insights.
                if relationship_type == "categorical_numerical":
                    continue

                if relationship_type not in {
                    "numerical_numerical",
                    "categorical_categorical",
                }:
                    continue

                insights.append(
                    self._create_insight(
                        insight_type="relationship",
                        title=item.get(
                            "title",
                            "Relationship discovered",
                        ),
                        description=item.get("description", ""),
                        evidence=item.get("evidence", {}),
                        severity="medium",
                        limitations=[
                            item.get(
                                "caution",
                                "A relationship does not establish causation.",
                            )
                        ],
                    )
                )

            warnings.extend(result.get("warnings", []))

        except Exception as error:
            warnings.append(
                f"Relationship discovery could not be completed: {error}"
            )

        return insights, warnings

    def _discover_quality_insights(self, df):
        """Discover data quality issues."""

        insights = []
        warnings = []

        try:
            result = generate_data_quality_report(df)

            recommendations = (
                result.get("cleaning_recommendations", {})
                .get("recommendations", [])
            )

            for recommendation in recommendations:

                insights.append(
                    self._create_insight(
                        insight_type="data_quality",
                        title=(
                            f"Data quality issue: "
                            f"{recommendation.get('issue_type', 'unknown')}"
                        ),
                        description=recommendation.get("description", ""),
                        evidence=recommendation,
                        severity=recommendation.get("severity", "medium"),
                        limitations=[
                            "Review the affected values before applying changes."
                        ],
                    )
                )

            validation = result.get("validation", {})

            if not validation.get("is_valid", True):

                for issue in validation.get("issues", []):

                    insights.append(
                        self._create_insight(
                            insight_type="data_quality",
                            title="Dataset validation issue detected",
                            description=str(issue),
                            evidence={"validation_issue": issue},
                            severity="high",
                        )
                    )

        except Exception as error:
            warnings.append(
                f"Data quality discovery could not be completed: {error}"
            )

        return insights, warnings

    def _apply_sample_size_validation(self, insights):
        """
        Assess whether insights have enough observations
        to support their analysis.

        This adds warnings and limitations without
        removing discovered insights.
        """

        for insight in insights:

            evidence = insight.get("evidence", {})
            limitations = insight.setdefault("limitations", [])

            insight_type = insight.get("type")

            # 1. Performance insights
            if insight_type == "performance":

                groups = evidence.get("groups", {})

                group_counts = {}

                if isinstance(groups, dict):

                    for category, details in groups.items():

                        if isinstance(details, dict):

                            count = details.get("count")

                            if count is not None:
                                group_counts[str(category)] = int(count)

                small_groups = {
                    category: count
                    for category, count in group_counts.items()
                    if count < self.minimum_group_observations
                }

                if group_counts:

                    reliable = not small_groups

                    evidence["sample_size_assessment"] = {
                        "status": (
                            "sufficient"
                            if reliable
                            else "insufficient"
                        ),
                        "group_counts": group_counts,
                        "small_sample_groups": small_groups,
                        "minimum_required_per_group": (
                            self.minimum_group_observations
                        ),
                    }

                    if not reliable:
                        limitations.append(
                            "Some category groups have fewer than "
                            f"{self.minimum_group_observations} "
                            "observations. Performance comparisons "
                            "may be unreliable."
                        )

                else:

                    evidence["sample_size_assessment"] = {
                        "status": "unknown",
                        "reason": "Group observation counts unavailable.",
                    }

            # 2. Trend insights
            elif insight_type == "trend":

                period_count = evidence.get("period_count")

                if period_count is not None:

                    reliable = (
                        period_count >= self.minimum_trend_periods
                    )

                    evidence["sample_size_assessment"] = {
                        "status": (
                            "sufficient"
                            if reliable
                            else "insufficient"
                        ),
                        "period_count": period_count,
                        "minimum_required": self.minimum_trend_periods,
                    }

                    if not reliable:
                        limitations.append(
                            "The trend is based on fewer than "
                            f"{self.minimum_trend_periods} periods. "
                            "Treat the trend as preliminary."
                        )

                else:

                    evidence["sample_size_assessment"] = {
                        "status": "unknown",
                        "reason": "Trend period count unavailable.",
                    }

            # 3. Relationship insights
            elif insight_type == "relationship":

                total_observations = evidence.get(
                    "total_observations"
                )

                if total_observations is not None:

                    reliable = (
                        total_observations
                        >= self.minimum_relationship_observations
                    )

                    evidence["sample_size_assessment"] = {
                        "status": (
                            "sufficient"
                            if reliable
                            else "insufficient"
                        ),
                        "total_observations": total_observations,
                        "minimum_required": (
                            self.minimum_relationship_observations
                        ),
                    }

                    if not reliable:
                        limitations.append(
                            "The relationship analysis uses fewer than "
                            f"{self.minimum_relationship_observations} "
                            "observations. Interpret the result cautiously."
                        )

                else:

                    evidence["sample_size_assessment"] = {
                        "status": "unknown",
                        "reason": "Observation count unavailable.",
                    }

        return insights

    def _deduplicate_warnings(self, warnings):
        """
        Remove duplicate warnings while preserving original order.
        Supports strings and dictionaries.
        """

        unique_warnings = []

        for warning in warnings:

            if warning not in unique_warnings:
                unique_warnings.append(warning)

        return unique_warnings

    def discover_insights(self, df):
        """
        Run all discovery modules and return a unified report.
        """

        self._validate_dataframe(df)

        all_insights = []
        warnings = []

        discovery_methods = [
            self._discover_performance_insights,
            self._discover_trend_insights,
            self._discover_anomaly_insights,
            self._discover_relationship_insights,
            self._discover_quality_insights,
        ]

        for method in discovery_methods:

            discovered, method_warnings = method(df)

            all_insights.extend(discovered)
            warnings.extend(method_warnings)

        # Validate sample sizes before assigning insight IDs.
        all_insights = self._apply_sample_size_validation(
            all_insights
        )

        # Assign stable IDs within this report.
        for index, insight in enumerate(all_insights, start=1):
            insight["id"] = f"INSIGHT_{index:03d}"

        summary = {
            "total_insights": len(all_insights),
            "by_type": {},
            "by_severity": {},
        }

        for insight in all_insights:

            insight_type = insight["type"]
            severity = insight["severity"]

            summary["by_type"][insight_type] = (
                summary["by_type"].get(insight_type, 0) + 1
            )

            summary["by_severity"][severity] = (
                summary["by_severity"].get(severity, 0) + 1
            )

        # Remove duplicate warnings before creating the final report.
        unique_warnings = self._deduplicate_warnings(warnings)

        return {
            "total_insights": len(all_insights),
            "insights": all_insights,
            "summary": summary,
            "warnings": unique_warnings,
        }
