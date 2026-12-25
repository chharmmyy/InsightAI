
"""Validation layer for AI-generated visualization plans."""

import pandas as pd
from pandas.api.types import is_numeric_dtype, is_bool_dtype


class VisualizationPlanValidator:
    """Validates and normalizes visualization plans."""

    SUPPORTED_CHARTS = {
        "bar",
        "line",
        "scatter",
        "histogram",
        "box",
        "pie"
    }

    CHART_PARAMETERS = {
        "bar": {"x", "y", "color", "title"},
        "line": {"x", "y", "color", "title"},
        "scatter": {"x", "y", "color", "title"},
        "histogram": {"column", "color", "title", "bins"},
        "box": {"column", "x", "color", "title"},
        "pie": {"names", "values", "title"}
    }

    def validate(self, plan, df):
        """Validate a visualization plan and return a normalized copy."""

        self._validate_dataframe(df)

        if not isinstance(plan, dict):
            raise TypeError("Visualization plan must be a dictionary.")

        chart_type = plan.get("chart_type")

        if not isinstance(chart_type, str):
            raise ValueError("Chart type must be a string.")

        chart_type = chart_type.strip().lower()

        if chart_type not in self.SUPPORTED_CHARTS:
            raise ValueError(
                f"Unsupported chart type: '{chart_type}'. "
                f"Supported charts: {sorted(self.SUPPORTED_CHARTS)}"
            )

        parameters = plan.get("parameters")

        if not isinstance(parameters, dict):
            raise ValueError(
                "Visualization parameters must be a dictionary."
            )

        allowed_parameters = self.CHART_PARAMETERS[chart_type]

        unexpected = set(parameters) - allowed_parameters

        if unexpected:
            raise ValueError(
                f"Unexpected parameters for {chart_type} chart: "
                f"{sorted(unexpected)}"
            )

        normalized = parameters.copy()

        if chart_type in {"bar", "line"}:
            self._validate_column(df, normalized.get("x"))
            self._validate_numeric_column(df, normalized.get("y"))

        elif chart_type == "scatter":
            self._validate_numeric_column(df, normalized.get("x"))
            self._validate_numeric_column(df, normalized.get("y"))

        elif chart_type == "histogram":
            self._validate_numeric_column(
                df, normalized.get("column")
            )

            bins = normalized.get("bins", 20)

            if (
                isinstance(bins, bool)
                or not isinstance(bins, int)
                or bins <= 0
            ):
                raise ValueError(
                    "Histogram bins must be a positive integer."
                )

            normalized["bins"] = bins

        elif chart_type == "box":
            self._validate_numeric_column(
                df, normalized.get("column")
            )

            if normalized.get("x") is not None:
                self._validate_column(df, normalized["x"])

        elif chart_type == "pie":
            self._validate_column(df, normalized.get("names"))

            values = normalized.get("values")
            self._validate_numeric_column(df, values)

            valid_values = df[values].dropna()

            if (valid_values < 0).any():
                raise ValueError(
                    "Pie chart values cannot be negative."
                )

            if valid_values.sum() <= 0:
                raise ValueError(
                    "Pie chart values must have a positive total."
                )

        self._validate_optional_parameters(df, normalized)

        return {
            "chart_type": chart_type,
            "parameters": normalized
        }

    @staticmethod
    def _validate_dataframe(df):
        """Validate the dataset."""

        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                "Input must be a Pandas DataFrame."
            )

        if df.empty:
            raise ValueError(
                "Cannot validate a chart plan for an empty DataFrame."
            )

        if df.columns.duplicated().any():
            raise ValueError(
                "DataFrame contains duplicate column names."
            )

    @staticmethod
    def _validate_column(df, column):
        """Check whether a column exists."""

        if not isinstance(column, str) or not column.strip():
            raise ValueError(
                "A valid column name must be provided."
            )

        if column not in df.columns:
            raise ValueError(
                f"Column '{column}' does not exist in the dataset."
            )

    @classmethod
    def _validate_numeric_column(cls, df, column):
        """Check whether a column contains numeric data."""

        cls._validate_column(df, column)

        if (
            not is_numeric_dtype(df[column])
            or is_bool_dtype(df[column])
        ):
            raise TypeError(
                f"Column '{column}' must contain numeric values."
            )

        if not df[column].notna().any():
            raise ValueError(
                f"Column '{column}' contains no valid values."
            )

    @classmethod
    def _validate_optional_parameters(cls, df, parameters):
        """Validate optional chart parameters."""

        color = parameters.get("color")

        if color is not None:
            cls._validate_column(df, color)

        title = parameters.get("title")

        if title is not None:
            if not isinstance(title, str) or not title.strip():
                raise ValueError(
                    "Chart title must be a non-empty string."
                )
