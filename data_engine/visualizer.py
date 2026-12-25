
"""Visualization engine for InsightAI.

Creates validated interactive Plotly charts from Pandas DataFrames.
This module does not modify the original dataset.
"""

import pandas as pd
import plotly.express as px
from pandas.api.types import is_numeric_dtype, is_bool_dtype


class DataVisualizer:
    """Creates interactive visualizations from tabular data."""

    @staticmethod
    def _validate_dataframe(df):
        """Validate the input DataFrame."""

        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a Pandas DataFrame.")

        if df.empty:
            raise ValueError("Cannot create a chart from an empty DataFrame.")

        if df.columns.duplicated().any():
            raise ValueError(
                "DataFrame contains duplicate column names."
            )

    @staticmethod
    def _validate_column(df, column):
        """Check whether a column exists and is unambiguous."""

        if not isinstance(column, str) or not column.strip():
            raise ValueError("Column name must be a non-empty string.")

        if column not in df.columns:
            raise ValueError(f"Column '{column}' does not exist.")

    @classmethod
    def _validate_numeric_column(cls, df, column):
        """Ensure a column contains numeric data."""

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
    def _validate_color_column(cls, df, color):
        """Validate an optional color grouping column."""

        if color is not None:
            cls._validate_column(df, color)

    @staticmethod
    def _validate_title(title):
        """Validate an optional chart title."""

        if title is not None:
            if not isinstance(title, str) or not title.strip():
                raise ValueError(
                    "Chart title must be a non-empty string."
                )

    @classmethod
    def _validate_common(cls, df, title, color=None):
        """Run common validation for chart functions."""

        cls._validate_dataframe(df)
        cls._validate_title(title)
        cls._validate_color_column(df, color)

    @staticmethod
    def _apply_layout(fig, title):
        """Apply a consistent layout to all charts."""

        fig.update_layout(
            title=title,
            template="plotly_white",
            font=dict(size=13),
            margin=dict(l=50, r=30, t=70, b=50),
            hovermode="closest"
        )

        return fig

    @classmethod
    def create_bar_chart(
        cls, df, x, y, color=None, title=None
    ):
        """Create an interactive bar chart."""

        cls._validate_common(df, title, color)
        cls._validate_column(df, x)
        cls._validate_numeric_column(df, y)

        fig = px.bar(
            df.copy(),
            x=x,
            y=y,
            color=color,
            title=title
        )

        fig.update_layout(
            xaxis_title=x,
            yaxis_title=y
        )

        return cls._apply_layout(fig, title)

    @classmethod
    def create_line_chart(
        cls, df, x, y, color=None, title=None
    ):
        """Create an interactive line chart."""

        cls._validate_common(df, title, color)
        cls._validate_column(df, x)
        cls._validate_numeric_column(df, y)

        fig = px.line(
            df.copy(),
            x=x,
            y=y,
            color=color,
            title=title,
            markers=True
        )

        fig.update_layout(
            xaxis_title=x,
            yaxis_title=y
        )

        return cls._apply_layout(fig, title)

    @classmethod
    def create_scatter_plot(
        cls, df, x, y, color=None, title=None
    ):
        """Create an interactive scatter plot."""

        cls._validate_common(df, title, color)
        cls._validate_numeric_column(df, x)
        cls._validate_numeric_column(df, y)

        fig = px.scatter(
            df.copy(),
            x=x,
            y=y,
            color=color,
            title=title
        )

        fig.update_layout(
            xaxis_title=x,
            yaxis_title=y
        )

        return cls._apply_layout(fig, title)

    @classmethod
    def create_histogram(
        cls, df, column, color=None, title=None, bins=20
    ):
        """Create an interactive histogram."""

        cls._validate_common(df, title, color)
        cls._validate_numeric_column(df, column)

        if (
            isinstance(bins, bool)
            or not isinstance(bins, int)
            or bins <= 0
        ):
            raise ValueError("Bins must be a positive integer.")

        fig = px.histogram(
            df.copy(),
            x=column,
            color=color,
            title=title,
            nbins=bins
        )

        fig.update_layout(
            xaxis_title=column,
            yaxis_title="Frequency"
        )

        return cls._apply_layout(fig, title)

    @classmethod
    def create_box_plot(
        cls, df, column, x=None, color=None, title=None
    ):
        """Create an interactive box plot."""

        cls._validate_common(df, title, color)
        cls._validate_numeric_column(df, column)

        if x is not None:
            cls._validate_column(df, x)

        fig = px.box(
            df.copy(),
            x=x,
            y=column,
            color=color,
            title=title
        )

        fig.update_layout(
            xaxis_title=x,
            yaxis_title=column
        )

        return cls._apply_layout(fig, title)

    @classmethod
    def create_pie_chart(
        cls, df, names, values, title=None
    ):
        """Create an interactive pie chart."""

        cls._validate_common(df, title)
        cls._validate_column(df, names)
        cls._validate_numeric_column(df, values)

        if (df[values].dropna() < 0).any():
            raise ValueError(
                "Pie chart values cannot be negative."
            )

        if df[values].dropna().sum() <= 0:
            raise ValueError(
                "Pie chart values must have a positive total."
            )

        fig = px.pie(
            df.copy(),
            names=names,
            values=values,
            title=title
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent+label"
        )

        return cls._apply_layout(fig, title)
