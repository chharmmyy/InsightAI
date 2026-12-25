
import pandas as pd


class VisualizationDataPreparer:
    """
    Prepares datasets for visualization by applying
    appropriate grouping and aggregation.
    """

    SUPPORTED_AGGREGATIONS = {
        "sum",
        "mean",
        "median",
        "min",
        "max",
        "count"
    }

    def prepare(
        self,
        df,
        chart_type,
        parameters,
        aggregation="sum"
    ):
        """
        Prepare data before passing it to the visualizer.

        Bar and line charts:
            Group by x and optional color columns,
            then aggregate y.

        Pie charts:
            Group by names and aggregate values.

        Scatter, histogram and box charts:
            Preserve the original observations.
        """

        self._validate_dataframe(df)
        self._validate_chart_type(chart_type)
        self._validate_parameters(parameters)
        self._validate_aggregation(aggregation)

        chart_type = chart_type.lower()

        if chart_type in {"bar", "line"}:
            return self._prepare_categorical_chart(
                df,
                parameters,
                aggregation
            )

        if chart_type == "pie":
            return self._prepare_pie_chart(
                df,
                parameters,
                aggregation
            )

        return df.copy()

    def _validate_dataframe(self, df):
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if df.empty:
            raise ValueError("Cannot prepare an empty DataFrame.")

        if not df.columns.is_unique:
            raise ValueError("Duplicate column names are not supported.")

    def _validate_chart_type(self, chart_type):
        if not isinstance(chart_type, str):
            raise TypeError("Chart type must be a string.")

        if chart_type.lower() not in {
            "bar",
            "line",
            "scatter",
            "histogram",
            "box",
            "pie"
        }:
            raise ValueError("Unsupported chart type.")

    def _validate_parameters(self, parameters):
        if not isinstance(parameters, dict):
            raise TypeError("Parameters must be a dictionary.")

    def _validate_aggregation(self, aggregation):
        if not isinstance(aggregation, str):
            raise TypeError("Aggregation must be a string.")

        if aggregation.lower() not in self.SUPPORTED_AGGREGATIONS:
            raise ValueError("Unsupported aggregation method.")

    def _prepare_categorical_chart(
        self,
        df,
        parameters,
        aggregation
    ):
        x = parameters.get("x")
        y = parameters.get("y")
        color = parameters.get("color")

        if not x or not y:
            raise ValueError("Bar and line charts require x and y columns.")

        if x not in df.columns or y not in df.columns:
            raise ValueError("Requested columns do not exist.")

        if not pd.api.types.is_numeric_dtype(df[y]):
            raise TypeError("The y column must be numeric.")

        if pd.api.types.is_bool_dtype(df[y]):
            raise TypeError("Boolean columns cannot be aggregated.")

        group_columns = [x]

        if color is not None:
            if color not in df.columns:
                raise ValueError("Color column does not exist.")

            if color not in group_columns:
                group_columns.append(color)

        prepared = (
            df.groupby(
                group_columns,
                dropna=False,
                observed=True
            )[y]
            .agg(aggregation.lower())
            .reset_index()
        )

        return prepared

    def _prepare_pie_chart(
        self,
        df,
        parameters,
        aggregation
    ):
        names = parameters.get("names")
        values = parameters.get("values")

        if not names or not values:
            raise ValueError("Pie charts require names and values columns.")

        if names not in df.columns or values not in df.columns:
            raise ValueError("Requested columns do not exist.")

        if not pd.api.types.is_numeric_dtype(df[values]):
            raise TypeError("Pie chart values must be numeric.")

        if pd.api.types.is_bool_dtype(df[values]):
            raise TypeError("Boolean columns cannot be aggregated.")

        prepared = (
            df.groupby(
                names,
                dropna=False,
                observed=True
            )[values]
            .agg(aggregation.lower())
            .reset_index()
        )

        return prepared
