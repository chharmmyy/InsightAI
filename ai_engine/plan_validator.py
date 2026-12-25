
import pandas as pd

from data_engine.analyzer import (
    SUPPORTED_AGGREGATIONS,
    SUPPORTED_FILTER_OPERATORS,
    SUPPORTED_CORRELATION_METHODS,
    _is_numeric_column,
)


class PlanValidator:
    """
    Validates AI-generated analysis plans before execution.

    Checks supported operations, parameters, column names,
    data types, and parameter values.
    """

    SUPPORTED_OPERATIONS = {
        "descriptive_statistics",
        "group_by_aggregate",
        "sort_data",
        "filter_data",
        "correlation_analysis",
        "top_bottom_records",
    }

    @staticmethod
    def _validate_dataframe(df):
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a Pandas DataFrame.")

        if df.empty:
            raise ValueError("Dataset cannot be empty.")

        if df.columns.duplicated().any():
            raise ValueError(
                "Analysis does not support duplicate column names."
            )

    @staticmethod
    def _validate_column(df, column):
        if not isinstance(column, str) or not column.strip():
            raise ValueError("Column name must be a non-empty string.")

        if column not in df.columns:
            raise ValueError(
                f"Column '{column}' does not exist in the dataset."
            )

    @staticmethod
    def _validate_numeric_column(df, column):
        PlanValidator._validate_column(df, column)

        if not _is_numeric_column(df[column]):
            raise ValueError(
                f"Column '{column}' must be numerical."
            )

    @staticmethod
    def _validate_parameters(parameters, required, optional):
        if not isinstance(parameters, dict):
            raise ValueError("Analysis parameters must be a dictionary.")

        missing = required - parameters.keys()

        if missing:
            raise ValueError(
                f"Missing required parameters: {sorted(missing)}"
            )

        unexpected = parameters.keys() - required - optional

        if unexpected:
            raise ValueError(
                f"Unsupported parameters: {sorted(unexpected)}"
            )

    @staticmethod
    def _validate_column_list(df, columns, minimum=1):
        if isinstance(columns, str):
            columns = [columns]

        if not isinstance(columns, (list, tuple)):
            raise ValueError(
                "Columns must be provided as a string, list, or tuple."
            )

        if len(columns) < minimum:
            raise ValueError(
                f"At least {minimum} column(s) must be selected."
            )

        if len(columns) != len(set(columns)):
            raise ValueError("Duplicate column selections are not allowed.")

        for column in columns:
            PlanValidator._validate_column(df, column)

        return list(columns)

    @staticmethod
    def _validate_descriptive_statistics(df, parameters):
        PlanValidator._validate_parameters(
            parameters,
            required=set(),
            optional={"columns"}
        )

        columns = parameters.get("columns")

        if columns is not None:
            columns = PlanValidator._validate_column_list(
                df, columns
            )

            for column in columns:
                PlanValidator._validate_numeric_column(df, column)

        return parameters

    @staticmethod
    def _validate_group_by_aggregate(df, parameters):
        PlanValidator._validate_parameters(
            parameters,
            required={"group_by", "metric", "aggregation"},
            optional=set()
        )

        group_columns = PlanValidator._validate_column_list(
            df, parameters["group_by"]
        )

        metric = parameters["metric"]
        PlanValidator._validate_column(df, metric)

        aggregation = parameters["aggregation"]

        if aggregation not in SUPPORTED_AGGREGATIONS:
            raise ValueError(
                f"Unsupported aggregation: {aggregation}"
            )

        if aggregation != "count":
            PlanValidator._validate_numeric_column(df, metric)

        return {
            **parameters,
            "group_by": (
                group_columns[0]
                if isinstance(parameters["group_by"], str)
                else group_columns
            )
        }

    @staticmethod
    def _validate_sort_data(df, parameters):
        PlanValidator._validate_parameters(
            parameters,
            required={"column"},
            optional={"ascending"}
        )

        PlanValidator._validate_column(df, parameters["column"])

        ascending = parameters.get("ascending", True)

        if not isinstance(ascending, bool):
            raise ValueError("ascending must be a boolean.")

        return {
            **parameters,
            "ascending": ascending
        }

    @staticmethod
    def _validate_filter_data(df, parameters):
        PlanValidator._validate_parameters(
            parameters,
            required={"column", "operator"},
            optional={"value"}
        )

        column = parameters["column"]
        operator = parameters["operator"]

        PlanValidator._validate_column(df, column)

        if operator not in SUPPORTED_FILTER_OPERATORS:
            raise ValueError(
                f"Unsupported filter operator: {operator}"
            )

        if operator in {"isna", "notna"}:
            if "value" in parameters:
                raise ValueError(
                    f"Operator '{operator}' does not require a value."
                )
            return parameters

        if "value" not in parameters or parameters["value"] is None:
            raise ValueError(
                f"Operator '{operator}' requires a value."
            )

        value = parameters["value"]
        series = df[column]

        if operator == "isin":
            if not isinstance(value, (list, tuple, set)):
                raise ValueError(
                    "The isin operator requires a list, tuple, or set."
                )

        elif operator == "contains":
            if not isinstance(value, str):
                raise ValueError(
                    "The contains operator requires a string value."
                )

        elif operator in {"gt", "gte", "lt", "lte"}:
            if not _is_numeric_column(series):
                raise ValueError(
                    f"Operator '{operator}' requires a numerical column."
                )

            if isinstance(value, bool) or not isinstance(
                value, (int, float)
            ):
                raise ValueError(
                    "Numeric comparison requires a numerical value."
                )

        return parameters

    @staticmethod
    def _validate_correlation_analysis(df, parameters):
        PlanValidator._validate_parameters(
            parameters,
            required=set(),
            optional={"columns", "method"}
        )

        method = parameters.get("method", "pearson")

        if method not in SUPPORTED_CORRELATION_METHODS:
            raise ValueError(
                f"Unsupported correlation method: {method}"
            )

        columns = parameters.get("columns")

        if columns is None:
            numeric_columns = [
                column for column in df.columns
                if _is_numeric_column(df[column])
            ]

            if len(numeric_columns) < 2:
                raise ValueError(
                    "At least two numerical columns are required."
                )

        else:
            columns = PlanValidator._validate_column_list(
                df, columns, minimum=2
            )

            for column in columns:
                PlanValidator._validate_numeric_column(df, column)

        return {
            **parameters,
            "method": method
        }

    @staticmethod
    def _validate_top_bottom_records(df, parameters):
        PlanValidator._validate_parameters(
            parameters,
            required={"column"},
            optional={"n", "largest"}
        )

        column = parameters["column"]

        PlanValidator._validate_numeric_column(df, column)

        n = parameters.get("n", 5)
        largest = parameters.get("largest", True)

        if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
            raise ValueError("n must be a positive integer.")

        if not isinstance(largest, bool):
            raise ValueError("largest must be a boolean.")

        return {
            **parameters,
            "n": n,
            "largest": largest
        }

    def validate(self, plan, df):
        """
        Validate an AI-generated analysis plan.

        Returns a validated plan or raises an informative error.
        """

        self._validate_dataframe(df)

        if not isinstance(plan, dict):
            raise ValueError("Analysis plan must be a dictionary.")

        if set(plan.keys()) != {"operation", "parameters"}:
            raise ValueError(
                "Plan must contain exactly 'operation' and 'parameters'."
            )

        operation = plan["operation"]
        parameters = plan["parameters"]

        if not isinstance(operation, str):
            raise ValueError("Operation must be a string.")

        if operation not in self.SUPPORTED_OPERATIONS:
            raise ValueError(
                f"Unsupported analysis operation: {operation}"
            )

        validators = {
            "descriptive_statistics":
                self._validate_descriptive_statistics,

            "group_by_aggregate":
                self._validate_group_by_aggregate,

            "sort_data":
                self._validate_sort_data,

            "filter_data":
                self._validate_filter_data,

            "correlation_analysis":
                self._validate_correlation_analysis,

            "top_bottom_records":
                self._validate_top_bottom_records,
        }

        validated_parameters = validators[operation](
            df, parameters
        )

        return {
            "operation": operation,
            "parameters": validated_parameters
        }
