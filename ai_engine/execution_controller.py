
from data_engine.analyzer import (
    descriptive_statistics,
    group_by_aggregate,
    sort_data,
    filter_data,
    correlation_analysis,
    top_bottom_records,
)


class ExecutionController:
    """
    Executes validated AI analysis plans using predefined
    data analysis functions.
    """

    def __init__(self):
        self._operations = {
            "descriptive_statistics": descriptive_statistics,
            "group_by_aggregate": group_by_aggregate,
            "sort_data": sort_data,
            "filter_data": filter_data,
            "correlation_analysis": correlation_analysis,
            "top_bottom_records": top_bottom_records,
        }

    def execute(self, validated_plan, df):
        """
        Execute a validated analysis plan against a DataFrame.

        Parameters
        ----------
        validated_plan : dict
            Plan returned by PlanValidator.validate().

        df : pandas.DataFrame
            Dataset to analyze.

        Returns
        -------
        Any
            Result returned by the selected analysis function.
        """

        if not isinstance(validated_plan, dict):
            raise TypeError("Validated plan must be a dictionary.")

        if set(validated_plan.keys()) != {"operation", "parameters"}:
            raise ValueError("Invalid validated plan structure.")

        operation = validated_plan["operation"]
        parameters = validated_plan["parameters"]

        if not isinstance(operation, str):
            raise ValueError("Operation must be a string.")

        if not isinstance(parameters, dict):
            raise ValueError("Parameters must be a dictionary.")

        analysis_function = self._operations.get(operation)

        if analysis_function is None:
            raise ValueError(
                f"Unsupported analysis operation: {operation}"
            )

        return analysis_function(df, **parameters)
