
import pandas as pd

from ai_engine.visualization_validator import VisualizationPlanValidator
from data_engine.visualizer import DataVisualizer
from data_engine.visualization_preparer import VisualizationDataPreparer


class VisualizationController:
    """
    Coordinates visualization plan validation,
    data preparation, and chart execution.
    """

    def __init__(
        self,
        validator=None,
        visualizer=None,
        preparer=None
    ):
        self.validator = (
            validator
            if validator is not None
            else VisualizationPlanValidator()
        )

        self.visualizer = (
            visualizer
            if visualizer is not None
            else DataVisualizer()
        )

        self.preparer = (
            preparer
            if preparer is not None
            else VisualizationDataPreparer()
        )

        self.chart_methods = {
            "bar": self.visualizer.create_bar_chart,
            "line": self.visualizer.create_line_chart,
            "scatter": self.visualizer.create_scatter_plot,
            "histogram": self.visualizer.create_histogram,
            "box": self.visualizer.create_box_plot,
            "pie": self.visualizer.create_pie_chart
        }

    def execute(self, plan: dict, df: pd.DataFrame):
        """
        Validate the visualization plan, prepare the data,
        and create the requested chart.
        """

        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                "Input must be a Pandas DataFrame."
            )

        if not isinstance(plan, dict):
            raise TypeError(
                "Visualization plan must be a dictionary."
            )

        # Step 1: Validate the visualization plan.
        validated_plan = self.validator.validate(plan, df)

        chart_type = validated_plan["chart_type"]
        parameters = validated_plan["parameters"]

        # Step 2: Check whether the chart type is supported.
        if chart_type not in self.chart_methods:
            raise ValueError(
                f"Unsupported chart type: {chart_type}"
            )

        # Step 3: Prepare the data for visualization.
        prepared_df = self.preparer.prepare(
            df,
            chart_type,
            parameters
        )

        # Step 4: Execute the appropriate chart method.
        chart_method = self.chart_methods[chart_type]

        return chart_method(
            prepared_df,
            **parameters
        )
