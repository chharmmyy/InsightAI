
import pandas as pd

from ai_engine.request_router import RequestRouter
from ai_engine.coordinator import AnalysisCoordinator
from ai_engine.visualization_planner import VisualizationPlanner
from ai_engine.visualization_controller import VisualizationController


class UnifiedCoordinator:
    """
    Routes user requests to the appropriate analysis
    or visualization workflow.
    """

    def __init__(
        self,
        router=None,
        analysis_coordinator=None,
        visualization_planner=None,
        visualization_controller=None
    ):
        self.router = (
            router if router is not None else RequestRouter()
        )

        self.analysis_coordinator = (
            analysis_coordinator
            if analysis_coordinator is not None
            else AnalysisCoordinator()
        )

        self.visualization_planner = (
            visualization_planner
            if visualization_planner is not None
            else VisualizationPlanner()
        )

        self.visualization_controller = (
            visualization_controller
            if visualization_controller is not None
            else VisualizationController()
        )

    def process(self, question: str, df: pd.DataFrame) -> dict:
        """
        Route and process a natural-language data request.

        Supported workflows:
        - Analysis
        - Visualization
        - Unsupported requests
        """

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a Pandas DataFrame.")

        if df.empty:
            raise ValueError("Dataset cannot be empty.")

        question = question.strip()

        # Step 1: Identify the user's request.
        routing_result = self.router.route(question, df)

        intent = routing_result["intent"]

        # Step 2: Handle unsupported requests.
        if intent == "unsupported":
            return {
                "status": "unsupported",
                "intent": intent,
                "question": question,
                "reason": routing_result["reason"],
                "message": (
                    "This request is outside the supported "
                    "capabilities of InsightAI."
                )
            }

        # Step 3: Execute the existing analysis workflow.
        if intent == "analysis":
            analysis_result = self.analysis_coordinator.analyze(
                question,
                df
            )

            return {
                "status": analysis_result["status"],
                "intent": "analysis",
                "question": question,
                "routing": routing_result,
                "analysis": analysis_result
            }

        # Step 4: Execute the visualization workflow.
        if intent == "visualization":
            visualization_plan = (
                self.visualization_planner.create_plan(
                    question,
                    df
                )
            )

            chart = self.visualization_controller.execute(
                visualization_plan,
                df
            )

            return {
                "status": "success",
                "intent": "visualization",
                "question": question,
                "routing": routing_result,
                "plan": visualization_plan,
                "chart": chart
            }

        raise ValueError(
            f"Unsupported routing intent: {intent}"
        )
