
from ai_engine.analysis_planner import AnalysisPlanner
from ai_engine.plan_validator import PlanValidator
from ai_engine.execution_controller import ExecutionController
from ai_engine.result_explainer import ResultExplainer


class AnalysisCoordinator:
    """
    Coordinates the complete AI-powered data analysis workflow.

    Workflow:
    1. Receive the user's natural-language question.
    2. Generate an analysis plan.
    3. Validate the generated plan.
    4. Execute the validated plan.
    5. Explain the verified analysis result.
    6. Return the complete response.
    """

    def __init__(
        self,
        planner=None,
        validator=None,
        executor=None,
        explainer=None,
    ):
        """Initialize the workflow components."""

        self.planner = planner or AnalysisPlanner()
        self.validator = validator or PlanValidator()
        self.executor = executor or ExecutionController()
        self.explainer = explainer or ResultExplainer()

    def analyze(self, question, df):
        """
        Run the complete AI-powered analysis workflow.

        Returns a dictionary containing the plan,
        validated plan, raw result and explanation.
        """

        if not isinstance(question, str):
            raise TypeError("Question must be a string.")

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        if df is None:
            raise ValueError("Dataset cannot be None.")

        # Step 1: Generate an analysis plan.
        plan = self.planner.create_plan(question, df)

        # Step 2: Handle unsupported questions.
        if isinstance(plan, dict) and plan.get("operation") == "unsupported":
            return {
                "status": "unsupported",
                "question": question,
                "message": plan.get(
                    "message",
                    "This question cannot be handled by the available analysis operations.",
                ),
            }

        # Step 3: Validate the generated plan.
        validated_plan = self.validator.validate(plan, df)

        # Step 4: Execute the validated plan.
        result = self.executor.execute(validated_plan, df)

        # Step 5: Explain the verified analysis result.
        explanation = self.explainer.explain(
            question,
            result,
        )

        # Step 6: Return the complete response.
        return {
            "status": "success",
            "question": question,
            "plan": plan,
            "validated_plan": validated_plan,
            "result": result,
            "explanation": explanation,
        }
