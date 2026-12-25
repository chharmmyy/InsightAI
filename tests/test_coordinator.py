
import pandas as pd
import pytest

from ai_engine.coordinator import AnalysisCoordinator
from ai_engine.plan_validator import PlanValidator
from ai_engine.execution_controller import ExecutionController


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "Product": ["Laptop", "Phone", "Tablet", "Monitor"],
        "Sales": [50000, 30000, 20000, 15000],
        "Region": ["North", "South", "West", "North"],
        "Quantity": [5, 10, 8, 3],
    })


class MockPlanner:
    """Simulates the AI Analysis Planner."""

    def __init__(self, plan=None, error=None):
        self.plan = plan
        self.error = error
        self.received_question = None

    def create_plan(self, question, df):
        self.received_question = question

        if self.error:
            raise self.error

        return self.plan


class MockExplainer:
    """Simulates the AI Result Explainer without API calls."""

    def __init__(self, response="Analysis completed successfully."):
        self.response = response
        self.received_question = None
        self.received_result = None

    def explain(self, question, analysis_result):
        self.received_question = question
        self.received_result = analysis_result
        return self.response


@pytest.fixture
def valid_plan():
    return {
        "operation": "sort_data",
        "parameters": {
            "column": "Sales",
            "ascending": False,
        },
    }


@pytest.fixture
def coordinator(valid_plan):
    planner = MockPlanner(plan=valid_plan)
    explainer = MockExplainer()

    return AnalysisCoordinator(
        planner=planner,
        validator=PlanValidator(),
        executor=ExecutionController(),
        explainer=explainer,
    )


# 1. Test successful complete analysis workflow
def test_successful_analysis(coordinator, sample_dataframe):
    result = coordinator.analyze(
        "Sort sales from highest to lowest",
        sample_dataframe,
    )

    assert result["status"] == "success"
    assert result["question"] == "Sort sales from highest to lowest"
    assert result["plan"]["operation"] == "sort_data"
    assert result["validated_plan"]["operation"] == "sort_data"
    assert result["result"].iloc[0]["Sales"] == 50000
    assert result["explanation"] == "Analysis completed successfully."


# 2. Test that the planner receives the user's question
def test_planner_receives_user_question(
    coordinator, sample_dataframe
):
    question = "Sort sales from highest to lowest"

    coordinator.analyze(question, sample_dataframe)

    assert coordinator.planner.received_question == question


# 3. Test unsupported questions
def test_unsupported_question(sample_dataframe):
    planner = MockPlanner(
        plan={
            "operation": "unsupported",
            "message": "This operation is not supported.",
        }
    )

    coordinator = AnalysisCoordinator(
        planner=planner,
        validator=PlanValidator(),
        executor=ExecutionController(),
        explainer=MockExplainer(),
    )

    result = coordinator.analyze(
        "Predict next year's sales",
        sample_dataframe,
    )

    assert result["status"] == "unsupported"
    assert result["message"] == "This operation is not supported."


# 4. Test invalid analysis plan
def test_invalid_plan_is_rejected(sample_dataframe):
    planner = MockPlanner(
        plan={
            "operation": "delete_dataset",
            "parameters": {},
        }
    )

    coordinator = AnalysisCoordinator(
        planner=planner,
        validator=PlanValidator(),
        executor=ExecutionController(),
        explainer=MockExplainer(),
    )

    with pytest.raises(ValueError):
        coordinator.analyze(
            "Delete the dataset",
            sample_dataframe,
        )


# 5. Test empty question
def test_empty_question_is_rejected(coordinator, sample_dataframe):
    with pytest.raises(ValueError, match="Question cannot be empty"):
        coordinator.analyze("", sample_dataframe)


# 6. Test whitespace-only question
def test_whitespace_question_is_rejected(
    coordinator, sample_dataframe
):
    with pytest.raises(ValueError, match="Question cannot be empty"):
        coordinator.analyze("   ", sample_dataframe)


# 7. Test non-string question
def test_non_string_question_is_rejected(
    coordinator, sample_dataframe
):
    with pytest.raises(TypeError, match="Question must be a string"):
        coordinator.analyze(123, sample_dataframe)


# 8. Test missing dataset
def test_missing_dataset_is_rejected(coordinator):
    with pytest.raises(ValueError, match="Dataset cannot be None"):
        coordinator.analyze("Analyze sales", None)


# 9. Test planner errors are propagated
def test_planner_error_is_propagated(sample_dataframe):
    planner = MockPlanner(
        error=RuntimeError("AI provider failed")
    )

    coordinator = AnalysisCoordinator(
        planner=planner,
        validator=PlanValidator(),
        executor=ExecutionController(),
        explainer=MockExplainer(),
    )

    with pytest.raises(RuntimeError, match="AI provider failed"):
        coordinator.analyze("Analyze sales", sample_dataframe)


# 10. Test original dataset remains unchanged
def test_original_dataframe_remains_unchanged(
    coordinator, sample_dataframe
):
    original = sample_dataframe.copy(deep=True)

    coordinator.analyze(
        "Sort sales from highest to lowest",
        sample_dataframe,
    )

    pd.testing.assert_frame_equal(sample_dataframe, original)


# 11. Test that the explainer receives the question and result
def test_explainer_receives_question_and_result(
    coordinator, sample_dataframe
):
    question = "Sort sales from highest to lowest"

    result = coordinator.analyze(question, sample_dataframe)

    assert coordinator.explainer.received_question == question

    pd.testing.assert_frame_equal(
        coordinator.explainer.received_result,
        result["result"],
    )


# 12. Test that explainer errors are propagated
def test_explainer_error_is_propagated(sample_dataframe, valid_plan):

    class FailingExplainer:
        def explain(self, question, analysis_result):
            raise RuntimeError("Explanation service unavailable")

    coordinator = AnalysisCoordinator(
        planner=MockPlanner(plan=valid_plan),
        validator=PlanValidator(),
        executor=ExecutionController(),
        explainer=FailingExplainer(),
    )

    with pytest.raises(
        RuntimeError,
        match="Explanation service unavailable",
    ):
        coordinator.analyze(
            "Sort sales from highest to lowest",
            sample_dataframe,
        )
