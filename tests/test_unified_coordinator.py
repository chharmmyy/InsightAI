
import pandas as pd
import plotly.graph_objects as go
import pytest

from ai_engine.unified_coordinator import UnifiedCoordinator


class MockRouter:
    def __init__(self, intent):
        self.intent = intent
        self.received_question = None
        self.received_df = None

    def route(self, question, df):
        self.received_question = question
        self.received_df = df

        return {
            "intent": self.intent,
            "reason": f"Mock classification: {self.intent}"
        }


class MockAnalysisCoordinator:
    def __init__(self, result=None):
        self.result = result or {
            "status": "success",
            "result": {"Sales": 50000},
            "explanation": "Laptop had the highest sales."
        }

        self.received_question = None
        self.received_df = None

    def analyze(self, question, df):
        self.received_question = question
        self.received_df = df
        return self.result


class MockVisualizationPlanner:
    def __init__(self, plan=None):
        self.plan = plan or {
            "chart_type": "bar",
            "parameters": {
                "x": "Region",
                "y": "Sales",
                "title": "Sales by Region"
            }
        }

        self.received_question = None
        self.received_df = None

    def create_plan(self, question, df):
        self.received_question = question
        self.received_df = df
        return self.plan


class MockVisualizationController:
    def __init__(self, chart=None):
        self.chart = chart or go.Figure()

        self.received_plan = None
        self.received_df = None

    def execute(self, plan, df):
        self.received_plan = plan
        self.received_df = df
        return self.chart


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "Product": ["Laptop", "Phone", "Tablet"],
        "Sales": [50000, 30000, 20000],
        "Region": ["West", "North", "South"]
    })


def create_coordinator(intent):
    router = MockRouter(intent)
    analysis = MockAnalysisCoordinator()
    planner = MockVisualizationPlanner()
    controller = MockVisualizationController()

    coordinator = UnifiedCoordinator(
        router=router,
        analysis_coordinator=analysis,
        visualization_planner=planner,
        visualization_controller=controller
    )

    return coordinator, router, analysis, planner, controller


def test_analysis_request_routes_correctly(sample_df):
    coordinator, router, analysis, planner, controller = (
        create_coordinator("analysis")
    )

    result = coordinator.process(
        "Which product had the highest sales?",
        sample_df
    )

    assert result["status"] == "success"
    assert result["intent"] == "analysis"
    assert result["analysis"]["explanation"] == (
        "Laptop had the highest sales."
    )

    assert router.received_question == (
        "Which product had the highest sales?"
    )

    assert analysis.received_question == (
        "Which product had the highest sales?"
    )

    assert planner.received_question is None
    assert controller.received_plan is None


def test_visualization_request_routes_correctly(sample_df):
    coordinator, router, analysis, planner, controller = (
        create_coordinator("visualization")
    )

    result = coordinator.process(
        "Show sales across regions in a bar chart.",
        sample_df
    )

    assert result["status"] == "success"
    assert result["intent"] == "visualization"
    assert isinstance(result["chart"], go.Figure)

    assert planner.received_question == (
        "Show sales across regions in a bar chart."
    )

    assert controller.received_plan == planner.plan

    assert analysis.received_question is None


def test_unsupported_request_returns_message(sample_df):
    coordinator, router, analysis, planner, controller = (
        create_coordinator("unsupported")
    )

    result = coordinator.process(
        "Find tomorrow's weather.",
        sample_df
    )

    assert result["status"] == "unsupported"
    assert result["intent"] == "unsupported"
    assert "outside the supported capabilities" in result["message"]
    assert result["reason"] == "Mock classification: unsupported"

    assert analysis.received_question is None
    assert planner.received_question is None
    assert controller.received_plan is None


def test_question_is_stripped_before_routing(sample_df):
    coordinator, router, analysis, planner, controller = (
        create_coordinator("analysis")
    )

    coordinator.process("  Show sales  ", sample_df)

    assert router.received_question == "Show sales"
    assert analysis.received_question == "Show sales"


def test_analysis_result_status_is_preserved(sample_df):
    analysis = MockAnalysisCoordinator({
        "status": "unsupported",
        "message": "Analysis operation is unsupported."
    })

    coordinator = UnifiedCoordinator(
        router=MockRouter("analysis"),
        analysis_coordinator=analysis,
        visualization_planner=MockVisualizationPlanner(),
        visualization_controller=MockVisualizationController()
    )

    result = coordinator.process("Analyze data", sample_df)

    assert result["status"] == "unsupported"
    assert result["analysis"]["message"] == (
        "Analysis operation is unsupported."
    )


def test_visualization_chart_is_preserved(sample_df):
    chart = go.Figure()
    chart.update_layout(title="Custom chart")

    coordinator = UnifiedCoordinator(
        router=MockRouter("visualization"),
        analysis_coordinator=MockAnalysisCoordinator(),
        visualization_planner=MockVisualizationPlanner(),
        visualization_controller=MockVisualizationController(chart)
    )

    result = coordinator.process("Show chart", sample_df)

    assert result["chart"] is chart
    assert result["chart"].layout.title.text == "Custom chart"


def test_invalid_question_raises_error(sample_df):
    coordinator, *_ = create_coordinator("analysis")

    with pytest.raises(ValueError, match="Question cannot be empty"):
        coordinator.process("", sample_df)


def test_whitespace_question_raises_error(sample_df):
    coordinator, *_ = create_coordinator("analysis")

    with pytest.raises(ValueError, match="Question cannot be empty"):
        coordinator.process("   ", sample_df)


def test_invalid_dataframe_raises_error():
    coordinator, *_ = create_coordinator("analysis")

    with pytest.raises(TypeError, match="Pandas DataFrame"):
        coordinator.process("Show sales", [1, 2, 3])


def test_empty_dataframe_raises_error():
    coordinator, *_ = create_coordinator("analysis")

    with pytest.raises(ValueError, match="Dataset cannot be empty"):
        coordinator.process("Show sales", pd.DataFrame())


def test_unknown_intent_raises_error(sample_df):
    coordinator, *_ = create_coordinator("prediction")

    with pytest.raises(ValueError, match="Unsupported routing intent"):
        coordinator.process("Predict sales", sample_df)


def test_router_receives_original_dataframe(sample_df):
    coordinator, router, analysis, planner, controller = (
        create_coordinator("analysis")
    )

    coordinator.process("Analyze sales", sample_df)

    assert router.received_df is sample_df
    assert analysis.received_df is sample_df


def test_visualization_receives_original_dataframe(sample_df):
    coordinator, router, analysis, planner, controller = (
        create_coordinator("visualization")
    )

    coordinator.process("Show sales chart", sample_df)

    assert planner.received_df is sample_df
    assert controller.received_df is sample_df


def test_routing_information_is_preserved(sample_df):
    coordinator, *_ = create_coordinator("analysis")

    result = coordinator.process("Analyze sales", sample_df)

    assert result["routing"]["intent"] == "analysis"
    assert result["routing"]["reason"] == (
        "Mock classification: analysis"
    )


def test_original_dataframe_is_not_modified(sample_df):
    original_df = sample_df.copy(deep=True)

    coordinator, *_ = create_coordinator("visualization")

    coordinator.process("Show sales chart", sample_df)

    pd.testing.assert_frame_equal(sample_df, original_df)
