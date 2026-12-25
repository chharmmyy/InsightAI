
import pandas as pd
import plotly.graph_objects as go
import pytest

from ai_engine.visualization_controller import VisualizationController


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "Product": ["Laptop", "Phone", "Tablet", "Laptop"],
        "Sales": [50000, 30000, 20000, 45000],
        "Quantity": [5, 10, 8, 4],
        "Region": ["West", "North", "South", "West"]
    })


@pytest.fixture
def controller():
    return VisualizationController()


def test_execute_bar_chart(controller, sample_df):
    plan = {
        "chart_type": "bar",
        "parameters": {
            "x": "Region",
            "y": "Sales",
            "title": "Sales by Region"
        }
    }

    figure = controller.execute(plan, sample_df)

    assert isinstance(figure, go.Figure)


def test_execute_line_chart(controller, sample_df):
    plan = {
        "chart_type": "line",
        "parameters": {
            "x": "Quantity",
            "y": "Sales"
        }
    }

    figure = controller.execute(plan, sample_df)

    assert isinstance(figure, go.Figure)


def test_execute_scatter_chart(controller, sample_df):
    plan = {
        "chart_type": "scatter",
        "parameters": {
            "x": "Quantity",
            "y": "Sales"
        }
    }

    figure = controller.execute(plan, sample_df)

    assert isinstance(figure, go.Figure)


def test_execute_histogram(controller, sample_df):
    plan = {
        "chart_type": "histogram",
        "parameters": {
            "column": "Sales",
            "bins": 10
        }
    }

    figure = controller.execute(plan, sample_df)

    assert isinstance(figure, go.Figure)


def test_execute_box_chart(controller, sample_df):
    plan = {
        "chart_type": "box",
        "parameters": {
            "column": "Sales",
            "x": "Region"
        }
    }

    figure = controller.execute(plan, sample_df)

    assert isinstance(figure, go.Figure)


def test_execute_pie_chart(controller, sample_df):
    plan = {
        "chart_type": "pie",
        "parameters": {
            "names": "Product",
            "values": "Sales"
        }
    }

    figure = controller.execute(plan, sample_df)

    assert isinstance(figure, go.Figure)


def test_invalid_dataframe_raises_error():
    controller = VisualizationController()

    with pytest.raises(TypeError, match="Pandas DataFrame"):
        controller.execute(
            {"chart_type": "bar", "parameters": {}},
            [1, 2, 3]
        )


def test_invalid_plan_raises_error(sample_df):
    controller = VisualizationController()

    with pytest.raises(TypeError, match="dictionary"):
        controller.execute("invalid plan", sample_df)


def test_unsupported_chart_type_raises_error(sample_df):
    controller = VisualizationController()

    plan = {
        "chart_type": "unsupported",
        "parameters": {}
    }

    with pytest.raises(ValueError, match="Unsupported chart type"):
        controller.execute(plan, sample_df)


def test_invalid_column_is_rejected(sample_df):
    controller = VisualizationController()

    plan = {
        "chart_type": "bar",
        "parameters": {
            "x": "InvalidColumn",
            "y": "Sales"
        }
    }

    with pytest.raises(ValueError):
        controller.execute(plan, sample_df)


def test_missing_parameters_are_rejected(sample_df):
    controller = VisualizationController()

    plan = {
        "chart_type": "bar",
        "parameters": {
            "x": "Region"
        }
    }

    with pytest.raises(ValueError):
        controller.execute(plan, sample_df)


def test_original_dataframe_remains_unchanged(sample_df):
    controller = VisualizationController()
    original_df = sample_df.copy(deep=True)

    plan = {
        "chart_type": "bar",
        "parameters": {
            "x": "Region",
            "y": "Sales"
        }
    }

    controller.execute(plan, sample_df)

    pd.testing.assert_frame_equal(sample_df, original_df)


def test_controller_returns_figure_with_title(sample_df):
    controller = VisualizationController()

    plan = {
        "chart_type": "bar",
        "parameters": {
            "x": "Region",
            "y": "Sales",
            "title": "Regional Sales Comparison"
        }
    }

    figure = controller.execute(plan, sample_df)

    assert figure.layout.title.text == "Regional Sales Comparison"


def test_controller_executes_histogram_with_default_bins(sample_df):
    controller = VisualizationController()

    plan = {
        "chart_type": "histogram",
        "parameters": {
            "column": "Sales"
        }
    }

    figure = controller.execute(plan, sample_df)

    assert isinstance(figure, go.Figure)


def test_empty_dataframe_is_rejected():
    controller = VisualizationController()

    empty_df = pd.DataFrame()

    plan = {
        "chart_type": "bar",
        "parameters": {
            "x": "Region",
            "y": "Sales"
        }
    }

    with pytest.raises(ValueError):
        controller.execute(plan, empty_df)
