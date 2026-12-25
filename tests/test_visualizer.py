
import pandas as pd
import pytest
import plotly.graph_objects as go

from data_engine.visualizer import DataVisualizer


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "Product": ["Laptop", "Mobile", "Tablet", "Monitor", "Keyboard"],
        "Sales": [50000, 30000, 20000, 15000, 5000],
        "Quantity": [5, 10, 8, 4, 15],
        "Region": ["West", "North", "South", "East", "West"],
        "Month": ["Jan", "Feb", "Mar", "Apr", "May"]
    })


@pytest.fixture
def visualizer():
    return DataVisualizer


# --------------------------------------------------
# BAR CHART TESTS
# --------------------------------------------------

def test_create_bar_chart(sample_df, visualizer):
    fig = visualizer.create_bar_chart(
        sample_df, "Product", "Sales", title="Product Sales"
    )

    assert isinstance(fig, go.Figure)
    assert fig.layout.title.text == "Product Sales"
    assert len(fig.data) == 1


def test_bar_chart_with_color(sample_df, visualizer):
    fig = visualizer.create_bar_chart(
        sample_df, "Product", "Sales", color="Region"
    )

    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0


# --------------------------------------------------
# LINE CHART TESTS
# --------------------------------------------------

def test_create_line_chart(sample_df, visualizer):
    fig = visualizer.create_line_chart(
        sample_df, "Month", "Sales"
    )

    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1


def test_line_chart_with_color(sample_df, visualizer):
    fig = visualizer.create_line_chart(
        sample_df, "Month", "Sales", color="Region"
    )

    assert isinstance(fig, go.Figure)


# --------------------------------------------------
# SCATTER PLOT TESTS
# --------------------------------------------------

def test_create_scatter_plot(sample_df, visualizer):
    fig = visualizer.create_scatter_plot(
        sample_df, "Sales", "Quantity"
    )

    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1


def test_scatter_plot_with_color(sample_df, visualizer):
    fig = visualizer.create_scatter_plot(
        sample_df, "Sales", "Quantity", color="Region"
    )

    assert isinstance(fig, go.Figure)


# --------------------------------------------------
# HISTOGRAM TESTS
# --------------------------------------------------

def test_create_histogram(sample_df, visualizer):
    fig = visualizer.create_histogram(
        sample_df, "Sales"
    )

    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1


def test_histogram_with_custom_bins(sample_df, visualizer):
    fig = visualizer.create_histogram(
        sample_df, "Sales", bins=10
    )

    assert isinstance(fig, go.Figure)


def test_histogram_invalid_bins(sample_df, visualizer):
    with pytest.raises(ValueError):
        visualizer.create_histogram(
            sample_df, "Sales", bins=0
        )


# --------------------------------------------------
# BOX PLOT TESTS
# --------------------------------------------------

def test_create_box_plot(sample_df, visualizer):
    fig = visualizer.create_box_plot(
        sample_df, "Sales"
    )

    assert isinstance(fig, go.Figure)


def test_box_plot_grouped(sample_df, visualizer):
    fig = visualizer.create_box_plot(
        sample_df, "Sales", x="Region"
    )

    assert isinstance(fig, go.Figure)


# --------------------------------------------------
# PIE CHART TESTS
# --------------------------------------------------

def test_create_pie_chart(sample_df, visualizer):
    fig = visualizer.create_pie_chart(
        sample_df, "Product", "Sales"
    )

    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1


def test_pie_chart_negative_values(visualizer):
    df = pd.DataFrame({
        "Category": ["A", "B"],
        "Value": [100, -20]
    })

    with pytest.raises(ValueError):
        visualizer.create_pie_chart(
            df, "Category", "Value"
        )


def test_pie_chart_zero_total(visualizer):
    df = pd.DataFrame({
        "Category": ["A", "B"],
        "Value": [0, 0]
    })

    with pytest.raises(ValueError):
        visualizer.create_pie_chart(
            df, "Category", "Value"
        )


# --------------------------------------------------
# VALIDATION TESTS
# --------------------------------------------------

def test_empty_dataframe(visualizer):
    df = pd.DataFrame()

    with pytest.raises(ValueError):
        visualizer.create_bar_chart(
            df, "Product", "Sales"
        )


def test_non_dataframe_input(visualizer):
    with pytest.raises(TypeError):
        visualizer.create_bar_chart(
            [1, 2, 3], "Product", "Sales"
        )


def test_missing_column(sample_df, visualizer):
    with pytest.raises(ValueError):
        visualizer.create_bar_chart(
            sample_df, "Unknown", "Sales"
        )


def test_non_numeric_y_column(sample_df, visualizer):
    with pytest.raises(TypeError):
        visualizer.create_bar_chart(
            sample_df, "Product", "Region"
        )


def test_scatter_requires_numeric_columns(sample_df, visualizer):
    with pytest.raises(TypeError):
        visualizer.create_scatter_plot(
            sample_df, "Product", "Sales"
        )


def test_invalid_color_column(sample_df, visualizer):
    with pytest.raises(ValueError):
        visualizer.create_bar_chart(
            sample_df, "Product", "Sales", color="Unknown"
        )


def test_invalid_title(sample_df, visualizer):
    with pytest.raises(ValueError):
        visualizer.create_bar_chart(
            sample_df, "Product", "Sales", title=""
        )


def test_duplicate_column_names(visualizer):
    df = pd.DataFrame(
        [[1, 2]],
        columns=["Sales", "Sales"]
    )

    with pytest.raises(ValueError):
        visualizer.create_bar_chart(
            df, "Sales", "Sales"
        )


# --------------------------------------------------
# DATA INTEGRITY TEST
# --------------------------------------------------

def test_original_dataframe_not_modified(sample_df, visualizer):
    original = sample_df.copy(deep=True)

    visualizer.create_bar_chart(
        sample_df, "Product", "Sales"
    )

    pd.testing.assert_frame_equal(sample_df, original)
