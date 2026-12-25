
import pandas as pd
import pytest

from data_engine.visualization_preparer import (
    VisualizationDataPreparer
)


@pytest.fixture
def preparer():
    return VisualizationDataPreparer()


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "Product": ["Laptop", "Phone", "Laptop", "Phone", "Tablet"],
        "Region": ["West", "West", "North", "South", "East"],
        "Sales": [30000, 25000, 20000, 20000, 15000],
        "Quantity": [2, 3, 1, 4, 2]
    })


def test_bar_chart_aggregation(preparer, sample_data):
    result = preparer.prepare(
        sample_data,
        "bar",
        {"x": "Region", "y": "Sales"}
    )

    west_sales = result.loc[
        result["Region"] == "West", "Sales"
    ].iloc[0]

    assert west_sales == 55000
    assert len(result) == 4


def test_line_chart_aggregation(preparer, sample_data):
    result = preparer.prepare(
        sample_data,
        "line",
        {"x": "Region", "y": "Sales"}
    )

    assert len(result) == 4


def test_color_grouping(preparer, sample_data):
    result = preparer.prepare(
        sample_data,
        "bar",
        {
            "x": "Region",
            "y": "Sales",
            "color": "Product"
        }
    )

    assert len(result) == 5


def test_pie_chart_aggregation(preparer, sample_data):
    result = preparer.prepare(
        sample_data,
        "pie",
        {"names": "Product", "values": "Sales"}
    )

    laptop_sales = result.loc[
        result["Product"] == "Laptop", "Sales"
    ].iloc[0]

    assert laptop_sales == 50000
    assert len(result) == 3


def test_scatter_preserves_original_rows(preparer, sample_data):
    result = preparer.prepare(
        sample_data,
        "scatter",
        {"x": "Quantity", "y": "Sales"}
    )

    assert len(result) == len(sample_data)


def test_histogram_preserves_original_rows(preparer, sample_data):
    result = preparer.prepare(
        sample_data,
        "histogram",
        {"column": "Sales"}
    )

    assert len(result) == len(sample_data)


def test_original_dataframe_is_unchanged(preparer, sample_data):
    original = sample_data.copy(deep=True)

    preparer.prepare(
        sample_data,
        "bar",
        {"x": "Region", "y": "Sales"}
    )

    pd.testing.assert_frame_equal(sample_data, original)


def test_invalid_aggregation(preparer, sample_data):
    with pytest.raises(ValueError):
        preparer.prepare(
            sample_data,
            "bar",
            {"x": "Region", "y": "Sales"},
            aggregation="invalid"
        )


def test_invalid_chart_type(preparer, sample_data):
    with pytest.raises(ValueError):
        preparer.prepare(
            sample_data,
            "unknown",
            {}
        )


def test_missing_column(preparer, sample_data):
    with pytest.raises(ValueError):
        preparer.prepare(
            sample_data,
            "bar",
            {"x": "Unknown", "y": "Sales"}
        )


def test_non_numeric_y_column(preparer, sample_data):
    with pytest.raises(TypeError):
        preparer.prepare(
            sample_data,
            "bar",
            {"x": "Region", "y": "Product"}
        )
