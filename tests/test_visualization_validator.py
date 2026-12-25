
import pandas as pd
import pytest

from ai_engine.visualization_validator import (
    VisualizationPlanValidator
)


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
def validator():
    return VisualizationPlanValidator()


# --------------------------------------------------
# VALID PLAN TESTS
# --------------------------------------------------

@pytest.mark.parametrize("chart_type,parameters", [
    ("bar", {"x": "Region", "y": "Sales"}),
    ("line", {"x": "Month", "y": "Sales"}),
    ("scatter", {"x": "Sales", "y": "Quantity"}),
    ("histogram", {"column": "Sales"}),
    ("box", {"column": "Sales"}),
    ("pie", {"names": "Product", "values": "Sales"})
])
def test_valid_chart_plans(
    sample_df, validator, chart_type, parameters
):
    plan = {
        "chart_type": chart_type,
        "parameters": parameters
    }

    result = validator.validate(plan, sample_df)

    assert result["chart_type"] == chart_type
    assert result["parameters"] == parameters or (
        chart_type == "histogram"
        and result["parameters"]["bins"] == 20
    )


def test_chart_type_is_normalized(sample_df, validator):
    plan = {
        "chart_type": " BAR ",
        "parameters": {
            "x": "Region",
            "y": "Sales"
        }
    }

    result = validator.validate(plan, sample_df)

    assert result["chart_type"] == "bar"


def test_histogram_default_bins(sample_df, validator):
    plan = {
        "chart_type": "histogram",
        "parameters": {
            "column": "Sales"
        }
    }

    result = validator.validate(plan, sample_df)

    assert result["parameters"]["bins"] == 20


# --------------------------------------------------
# INVALID CHART TESTS
# --------------------------------------------------

def test_unsupported_chart_type(sample_df, validator):
    plan = {
        "chart_type": "heatmap",
        "parameters": {}
    }

    with pytest.raises(ValueError):
        validator.validate(plan, sample_df)


def test_non_string_chart_type(sample_df, validator):
    plan = {
        "chart_type": 123,
        "parameters": {}
    }

    with pytest.raises(ValueError):
        validator.validate(plan, sample_df)


def test_missing_parameters(sample_df, validator):
    plan = {
        "chart_type": "bar"
    }

    with pytest.raises(ValueError):
        validator.validate(plan, sample_df)


def test_non_dictionary_plan(sample_df, validator):
    with pytest.raises(TypeError):
        validator.validate([], sample_df)


def test_non_dictionary_parameters(sample_df, validator):
    plan = {
        "chart_type": "bar",
        "parameters": []
    }

    with pytest.raises(ValueError):
        validator.validate(plan, sample_df)


def test_unexpected_parameters(sample_df, validator):
    plan = {
        "chart_type": "bar",
        "parameters": {
            "x": "Region",
            "y": "Sales",
            "unknown": "value"
        }
    }

    with pytest.raises(ValueError):
        validator.validate(plan, sample_df)


# --------------------------------------------------
# COLUMN VALIDATION TESTS
# --------------------------------------------------

def test_missing_column(sample_df, validator):
    plan = {
        "chart_type": "bar",
        "parameters": {
            "x": "Unknown",
            "y": "Sales"
        }
    }

    with pytest.raises(ValueError):
        validator.validate(plan, sample_df)


def test_non_numeric_bar_y(sample_df, validator):
    plan = {
        "chart_type": "bar",
        "parameters": {
            "x": "Product",
            "y": "Region"
        }
    }

    with pytest.raises(TypeError):
        validator.validate(plan, sample_df)


def test_scatter_requires_numeric_x(sample_df, validator):
    plan = {
        "chart_type": "scatter",
        "parameters": {
            "x": "Product",
            "y": "Sales"
        }
    }

    with pytest.raises(TypeError):
        validator.validate(plan, sample_df)


def test_scatter_requires_numeric_y(sample_df, validator):
    plan = {
        "chart_type": "scatter",
        "parameters": {
            "x": "Sales",
            "y": "Region"
        }
    }

    with pytest.raises(TypeError):
        validator.validate(plan, sample_df)


def test_invalid_color_column(sample_df, validator):
    plan = {
        "chart_type": "bar",
        "parameters": {
            "x": "Region",
            "y": "Sales",
            "color": "Unknown"
        }
    }

    with pytest.raises(ValueError):
        validator.validate(plan, sample_df)


# --------------------------------------------------
# HISTOGRAM VALIDATION
# --------------------------------------------------

@pytest.mark.parametrize("bins", [0, -1, 2.5, True, "10"])
def test_invalid_histogram_bins(
    sample_df, validator, bins
):
    plan = {
        "chart_type": "histogram",
        "parameters": {
            "column": "Sales",
            "bins": bins
        }
    }

    with pytest.raises(ValueError):
        validator.validate(plan, sample_df)


# --------------------------------------------------
# PIE CHART VALIDATION
# --------------------------------------------------

def test_negative_pie_values(validator):
    df = pd.DataFrame({
        "Category": ["A", "B"],
        "Value": [100, -20]
    })

    plan = {
        "chart_type": "pie",
        "parameters": {
            "names": "Category",
            "values": "Value"
        }
    }

    with pytest.raises(ValueError):
        validator.validate(plan, df)


def test_zero_total_pie_values(validator):
    df = pd.DataFrame({
        "Category": ["A", "B"],
        "Value": [0, 0]
    })

    plan = {
        "chart_type": "pie",
        "parameters": {
            "names": "Category",
            "values": "Value"
        }
    }

    with pytest.raises(ValueError):
        validator.validate(plan, df)


# --------------------------------------------------
# DATAFRAME VALIDATION
# --------------------------------------------------

def test_empty_dataframe(validator):
    plan = {
        "chart_type": "bar",
        "parameters": {
            "x": "Region",
            "y": "Sales"
        }
    }

    with pytest.raises(ValueError):
        validator.validate(plan, pd.DataFrame())


def test_non_dataframe_input(validator):
    plan = {
        "chart_type": "bar",
        "parameters": {
            "x": "Region",
            "y": "Sales"
        }
    }

    with pytest.raises(TypeError):
        validator.validate(plan, [1, 2, 3])


def test_duplicate_dataframe_columns(validator):
    df = pd.DataFrame(
        [[1, 2]],
        columns=["Sales", "Sales"]
    )

    plan = {
        "chart_type": "bar",
        "parameters": {
            "x": "Sales",
            "y": "Sales"
        }
    }

    with pytest.raises(ValueError):
        validator.validate(plan, df)


# --------------------------------------------------
# OPTIONAL PARAMETER VALIDATION
# --------------------------------------------------

def test_invalid_title(sample_df, validator):
    plan = {
        "chart_type": "bar",
        "parameters": {
            "x": "Region",
            "y": "Sales",
            "title": ""
        }
    }

    with pytest.raises(ValueError):
        validator.validate(plan, sample_df)


def test_valid_color_and_title(sample_df, validator):
    plan = {
        "chart_type": "bar",
        "parameters": {
            "x": "Region",
            "y": "Sales",
            "color": "Product",
            "title": "Regional Sales"
        }
    }

    result = validator.validate(plan, sample_df)

    assert result["parameters"]["color"] == "Product"
    assert result["parameters"]["title"] == "Regional Sales"


# --------------------------------------------------
# ORIGINAL PLAN PRESERVATION
# --------------------------------------------------

def test_original_plan_not_modified(sample_df, validator):
    plan = {
        "chart_type": "histogram",
        "parameters": {
            "column": "Sales"
        }
    }

    original = {
        "chart_type": "histogram",
        "parameters": {
            "column": "Sales"
        }
    }

    validator.validate(plan, sample_df)

    assert plan == original
