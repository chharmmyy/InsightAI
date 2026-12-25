
import json

import pandas as pd
import pytest

from ai_engine.visualization_planner import VisualizationPlanner


class MockProviderManager:
    def __init__(self, response):
        self.response = response
        self.received_prompt = None

    def generate_text(self, prompt):
        self.received_prompt = prompt
        return self.response


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "Product": ["Laptop", "Phone", "Tablet"],
        "Sales": [50000, 30000, 20000],
        "Quantity": [5, 10, 8],
        "Region": ["West", "North", "South"]
    })


def test_create_bar_chart_plan(sample_df):
    response = json.dumps({
        "chart_type": "bar",
        "parameters": {
            "x": "Region",
            "y": "Sales",
            "title": "Sales by Region"
        }
    })

    provider = MockProviderManager(response)
    planner = VisualizationPlanner(provider)

    plan = planner.create_plan(
        "Compare sales across regions",
        sample_df
    )

    assert plan["chart_type"] == "bar"
    assert plan["parameters"]["x"] == "Region"
    assert plan["parameters"]["y"] == "Sales"
    assert provider.received_prompt is not None


def test_create_line_chart_plan(sample_df):
    response = json.dumps({
        "chart_type": "line",
        "parameters": {
            "x": "Quantity",
            "y": "Sales"
        }
    })

    planner = VisualizationPlanner(
        MockProviderManager(response)
    )

    plan = planner.create_plan(
        "Show the relationship over an ordered quantity scale",
        sample_df
    )

    assert plan["chart_type"] == "line"


def test_create_scatter_chart_plan(sample_df):
    response = json.dumps({
        "chart_type": "scatter",
        "parameters": {
            "x": "Quantity",
            "y": "Sales"
        }
    })

    planner = VisualizationPlanner(
        MockProviderManager(response)
    )

    plan = planner.create_plan(
        "Show the relationship between quantity and sales",
        sample_df
    )

    assert plan["chart_type"] == "scatter"


def test_create_histogram_plan(sample_df):
    response = json.dumps({
        "chart_type": "histogram",
        "parameters": {
            "column": "Sales",
            "bins": 10
        }
    })

    planner = VisualizationPlanner(
        MockProviderManager(response)
    )

    plan = planner.create_plan(
        "Show the distribution of sales",
        sample_df
    )

    assert plan["chart_type"] == "histogram"
    assert plan["parameters"]["bins"] == 10


def test_create_box_chart_plan(sample_df):
    response = json.dumps({
        "chart_type": "box",
        "parameters": {
            "column": "Sales",
            "x": "Region"
        }
    })

    planner = VisualizationPlanner(
        MockProviderManager(response)
    )

    plan = planner.create_plan(
        "Show sales variation across regions",
        sample_df
    )

    assert plan["chart_type"] == "box"


def test_create_pie_chart_plan(sample_df):
    response = json.dumps({
        "chart_type": "pie",
        "parameters": {
            "names": "Product",
            "values": "Sales"
        }
    })

    planner = VisualizationPlanner(
        MockProviderManager(response)
    )

    plan = planner.create_plan(
        "Show the sales share of each product",
        sample_df
    )

    assert plan["chart_type"] == "pie"


def test_parse_response_with_markdown_fence():
    response = """```json
    {
        "chart_type": "bar",
        "parameters": {
            "x": "Region",
            "y": "Sales"
        }
    }
    ```"""

    plan = VisualizationPlanner._parse_response(response)

    assert plan["chart_type"] == "bar"


def test_parse_response_invalid_json():
    with pytest.raises(ValueError, match="invalid JSON"):
        VisualizationPlanner._parse_response("not valid JSON")


def test_parse_response_non_dictionary():
    with pytest.raises(ValueError, match="JSON object"):
        VisualizationPlanner._parse_response('["bar"]')


def test_parse_response_missing_keys():
    response = json.dumps({
        "chart_type": "bar"
    })

    with pytest.raises(ValueError, match="exactly"):
        VisualizationPlanner._parse_response(response)


def test_parse_response_invalid_chart_type_value():
    response = json.dumps({
        "chart_type": "",
        "parameters": {}
    })

    with pytest.raises(ValueError, match="non-empty string"):
        VisualizationPlanner._parse_response(response)


def test_parse_response_invalid_parameters():
    response = json.dumps({
        "chart_type": "bar",
        "parameters": []
    })

    with pytest.raises(ValueError, match="JSON object"):
        VisualizationPlanner._parse_response(response)


def test_empty_question_raises_error(sample_df):
    planner = VisualizationPlanner(
        MockProviderManager("{}")
    )

    with pytest.raises(ValueError, match="Question cannot be empty"):
        planner.create_plan("", sample_df)


def test_invalid_dataframe_raises_error():
    planner = VisualizationPlanner(
        MockProviderManager("{}")
    )

    with pytest.raises(TypeError, match="Pandas DataFrame"):
        planner.create_plan("Show a chart", [1, 2, 3])


def test_empty_whitespace_question_raises_error(sample_df):
    planner = VisualizationPlanner(
        MockProviderManager("{}")
    )

    with pytest.raises(ValueError, match="Question cannot be empty"):
        planner.create_plan("   ", sample_df)


def test_schema_contains_column_names(sample_df):
    schema = VisualizationPlanner._get_dataset_schema(sample_df)

    column_names = [item["column"] for item in schema]

    assert column_names == [
        "Product",
        "Sales",
        "Quantity",
        "Region"
    ]


def test_prompt_contains_supported_chart_types(sample_df):
    schema = VisualizationPlanner._get_dataset_schema(sample_df)

    prompt = VisualizationPlanner._build_prompt(
        "Show sales",
        schema
    )

    for chart_type in [
        "bar",
        "line",
        "scatter",
        "histogram",
        "box",
        "pie"
    ]:
        assert chart_type in prompt


def test_prompt_contains_dataset_columns(sample_df):
    schema = VisualizationPlanner._get_dataset_schema(sample_df)

    prompt = VisualizationPlanner._build_prompt(
        "Compare sales",
        schema
    )

    assert "Product" in prompt
    assert "Sales" in prompt
    assert "Quantity" in prompt
    assert "Region" in prompt


def test_provider_receives_user_question(sample_df):
    response = json.dumps({
        "chart_type": "histogram",
        "parameters": {
            "column": "Sales"
        }
    })

    provider = MockProviderManager(response)
    planner = VisualizationPlanner(provider)

    planner.create_plan(
        "Show the distribution of sales",
        sample_df
    )

    assert "Show the distribution of sales" in provider.received_prompt


def test_chart_type_is_normalized():
    response = json.dumps({
        "chart_type": " BAR ",
        "parameters": {}
    })

    plan = VisualizationPlanner._parse_response(response)

    assert plan["chart_type"] == "bar"

