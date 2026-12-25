
import json

import pandas as pd
import pytest

from ai_engine.analysis_planner import AnalysisPlanner


class FakeProviderManager:
    def __init__(self, response):
        self.response = response
        self.received_prompt = None

    def generate_text(self, prompt):
        self.received_prompt = prompt
        return self.response


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "Product": ["Laptop", "Phone", "Tablet"],
        "Sales": [50000, 30000, 20000],
        "Region": ["North", "South", "West"],
        "Quantity": [5, 10, 8]
    })


def test_create_plan_returns_structured_plan(sample_dataframe):

    response = json.dumps({
        "operation": "top_bottom_records",
        "parameters": {
            "column": "Sales",
            "n": 5,
            "largest": True
        }
    })

    fake_provider = FakeProviderManager(response)
    planner = AnalysisPlanner(fake_provider)

    result = planner.create_plan(
        "Show the top five products by sales",
        sample_dataframe
    )

    assert result["operation"] == "top_bottom_records"
    assert result["parameters"]["column"] == "Sales"
    assert result["parameters"]["n"] == 5
    assert result["parameters"]["largest"] is True


def test_prompt_contains_question_and_dataset_columns(sample_dataframe):

    fake_provider = FakeProviderManager(
        '{"operation": "descriptive_statistics", "parameters": {}}'
    )

    planner = AnalysisPlanner(fake_provider)

    planner.create_plan("Calculate sales statistics", sample_dataframe)

    prompt = fake_provider.received_prompt

    assert "Calculate sales statistics" in prompt
    assert "Product" in prompt
    assert "Sales" in prompt
    assert "Region" in prompt
    assert "Quantity" in prompt


def test_parse_response_handles_markdown_code_fence():

    response = """```json
    {
        "operation": "sort_data",
        "parameters": {
            "column": "Sales",
            "ascending": false
        }
    }
    ```"""

    result = AnalysisPlanner._parse_response(response)

    assert result["operation"] == "sort_data"
    assert result["parameters"]["ascending"] is False


@pytest.mark.parametrize(
    "response",
    [
        "",
        "This is not JSON",
        '{"operation": "sort_data"',
        '["sort_data", {}]',
        '{"operation": "sort_data", "parameters": {}} extra'
    ]
)
def test_invalid_responses_are_rejected(response):

    with pytest.raises(ValueError):
        AnalysisPlanner._parse_response(response)


@pytest.mark.parametrize(
    "response",
    [
        '{"operation": "", "parameters": {}}',
        '{"operation": 123, "parameters": {}}',
        '{"operation": "sort_data", "parameters": []}',
        '{"operation": "sort_data"}',
        '{"operation": "sort_data", "parameters": {}, "extra": true}'
    ]
)
def test_invalid_plan_structures_are_rejected(response):

    with pytest.raises(ValueError):
        AnalysisPlanner._parse_response(response)


def test_empty_question_is_rejected(sample_dataframe):

    planner = AnalysisPlanner(FakeProviderManager("{}"))

    with pytest.raises(ValueError, match="Question cannot be empty"):
        planner.create_plan("   ", sample_dataframe)


def test_non_dataframe_input_is_rejected():

    planner = AnalysisPlanner(FakeProviderManager("{}"))

    with pytest.raises(TypeError, match="Pandas DataFrame"):
        planner.create_plan("Show total sales", ["not", "a", "dataframe"])


def test_unsupported_operation_can_be_returned(sample_dataframe):

    response = json.dumps({
        "operation": "unsupported",
        "parameters": {
            "reason": "The requested analysis is not supported."
        }
    })

    planner = AnalysisPlanner(FakeProviderManager(response))

    result = planner.create_plan(
        "Predict next year's sales",
        sample_dataframe
    )

    assert result["operation"] == "unsupported"
    assert "reason" in result["parameters"]
