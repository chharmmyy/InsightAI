
import json

import pandas as pd
import pytest

from ai_engine.request_router import RequestRouter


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


def test_route_analysis_request(sample_df):
    response = json.dumps({
        "intent": "analysis",
        "reason": "The user wants to identify the highest sales."
    })

    provider = MockProviderManager(response)
    router = RequestRouter(provider)

    result = router.route(
        "Which product had the highest sales?",
        sample_df
    )

    assert result["intent"] == "analysis"
    assert "highest sales" in result["reason"]
    assert provider.received_prompt is not None


def test_route_visualization_request(sample_df):
    response = json.dumps({
        "intent": "visualization",
        "reason": "The user wants a sales chart."
    })

    router = RequestRouter(MockProviderManager(response))

    result = router.route(
        "Show sales across regions in a bar chart.",
        sample_df
    )

    assert result["intent"] == "visualization"


def test_route_unsupported_request(sample_df):
    response = json.dumps({
        "intent": "unsupported",
        "reason": "The request requires unavailable external data."
    })

    router = RequestRouter(MockProviderManager(response))

    result = router.route(
        "Find tomorrow's stock market prices.",
        sample_df
    )

    assert result["intent"] == "unsupported"


def test_parse_response_with_markdown_fence():
    response = """```json
    {
        "intent": "analysis",
        "reason": "The user wants numerical results."
    }
    ```"""

    result = RequestRouter._parse_response(response)

    assert result["intent"] == "analysis"


def test_parse_response_invalid_json():
    with pytest.raises(ValueError, match="invalid JSON"):
        RequestRouter._parse_response("invalid JSON")


def test_parse_response_empty_response():
    with pytest.raises(ValueError, match="empty"):
        RequestRouter._parse_response("")


def test_parse_response_non_dictionary():
    with pytest.raises(ValueError, match="JSON object"):
        RequestRouter._parse_response('["analysis"]')


def test_parse_response_missing_keys():
    response = json.dumps({
        "intent": "analysis"
    })

    with pytest.raises(ValueError, match="exactly"):
        RequestRouter._parse_response(response)


def test_parse_response_extra_keys():
    response = json.dumps({
        "intent": "analysis",
        "reason": "Numerical analysis.",
        "extra": "unexpected"
    })

    with pytest.raises(ValueError, match="exactly"):
        RequestRouter._parse_response(response)


def test_parse_response_invalid_intent():
    response = json.dumps({
        "intent": "prediction",
        "reason": "The user wants a prediction."
    })

    with pytest.raises(ValueError, match="Unsupported routing intent"):
        RequestRouter._parse_response(response)


def test_parse_response_empty_intent():
    response = json.dumps({
        "intent": "",
        "reason": "Some reason."
    })

    with pytest.raises(ValueError, match="non-empty string"):
        RequestRouter._parse_response(response)


def test_parse_response_empty_reason():
    response = json.dumps({
        "intent": "analysis",
        "reason": ""
    })

    with pytest.raises(ValueError, match="non-empty string"):
        RequestRouter._parse_response(response)


def test_parse_response_normalizes_intent():
    response = json.dumps({
        "intent": " VISUALIZATION ",
        "reason": "The user requests a chart."
    })

    result = RequestRouter._parse_response(response)

    assert result["intent"] == "visualization"


def test_empty_question_raises_error(sample_df):
    router = RequestRouter(MockProviderManager("{}"))

    with pytest.raises(ValueError, match="Question cannot be empty"):
        router.route("", sample_df)


def test_whitespace_question_raises_error(sample_df):
    router = RequestRouter(MockProviderManager("{}"))

    with pytest.raises(ValueError, match="Question cannot be empty"):
        router.route("   ", sample_df)


def test_invalid_dataframe_raises_error():
    router = RequestRouter(MockProviderManager("{}"))

    with pytest.raises(TypeError, match="Pandas DataFrame"):
        router.route("Show sales", [1, 2, 3])


def test_empty_dataframe_raises_error():
    router = RequestRouter(MockProviderManager("{}"))

    with pytest.raises(ValueError, match="Dataset cannot be empty"):
        router.route("Show sales", pd.DataFrame())


def test_schema_contains_column_names(sample_df):
    schema = RequestRouter._get_dataset_schema(sample_df)

    column_names = [item["column"] for item in schema]

    assert column_names == [
        "Product",
        "Sales",
        "Quantity",
        "Region"
    ]


def test_prompt_contains_supported_intents(sample_df):
    schema = RequestRouter._get_dataset_schema(sample_df)

    prompt = RequestRouter._build_prompt(
        "Show sales",
        schema
    )

    assert "analysis" in prompt
    assert "visualization" in prompt
    assert "unsupported" in prompt


def test_prompt_contains_dataset_columns(sample_df):
    schema = RequestRouter._get_dataset_schema(sample_df)

    prompt = RequestRouter._build_prompt(
        "Compare sales",
        schema
    )

    assert "Product" in prompt
    assert "Sales" in prompt
    assert "Quantity" in prompt
    assert "Region" in prompt


def test_provider_receives_user_question(sample_df):
    response = json.dumps({
        "intent": "analysis",
        "reason": "The user wants a numerical result."
    })

    provider = MockProviderManager(response)
    router = RequestRouter(provider)

    router.route(
        "Calculate average sales",
        sample_df
    )

    assert "Calculate average sales" in provider.received_prompt
