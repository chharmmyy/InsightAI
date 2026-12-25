
import json

import numpy as np
import pandas as pd
import pytest

from ai_engine.result_explainer import ResultExplainer


class MockProviderManager:
    """Simulates the AI provider without making API calls."""

    def __init__(self, response="The North region generated the highest sales."):
        self.response = response
        self.received_prompt = None

    def generate_text(self, prompt):
        self.received_prompt = prompt
        return self.response


@pytest.fixture
def mock_provider():
    return MockProviderManager()


@pytest.fixture
def explainer(mock_provider):
    return ResultExplainer(provider_manager=mock_provider)


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "Region": ["North", "South", "West"],
        "sum_Sales": [65000, 30000, 20000],
    })


# 1. Test successful explanation
def test_successful_explanation(explainer):
    result = explainer.explain(
        "Which region generated the highest sales?",
        {"North": 65000, "South": 30000},
    )

    assert isinstance(result, str)
    assert "North" in result


# 2. Test that the original question reaches the AI prompt
def test_question_is_included_in_prompt(
    explainer, mock_provider
):
    question = "Which region generated the highest sales?"

    explainer.explain(question, {"North": 65000})

    assert question in mock_provider.received_prompt


# 3. Test that analysis results reach the AI prompt
def test_analysis_result_is_included_in_prompt(
    explainer, mock_provider
):
    result = {"North": 65000, "South": 30000}

    explainer.explain("Explain sales", result)

    assert "65000" in mock_provider.received_prompt
    assert "30000" in mock_provider.received_prompt


# 4. Test DataFrame serialization
def test_dataframe_serialization(
    explainer, sample_dataframe
):
    serialized = explainer._serialize_result(sample_dataframe)
    data = json.loads(serialized)

    assert data["columns"] == ["Region", "sum_Sales"]
    assert len(data["records"]) == 3
    assert data["records"][0]["Region"] == "North"


# 5. Test Series serialization
def test_series_serialization(explainer):
    series = pd.Series(
        [100, 200, 300],
        name="Sales",
    )

    serialized = explainer._serialize_result(series)
    data = json.loads(serialized)

    assert data["name"] == "Sales"
    assert data["values"] == {
        "0": 100,
        "1": 200,
        "2": 300,
    }


# 6. Test NumPy and Pandas values
def test_numpy_and_pandas_values_are_serialized(explainer):
    result = {
        "mean": np.float64(250.5),
        "count": np.int64(10),
        "missing": np.nan,
    }

    serialized = explainer._serialize_result(result)
    data = json.loads(serialized)

    assert data["mean"] == 250.5
    assert data["count"] == 10
    assert data["missing"] is None


# 7. Test empty question
def test_empty_question_is_rejected(explainer):
    with pytest.raises(
        ValueError,
        match="Question cannot be empty",
    ):
        explainer.explain("", {"Sales": 100})


# 8. Test whitespace-only question
def test_whitespace_question_is_rejected(explainer):
    with pytest.raises(
        ValueError,
        match="Question cannot be empty",
    ):
        explainer.explain("   ", {"Sales": 100})


# 9. Test non-string question
def test_non_string_question_is_rejected(explainer):
    with pytest.raises(
        TypeError,
        match="Question must be a string",
    ):
        explainer.explain(123, {"Sales": 100})


# 10. Test missing analysis result
def test_missing_analysis_result_is_rejected(explainer):
    with pytest.raises(
        ValueError,
        match="Analysis result cannot be None",
    ):
        explainer.explain("Explain sales", None)


# 11. Test empty AI response
def test_empty_ai_response_is_rejected():
    provider = MockProviderManager(response="   ")
    explainer = ResultExplainer(provider_manager=provider)

    with pytest.raises(
        ValueError,
        match="empty explanation",
    ):
        explainer.explain("Explain sales", {"Sales": 100})


# 12. Test non-string AI response
def test_non_string_ai_response_is_rejected():
    provider = MockProviderManager(response={"answer": "Sales increased"})
    explainer = ResultExplainer(provider_manager=provider)

    with pytest.raises(
        TypeError,
        match="must return a string",
    ):
        explainer.explain("Explain sales", {"Sales": 100})


# 13. Test provider errors are propagated
def test_provider_error_is_propagated():
    class FailingProvider:
        def generate_text(self, prompt):
            raise RuntimeError("Provider unavailable")

    explainer = ResultExplainer(
        provider_manager=FailingProvider()
    )

    with pytest.raises(
        RuntimeError,
        match="Provider unavailable",
    ):
        explainer.explain("Explain sales", {"Sales": 100})


# 14. Test AI prompt contains important instructions
def test_prompt_contains_explanation_rules(
    explainer, mock_provider
):
    explainer.explain(
        "Explain sales",
        {"Sales": 100},
    )

    prompt = mock_provider.received_prompt

    assert "Never invent numbers" in prompt
    assert "Do not perform new calculations" in prompt
    assert "correlation from causation" in prompt
    assert "Direct answer" in prompt
