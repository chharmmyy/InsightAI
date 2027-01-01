import pytest

from ai_engine.insight_explainer import InsightExplainer


class FakeProvider:
    """Mock AI provider for testing."""

    def __init__(self, response="AI explanation generated."):
        self.response = response
        self.received_prompt = None

    def generate_text(self, prompt):
        self.received_prompt = prompt
        return self.response


@pytest.fixture
def sample_insights():
    return [
        {
            "id": "INS-001",
            "type": "performance",
            "title": "Sales vary by region",
            "description": "Sales performance differs across regions.",
            "evidence": {
                "highest_region": "West",
                "highest_mean": 340.0,
                "lowest_region": "North",
                "lowest_mean": 105.0,
            },
            "severity": "high",
            "limitations": [
                "The dataset contains a limited number of observations."
            ],
        }
    ]


@pytest.fixture
def sample_recommendations():
    return [
        {
            "source_insight_id": "INS-001",
            "recommendation": "Investigate regional sales differences.",
            "reason": "Sales performance varies across regions.",
            "expected_benefit": "Better understanding of regional performance.",
        }
    ]


def test_explainer_initialization():
    explainer = InsightExplainer(
        provider_manager=FakeProvider()
    )

    assert explainer.provider_manager is not None


def test_explain_insights_success(
    sample_insights,
    sample_recommendations,
):
    provider = FakeProvider("Sales differ across regions.")

    explainer = InsightExplainer(provider)

    result = explainer.explain_insights(
        sample_insights,
        sample_recommendations,
    )

    assert result == "Sales differ across regions."
    assert provider.received_prompt is not None


def test_explanation_prompt_contains_insight_data(
    sample_insights,
    sample_recommendations,
):
    provider = FakeProvider()

    explainer = InsightExplainer(provider)

    explainer.explain_insights(
        sample_insights,
        sample_recommendations,
    )

    assert "INS-001" in provider.received_prompt
    assert "West" in provider.received_prompt
    assert "340.0" in provider.received_prompt


def test_explanation_prompt_contains_recommendation(
    sample_insights,
    sample_recommendations,
):
    provider = FakeProvider()

    explainer = InsightExplainer(provider)

    explainer.explain_insights(
        sample_insights,
        sample_recommendations,
    )

    assert (
        "Investigate regional sales differences."
        in provider.received_prompt
    )


def test_empty_insights():
    explainer = InsightExplainer(FakeProvider())

    result = explainer.explain_insights([])

    assert result == "No insights are available to explain."


def test_insights_must_be_list():
    explainer = InsightExplainer(FakeProvider())

    with pytest.raises(TypeError):
        explainer.explain_insights("invalid input")


def test_recommendations_must_be_list(
    sample_insights,
):
    explainer = InsightExplainer(FakeProvider())

    with pytest.raises(TypeError):
        explainer.explain_insights(
            sample_insights,
            "invalid recommendations",
        )


def test_insight_must_be_dictionary():
    explainer = InsightExplainer(FakeProvider())

    with pytest.raises(TypeError):
        explainer.explain_insights(["invalid insight"])


def test_missing_insight_field():
    explainer = InsightExplainer(FakeProvider())

    incomplete_insight = {
        "id": "INS-001",
        "type": "performance",
    }

    with pytest.raises(ValueError):
        explainer.explain_insights([incomplete_insight])


def test_evidence_must_be_dictionary(
    sample_insights,
):
    explainer = InsightExplainer(FakeProvider())

    sample_insights[0]["evidence"] = "invalid"

    with pytest.raises(TypeError):
        explainer.explain_insights(sample_insights)


def test_limitations_must_be_list(
    sample_insights,
):
    explainer = InsightExplainer(FakeProvider())

    sample_insights[0]["limitations"] = "invalid"

    with pytest.raises(TypeError):
        explainer.explain_insights(sample_insights)


def test_recommendation_must_be_dictionary(
    sample_insights,
):
    explainer = InsightExplainer(FakeProvider())

    with pytest.raises(TypeError):
        explainer.explain_insights(
            sample_insights,
            ["invalid recommendation"],
        )


def test_empty_ai_response(
    sample_insights,
):
    provider = FakeProvider("   ")

    explainer = InsightExplainer(provider)

    with pytest.raises(ValueError):
        explainer.explain_insights(sample_insights)


def test_ai_provider_must_return_string(
    sample_insights,
):
    provider = FakeProvider()
    provider.response = None

    explainer = InsightExplainer(provider)

    with pytest.raises(TypeError):
        explainer.explain_insights(sample_insights)