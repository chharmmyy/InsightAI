
import pytest

from data_engine.recommendation_engine import RecommendationEngine


@pytest.fixture
def sample_insights():
    return [
        {
            "id": "INSIGHT_001",
            "type": "data_quality",
            "title": "Missing values detected",
            "description": "Missing values were found in Sales.",
            "severity": "high",
            "evidence": {
                "column": "Sales",
                "missing_count": 10,
                "missing_percentage": 20,
            },
            "limitations": [],
            "priority": "High",
            "priority_score": 65,
        },
        {
            "id": "INSIGHT_002",
            "type": "anomaly",
            "title": "Unusual sales value",
            "description": "An unusual sales value was detected.",
            "severity": "critical",
            "evidence": {
                "column": "Sales",
                "anomaly_count": 2,
                "method": "Z-score",
            },
            "limitations": [],
            "priority": "Critical",
            "priority_score": 70,
        },
        {
            "id": "INSIGHT_003",
            "type": "relationship",
            "title": "Sales and Quantity relationship",
            "description": "A positive relationship was detected.",
            "severity": "medium",
            "evidence": {
                "column_1": "Sales",
                "column_2": "Quantity",
                "correlation": 0.85,
            },
            "limitations": [],
            "priority": "Medium",
            "priority_score": 45,
        },
    ]


def test_generate_recommendations_returns_report(sample_insights):
    engine = RecommendationEngine()
    report = engine.generate_recommendations(sample_insights)

    assert isinstance(report, dict)
    assert report["total_recommendations"] == 3
    assert "recommendations" in report
    assert "summary" in report
    assert "skipped_insights" in report


def test_recommendations_are_generated_for_supported_types(
    sample_insights,
):
    engine = RecommendationEngine()
    report = engine.generate_recommendations(sample_insights)

    types = {
        item["insight_type"]
        for item in report["recommendations"]
    }

    assert "data_quality" in types
    assert "anomaly" in types
    assert "relationship" in types


def test_recommendations_contain_required_fields(sample_insights):
    engine = RecommendationEngine()
    report = engine.generate_recommendations(sample_insights)

    required_fields = [
        "source_insight_id",
        "source_insight_title",
        "insight_type",
        "priority",
        "priority_score",
        "recommendation",
        "reason",
        "expected_benefit",
        "supporting_evidence",
        "rank",
    ]

    for item in report["recommendations"]:
        for field in required_fields:
            assert field in item


def test_recommendations_are_sorted_by_priority_score(
    sample_insights,
):
    engine = RecommendationEngine()
    report = engine.generate_recommendations(sample_insights)

    scores = [
        item["priority_score"]
        for item in report["recommendations"]
    ]

    assert scores == sorted(scores, reverse=True)


def test_recommendation_ranks_are_assigned(sample_insights):
    engine = RecommendationEngine()
    report = engine.generate_recommendations(sample_insights)

    ranks = [
        item["rank"]
        for item in report["recommendations"]
    ]

    assert ranks == [1, 2, 3]


def test_recommendations_are_linked_to_source_insights(
    sample_insights,
):
    engine = RecommendationEngine()
    report = engine.generate_recommendations(sample_insights)

    source_ids = {
        insight["id"] for insight in sample_insights
    }

    for item in report["recommendations"]:
        assert item["source_insight_id"] in source_ids


def test_priority_information_is_preserved(sample_insights):
    engine = RecommendationEngine()
    report = engine.generate_recommendations(sample_insights)

    anomaly = next(
        item for item in report["recommendations"]
        if item["source_insight_id"] == "INSIGHT_002"
    )

    assert anomaly["priority"] == "Critical"
    assert anomaly["priority_score"] == 70


def test_recommendation_summary_is_correct(sample_insights):
    engine = RecommendationEngine()
    report = engine.generate_recommendations(sample_insights)

    summary = report["summary"]

    assert summary["total_recommendations"] == 3
    assert summary["by_type"]["data_quality"] == 1
    assert summary["by_type"]["anomaly"] == 1
    assert summary["by_type"]["relationship"] == 1
    assert summary["by_priority"]["Critical"] == 1
    assert summary["by_priority"]["High"] == 1
    assert summary["by_priority"]["Medium"] == 1


def test_unsupported_insight_type_is_skipped():
    engine = RecommendationEngine()

    insights = [
        {
            "id": "INSIGHT_004",
            "type": "unknown_type",
            "title": "Unknown insight",
            "evidence": {},
        }
    ]

    report = engine.generate_recommendations(insights)

    assert report["total_recommendations"] == 0
    assert len(report["skipped_insights"]) == 1
    assert report["skipped_insights"][0]["insight_id"] == "INSIGHT_004"


def test_empty_insight_list_returns_empty_report():
    engine = RecommendationEngine()
    report = engine.generate_recommendations([])

    assert report["total_recommendations"] == 0
    assert report["recommendations"] == []
    assert report["skipped_insights"] == []


def test_invalid_input_type_is_rejected():
    engine = RecommendationEngine()

    with pytest.raises(TypeError):
        engine.generate_recommendations("invalid input")


def test_missing_required_fields_are_rejected():
    engine = RecommendationEngine()

    with pytest.raises(ValueError):
        engine.generate_recommendations([
            {"id": "INSIGHT_001"}
        ])


def test_invalid_evidence_type_is_rejected():
    engine = RecommendationEngine()

    insight = {
        "id": "INSIGHT_001",
        "type": "trend",
        "title": "Sales trend",
        "evidence": "invalid evidence",
    }

    with pytest.raises(TypeError):
        engine.generate_recommendations([insight])


def test_original_insights_are_not_modified(sample_insights):
    engine = RecommendationEngine()

    original_keys = set(sample_insights[0].keys())

    engine.generate_recommendations(sample_insights)

    assert set(sample_insights[0].keys()) == original_keys
