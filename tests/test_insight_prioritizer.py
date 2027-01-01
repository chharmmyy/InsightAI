
import pytest

from data_engine.insight_prioritizer import InsightPrioritizer


@pytest.fixture
def sample_insights():
    return [
        {
            "id": "INSIGHT_001",
            "type": "data_quality",
            "title": "Missing values detected",
            "description": "Several missing values were found.",
            "severity": "high",
            "evidence": {
                "column": "Sales",
                "missing_count": 10,
                "missing_percentage": 20,
            },
            "limitations": ["Dataset is relatively small."],
        },
        {
            "id": "INSIGHT_002",
            "type": "relationship",
            "title": "Sales and Quantity relationship",
            "description": "A positive relationship was detected.",
            "severity": "low",
            "evidence": {
                "correlation": 0.7,
            },
            "limitations": [],
        },
        {
            "id": "INSIGHT_003",
            "type": "anomaly",
            "title": "Unusual sales value",
            "description": "An unusual sales value was detected.",
            "severity": "critical",
            "evidence": {
                "column": "Sales",
                "anomaly_count": 2,
                "method": "Z-score",
                "threshold": 3,
            },
            "limitations": [],
        },
    ]


def test_prioritize_insights_returns_report(sample_insights):
    engine = InsightPrioritizer()
    report = engine.prioritize_insights(sample_insights)

    assert isinstance(report, dict)
    assert "total_insights" in report
    assert "insights" in report
    assert "priority_summary" in report
    assert report["total_insights"] == 3


def test_priority_scores_are_assigned(sample_insights):
    engine = InsightPrioritizer()
    report = engine.prioritize_insights(sample_insights)

    for insight in report["insights"]:
        assert isinstance(insight["priority_score"], int)
        assert 0 <= insight["priority_score"] <= 100


def test_priorities_are_assigned_correctly(sample_insights):
    engine = InsightPrioritizer()
    report = engine.prioritize_insights(sample_insights)

    priorities = {
        insight["id"]: insight["priority"]
        for insight in report["insights"]
    }

    assert priorities["INSIGHT_003"] == "Critical"
    assert priorities["INSIGHT_001"] == "High"
    assert priorities["INSIGHT_002"] == "Low"


def test_insights_are_sorted_by_score(sample_insights):
    engine = InsightPrioritizer()
    report = engine.prioritize_insights(sample_insights)

    scores = [
        insight["priority_score"]
        for insight in report["insights"]
    ]

    assert scores == sorted(scores, reverse=True)


def test_ranks_are_assigned(sample_insights):
    engine = InsightPrioritizer()
    report = engine.prioritize_insights(sample_insights)

    ranks = [
        insight["rank"]
        for insight in report["insights"]
    ]

    assert ranks == [1, 2, 3]


def test_priority_reasons_are_generated(sample_insights):
    engine = InsightPrioritizer()
    report = engine.prioritize_insights(sample_insights)

    for insight in report["insights"]:
        assert isinstance(insight["priority_reason"], str)
        assert len(insight["priority_reason"]) > 0


def test_priority_summary_is_correct(sample_insights):
    engine = InsightPrioritizer()
    report = engine.prioritize_insights(sample_insights)

    summary = report["priority_summary"]

    assert summary["Critical"] == 1
    assert summary["High"] == 1
    assert summary["Low"] == 1
    assert summary["Medium"] == 0


def test_empty_insight_list_returns_empty_report():
    engine = InsightPrioritizer()
    report = engine.prioritize_insights([])

    assert report["total_insights"] == 0
    assert report["insights"] == []
    assert report["priority_summary"] == {
        "Critical": 0,
        "High": 0,
        "Medium": 0,
        "Low": 0,
    }


def test_invalid_input_type_is_rejected():
    engine = InsightPrioritizer()

    with pytest.raises(TypeError):
        engine.prioritize_insights("invalid input")


def test_invalid_insight_structure_is_rejected():
    engine = InsightPrioritizer()

    with pytest.raises(ValueError):
        engine.prioritize_insights([
            {"id": "INSIGHT_001"}
        ])


def test_invalid_evidence_type_is_rejected():
    engine = InsightPrioritizer()

    insight = {
        "id": "INSIGHT_001",
        "type": "trend",
        "title": "Sales trend",
        "severity": "medium",
        "evidence": "not a dictionary",
        "limitations": [],
    }

    with pytest.raises(TypeError):
        engine.prioritize_insights([insight])


def test_original_insights_are_not_modified(sample_insights):
    engine = InsightPrioritizer()

    original_keys = set(sample_insights[0].keys())

    engine.prioritize_insights(sample_insights)

    assert set(sample_insights[0].keys()) == original_keys
