
class InsightPrioritizer:
    """
    Assigns transparent priority scores to discovered insights.

    The score is a prioritization heuristic, not a statistical
    confidence score or a measurement of actual business impact.
    """

    SEVERITY_WEIGHTS = {
        "critical": 40,
        "high": 30,
        "medium": 20,
        "low": 10,
    }

    TYPE_WEIGHTS = {
        "data_quality": 20,
        "anomaly": 18,
        "performance": 15,
        "trend": 12,
        "relationship": 10,
    }

    def __init__(self):
        self.max_score = 100

    def _validate_insight(self, insight):
        if not isinstance(insight, dict):
            raise TypeError("Each insight must be a dictionary.")

        required_fields = [
            "id",
            "type",
            "title",
            "severity",
            "evidence",
            "limitations",
        ]

        missing = [
            field for field in required_fields
            if field not in insight
        ]

        if missing:
            raise ValueError(
                f"Insight is missing required fields: {missing}"
            )

        if not isinstance(insight["evidence"], dict):
            raise TypeError(
                "Insight evidence must be a dictionary."
            )

        if not isinstance(insight["limitations"], list):
            raise TypeError(
                "Insight limitations must be a list."
            )

    def _calculate_score(self, insight):
        severity = str(insight["severity"]).lower()
        insight_type = str(insight["type"]).lower()

        severity_score = self.SEVERITY_WEIGHTS.get(
            severity, 10
        )

        type_score = self.TYPE_WEIGHTS.get(
            insight_type, 5
        )

        evidence = insight["evidence"]

        # Evidence completeness is not statistical confidence.
        evidence_score = 0

        if evidence:
            evidence_score = min(
                len(evidence) * 3,
                15,
            )

        limitation_count = len(insight["limitations"])

        limitation_penalty = min(
            limitation_count * 3,
            15,
        )

        total_score = (
            severity_score
            + type_score
            + evidence_score
            - limitation_penalty
        )

        return max(
            0,
            min(total_score, self.max_score),
        )

    def _assign_priority(self, score):
        if score >= 70:
            return "Critical"

        elif score >= 55:
            return "High"

        elif score >= 35:
            return "Medium"

        return "Low"

    def _generate_reason(self, insight, score):
        severity = str(insight["severity"]).lower()

        insight_type = str(
            insight["type"]
        ).replace("_", " ")

        reasons = [
            f"Original severity: {severity}.",
            f"Insight category: {insight_type}.",
            f"Evidence fields: {len(insight['evidence'])}.",
            f"Documented limitations: {len(insight['limitations'])}.",
            f"Final priority score: {score}.",
        ]

        return " ".join(reasons)

    def prioritize_insights(self, insights):
        """
        Prioritize a list of discovered insights.

        Returns a dictionary containing ranked insights and summary.
        """

        if not isinstance(insights, list):
            raise TypeError(
                "Insights must be provided as a list."
            )

        prioritized = []

        for insight in insights:
            self._validate_insight(insight)

            score = self._calculate_score(insight)
            priority = self._assign_priority(score)

            result = insight.copy()

            result["priority_score"] = score
            result["priority"] = priority

            result["priority_reason"] = (
                self._generate_reason(insight, score)
            )

            prioritized.append(result)

        # Sort from highest to lowest priority score.
        prioritized.sort(
            key=lambda item: item["priority_score"],
            reverse=True,
        )

        priority_summary = {
            level: sum(
                1 for item in prioritized
                if item["priority"] == level
            )
            for level in [
                "Critical",
                "High",
                "Medium",
                "Low",
            ]
        }

        # Assign ranking positions.
        for rank, insight in enumerate(
            prioritized,
            start=1,
        ):
            insight["rank"] = rank

        return {
            "total_insights": len(prioritized),
            "insights": prioritized,
            "priority_summary": priority_summary,
        }
