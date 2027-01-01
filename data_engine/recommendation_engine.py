
class RecommendationEngine:
    """
    Generates actionable, context-aware recommendations
    from discovered insights.

    Recommendations are rule-based and grounded in the
    evidence supplied by the Insight Discovery Engine.

    Reliability warnings are included when sample-size
    evidence is insufficient or unknown.
    """

    RECOMMENDATION_RULES = {
        "data_quality": {
            "action": (
                "Review the affected data columns and investigate "
                "the source of the data-quality issues."
            ),
            "reason": (
                "Data-quality problems can affect the reliability "
                "of analysis and business decisions."
            ),
            "benefit": (
                "Improved data consistency and more reliable analysis."
            ),
        },

        "anomaly": {
            "action": (
                "Investigate unusual observations and verify "
                "whether they represent genuine events or data errors."
            ),
            "reason": (
                "Unusual observations may represent important events "
                "or incorrect data entries."
            ),
            "benefit": (
                "Better understanding of unusual behaviour and "
                "potential data problems."
            ),
        },

        "performance": {
            "action": (
                "Compare category performance and investigate "
                "the factors behind the observed differences."
            ),
            "reason": (
                "Differences in category performance may reveal "
                "areas that need attention or improvement."
            ),
            "benefit": (
                "A clearer understanding of performance differences."
            ),
        },

        "trend": {
            "action": (
                "Review the observed trend over time and investigate "
                "the factors contributing to its direction."
            ),
            "reason": (
                "Changes over time may reveal important patterns "
                "that deserve further investigation."
            ),
            "benefit": (
                "Better understanding of changes and potential "
                "areas for improvement."
            ),
        },

        "relationship": {
            "action": (
                "Investigate the relationship between the identified "
                "variables and examine whether additional factors "
                "may influence the observed pattern."
            ),
            "reason": (
                "Relationships between variables may reveal useful "
                "patterns, but do not establish causation."
            ),
            "benefit": (
                "A better understanding of how variables are associated."
            ),
        },
    }

    def __init__(self):
        pass

    def _validate_insight(self, insight):
        """Validate the structure of an individual insight."""

        if not isinstance(insight, dict):
            raise TypeError("Each insight must be a dictionary.")

        required_fields = [
            "id",
            "type",
            "title",
            "evidence",
        ]

        missing_fields = [
            field for field in required_fields
            if field not in insight
        ]

        if missing_fields:
            raise ValueError(
                f"Insight is missing required fields: {missing_fields}"
            )

        if not isinstance(insight["evidence"], dict):
            raise TypeError(
                "Insight evidence must be a dictionary."
            )

    def _get_recommendation_rule(self, insight_type):
        """Retrieve the default rule for an insight category."""

        return self.RECOMMENDATION_RULES.get(
            str(insight_type).lower()
        )

    def _build_performance_recommendation(self, evidence):
        """Generate recommendations using performance evidence."""

        metric = evidence.get("metric_column", "the metric")
        category = evidence.get("category_column", "the categories")

        highest = evidence.get("highest_mean_category")
        lowest = evidence.get("lowest_mean_category")

        if highest is not None and lowest is not None:

            if str(metric).lower() == "sales":
                action = (
                    f"Investigate why {highest} generates higher "
                    f"average {metric} than {lowest}. Review pricing, "
                    "customer demand, and sales strategies."
                )

                benefit = (
                    f"Better understanding of sales differences "
                    f"between {highest} and {lowest}."
                )

            elif str(metric).lower() in (
                "quantity", "units", "units_sold"
            ):
                action = (
                    f"Examine demand and inventory levels for "
                    f"{highest} and {lowest}. Investigate why "
                    f"{lowest} has lower average {metric}."
                )

                benefit = (
                    "Improved understanding of product demand "
                    "and inventory requirements."
                )

            else:
                action = (
                    f"Investigate why {highest} has the highest "
                    f"average {metric}, while {lowest} has the lowest. "
                    f"Review the factors affecting {category}."
                )

                benefit = (
                    f"Better understanding of differences in {metric} "
                    f"across categories."
                )

            reason = (
                f"The evidence shows a difference in average "
                f"{metric} between {highest} and {lowest}."
            )

            return {
                "action": action,
                "reason": reason,
                "benefit": benefit,
            }

        return self.RECOMMENDATION_RULES["performance"]

    def _build_relationship_recommendation(self, evidence):
        """Generate recommendations based on relationship evidence."""

        pearson = evidence.get("pearson_correlation")
        spearman = evidence.get("spearman_correlation")

        if pearson is not None:

            direction = (
                "positive" if pearson > 0
                else "negative" if pearson < 0
                else "no linear"
            )

            action = (
                f"Investigate the {direction} relationship between "
                "the numerical variables. Examine whether business "
                "factors may explain the observed pattern."
            )

            reason = (
                f"The Pearson correlation is {pearson:.3f}. "
                "This describes the direction and strength of "
                "a linear relationship, not causation."
            )

            if spearman is not None:
                reason += (
                    f" The Spearman correlation is {spearman:.3f}."
                )

            return {
                "action": action,
                "reason": reason,
                "benefit": (
                    "A better understanding of how changes in "
                    "the variables are associated."
                ),
            }

        if "p_value" in evidence:

            p_value = evidence["p_value"]
            association = evidence.get("association_detected", False)

            if association:
                action = (
                    "Investigate the detected association between "
                    "the categorical variables. Examine the category "
                    "combinations contributing to the pattern."
                )
            else:
                action = (
                    "Collect more observations and reassess the "
                    "relationship between the categorical variables. "
                    "Avoid drawing conclusions from insufficient "
                    "statistical evidence."
                )

            return {
                "action": action,
                "reason": (
                    f"The association analysis produced a p-value "
                    f"of {p_value:.4f}. "
                    + (
                        "An association was detected."
                        if association
                        else "The available evidence does not establish "
                             "a statistically significant association."
                    )
                ),
                "benefit": (
                    "A more reliable understanding of the relationship "
                    "between the categorical variables."
                ),
            }

        return self.RECOMMENDATION_RULES["relationship"]

    def _build_contextual_recommendation(
        self,
        insight_type,
        evidence,
    ):
        """Select an evidence-aware recommendation."""

        if insight_type == "performance":
            return self._build_performance_recommendation(evidence)

        if insight_type == "relationship":
            return self._build_relationship_recommendation(evidence)

        return self.RECOMMENDATION_RULES[insight_type]

    def _assess_reliability(self, evidence):
        """
        Read sample-size reliability information from insight evidence.

        Missing reliability information is treated as not_provided
        to preserve compatibility with older insights.
        """

        assessment = evidence.get("sample_size_assessment")

        if not isinstance(assessment, dict):
            return {
                "status": "not_provided",
                "message": None,
            }

        status = str(
            assessment.get("status", "unknown")
        ).lower()

        if status == "sufficient":
            return {
                "status": "sufficient",
                "message": None,
            }

        if status == "insufficient":

            message = assessment.get("message")

            if not message:
                small_groups = assessment.get(
                    "small_sample_groups"
                )

                if isinstance(small_groups, dict) and small_groups:
                    group_details = ", ".join(
                        f"{group}: {count}"
                        for group, count in small_groups.items()
                    )

                    message = (
                        "The available sample size is insufficient. "
                        f"Small sample groups: {group_details}. "
                        "Collect more observations before making "
                        "business decisions based on this comparison."
                    )

                else:
                    message = (
                        "The available sample size is insufficient. "
                        "Collect more observations before making "
                        "business decisions based on this finding."
                    )

            return {
                "status": "insufficient",
                "message": message,
            }

        return {
            "status": "unknown",
            "message": (
                "The reliability of this finding could not be "
                "established. Validate the available evidence "
                "before making business decisions."
            ),
        }

    def _apply_reliability_adjustment(
        self,
        recommendation,
        reliability,
    ):
        """
        Adjust recommendation wording according to evidence reliability.

        Reliability warnings are included only once in the
        recommendation. The reason remains focused on the evidence.
        """

        status = reliability["status"]
        message = reliability["message"]

        if status in ("insufficient", "unknown") and message:

            recommendation["recommendation"] += (
                "\n\nReliability warning: " + message
            )

            recommendation["expected_benefit"] = (
                "Collect and validate additional evidence before "
                "making business decisions based on this finding."
            )

        return recommendation

    def _create_recommendation(self, insight):
        """Create a recommendation for one insight."""

        insight_type = str(insight["type"]).lower()

        rule = self._get_recommendation_rule(insight_type)

        if rule is None:
            return None

        evidence = insight["evidence"]

        contextual_rule = self._build_contextual_recommendation(
            insight_type,
            evidence,
        )

        recommendation = {
            "source_insight_id": insight["id"],
            "source_insight_title": insight["title"],
            "insight_type": insight_type,
            "priority": insight.get("priority", "Medium"),
            "priority_score": insight.get("priority_score", 0),

            "recommendation": contextual_rule["action"],
            "reason": contextual_rule["reason"],
            "expected_benefit": contextual_rule["benefit"],

            "supporting_evidence": evidence.copy(),
        }

        reliability = self._assess_reliability(evidence)

        recommendation["reliability_status"] = (
            reliability["status"]
        )

        recommendation["reliability_note"] = (
            reliability["message"]
        )

        recommendation = self._apply_reliability_adjustment(
            recommendation,
            reliability,
        )

        return recommendation

    def generate_recommendations(self, insights):
        """
        Generate recommendations from discovered insights.

        Accepts either discovered or prioritized insights.
        """

        if not isinstance(insights, list):
            raise TypeError("Insights must be provided as a list.")

        recommendations = []
        skipped_insights = []

        for insight in insights:

            self._validate_insight(insight)

            recommendation = self._create_recommendation(insight)

            if recommendation is None:
                skipped_insights.append({
                    "insight_id": insight["id"],
                    "reason": (
                        "No recommendation rule exists for this "
                        "insight category."
                    ),
                })
                continue

            recommendations.append(recommendation)

        recommendations.sort(
            key=lambda item: item["priority_score"],
            reverse=True,
        )

        for rank, recommendation in enumerate(
            recommendations,
            start=1,
        ):
            recommendation["rank"] = rank

        recommendation_summary = {
            "total_recommendations": len(recommendations),

            "by_type": {},

            "by_priority": {
                "Critical": 0,
                "High": 0,
                "Medium": 0,
                "Low": 0,
            },

            "by_reliability": {
                "sufficient": 0,
                "insufficient": 0,
                "unknown": 0,
                "not_provided": 0,
            },
        }

        for recommendation in recommendations:

            insight_type = recommendation["insight_type"]
            priority = recommendation["priority"]
            reliability_status = recommendation["reliability_status"]

            recommendation_summary["by_type"][insight_type] = (
                recommendation_summary["by_type"].get(
                    insight_type, 0
                ) + 1
            )

            if priority in recommendation_summary["by_priority"]:
                recommendation_summary["by_priority"][priority] += 1

            if reliability_status in recommendation_summary["by_reliability"]:
                recommendation_summary["by_reliability"][
                    reliability_status
                ] += 1

        return {
            "total_recommendations": len(recommendations),
            "recommendations": recommendations,
            "summary": recommendation_summary,
            "skipped_insights": skipped_insights,
        }
