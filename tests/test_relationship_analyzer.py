
import numpy as np
import pandas as pd
import pytest

from data_engine.relationship_analyzer import (
    analyze_categorical_numeric,
)


# --------------------------------------------------
# Basic functionality
# --------------------------------------------------

def test_analyzes_categories_correctly():
    df = pd.DataFrame({
        "Region": ["West", "North", "South", "East", "West"],
        "Sales": [50000, 30000, 20000, 15000, 5000],
    })

    result = analyze_categorical_numeric(
        df, "Region", "Sales"
    )

    assert result["category_count"] == 4
    assert result["total_observations"] == 5

    assert result["groups"]["West"]["count"] == 2
    assert result["groups"]["West"]["mean"] == 27500
    assert result["groups"]["West"]["median"] == 27500

    assert result["highest_mean_category"] == "North"
    assert result["lowest_mean_category"] == "East"
    assert result["mean_difference"] == 15000


def test_group_statistics_are_correct():
    df = pd.DataFrame({
        "Department": ["IT", "IT", "HR", "HR"],
        "Salary": [40000, 60000, 30000, 50000],
    })

    result = analyze_categorical_numeric(
        df, "Department", "Salary"
    )

    assert result["groups"]["IT"] == {
        "count": 2,
        "mean": 50000.0,
        "median": 50000.0,
        "min": 40000.0,
        "max": 60000.0,
    }

    assert result["groups"]["HR"]["mean"] == 40000


def test_handles_single_category():
    df = pd.DataFrame({
        "Region": ["West", "West", "West"],
        "Sales": [100, 200, 300],
    })

    result = analyze_categorical_numeric(
        df, "Region", "Sales"
    )

    assert result["category_count"] == 1
    assert result["highest_mean_category"] == "West"
    assert result["lowest_mean_category"] == "West"
    assert result["mean_difference"] == 0


def test_handles_equal_category_means():
    df = pd.DataFrame({
        "Region": ["West", "West", "East", "East"],
        "Sales": [100, 200, 100, 200],
    })

    result = analyze_categorical_numeric(
        df, "Region", "Sales"
    )

    assert result["groups"]["West"]["mean"] == 150
    assert result["groups"]["East"]["mean"] == 150
    assert result["mean_difference"] == 0


# --------------------------------------------------
# Missing and invalid values
# --------------------------------------------------

def test_ignores_missing_categories():
    df = pd.DataFrame({
        "Region": ["West", None, "East"],
        "Sales": [100, 200, 300],
    })

    result = analyze_categorical_numeric(
        df, "Region", "Sales"
    )

    assert result["total_observations"] == 2
    assert result["excluded_observations"] == 1


def test_ignores_missing_metrics():
    df = pd.DataFrame({
        "Region": ["West", "West", "East"],
        "Sales": [100, np.nan, 300],
    })

    result = analyze_categorical_numeric(
        df, "Region", "Sales"
    )

    assert result["groups"]["West"]["count"] == 1
    assert result["groups"]["West"]["mean"] == 100
    assert result["excluded_observations"] == 1


def test_ignores_infinite_metrics():
    df = pd.DataFrame({
        "Region": ["West", "East", "South"],
        "Sales": [100, np.inf, 300],
    })

    result = analyze_categorical_numeric(
        df, "Region", "Sales"
    )

    assert result["total_observations"] == 2
    assert result["excluded_observations"] == 1
    assert "East" not in result["groups"]


def test_returns_warning_when_no_valid_observations():
    df = pd.DataFrame({
        "Region": [None, None],
        "Sales": [100, 200],
    })

    result = analyze_categorical_numeric(
        df, "Region", "Sales"
    )

    assert result["groups"] == {}
    assert result["total_observations"] == 0
    assert result["warning"] is not None


def test_handles_nullable_integer_metrics():
    df = pd.DataFrame({
        "Region": ["West", "East", "West"],
        "Sales": pd.Series([100, None, 300], dtype="Int64"),
    })

    result = analyze_categorical_numeric(
        df, "Region", "Sales"
    )

    assert result["groups"]["West"]["mean"] == 200
    assert result["total_observations"] == 2


# --------------------------------------------------
# Input validation
# --------------------------------------------------

def test_rejects_non_dataframe():
    with pytest.raises(TypeError):
        analyze_categorical_numeric(
            [1, 2, 3], "Region", "Sales"
        )


def test_rejects_empty_dataframe():
    df = pd.DataFrame()

    with pytest.raises(ValueError):
        analyze_categorical_numeric(
            df, "Region", "Sales"
        )


def test_rejects_duplicate_column_names():
    df = pd.DataFrame(
        [[100, 200]],
        columns=["Sales", "Sales"],
    )

    with pytest.raises(ValueError):
        analyze_categorical_numeric(
            df, "Sales", "Sales"
        )


def test_rejects_missing_category_column():
    df = pd.DataFrame({
        "Sales": [100, 200]
    })

    with pytest.raises(ValueError):
        analyze_categorical_numeric(
            df, "Region", "Sales"
        )


def test_rejects_missing_metric_column():
    df = pd.DataFrame({
        "Region": ["West", "East"]
    })

    with pytest.raises(ValueError):
        analyze_categorical_numeric(
            df, "Region", "Sales"
        )


def test_rejects_numeric_category_column():
    df = pd.DataFrame({
        "Region": [1, 2, 3],
        "Sales": [100, 200, 300],
    })

    with pytest.raises(ValueError):
        analyze_categorical_numeric(
            df, "Region", "Sales"
        )


def test_rejects_boolean_metric():
    df = pd.DataFrame({
        "Region": ["West", "East"],
        "Sales": [True, False],
    })

    with pytest.raises(ValueError):
        analyze_categorical_numeric(
            df, "Region", "Sales"
        )


def test_rejects_string_metric():
    df = pd.DataFrame({
        "Region": ["West", "East"],
        "Sales": ["100", "200"],
    })

    with pytest.raises(ValueError):
        analyze_categorical_numeric(
            df, "Region", "Sales"
        )


def test_rejects_same_category_and_metric_column():
    df = pd.DataFrame({
        "Region": ["West", "East"]
    })

    with pytest.raises(ValueError):
        analyze_categorical_numeric(
            df, "Region", "Region"
        )


# --------------------------------------------------
# Data integrity
# --------------------------------------------------

def test_does_not_modify_original_dataframe():
    df = pd.DataFrame({
        "Region": ["West", "East", "West"],
        "Sales": [100, 200, 300],
    })

    original = df.copy(deep=True)

    analyze_categorical_numeric(
        df, "Region", "Sales"
    )

    pd.testing.assert_frame_equal(df, original)


def test_preserves_category_order():
    df = pd.DataFrame({
        "Region": ["South", "West", "North", "South"],
        "Sales": [100, 200, 300, 400],
    })

    result = analyze_categorical_numeric(
        df, "Region", "Sales"
    )

    assert list(result["groups"].keys()) == [
        "South", "West", "North"
    ]


import numpy as np
import pandas as pd
import pytest

from data_engine.relationship_analyzer import (
    analyze_categorical_relationship,
)


def test_independent_categorical_variables():
    df = pd.DataFrame({
        "Membership": ["Premium"] * 20 + ["Standard"] * 20,
        "Purchase": (
            ["Electronics"] * 10
            + ["Clothing"] * 10
            + ["Electronics"] * 10
            + ["Clothing"] * 10
        ),
    })

    result = analyze_categorical_relationship(
        df, "Membership", "Purchase"
    )

    assert result["chi_square"] == pytest.approx(0)
    assert result["p_value"] == pytest.approx(1)
    assert result["cramers_v"] == pytest.approx(0)
    assert result["association_detected"] is False


def test_associated_categorical_variables():
    df = pd.DataFrame({
        "Membership": ["Premium"] * 40 + ["Standard"] * 40,
        "Purchase": (
            ["Electronics"] * 30
            + ["Clothing"] * 10
            + ["Electronics"] * 10
            + ["Clothing"] * 30
        ),
    })

    result = analyze_categorical_relationship(
        df, "Membership", "Purchase"
    )

    assert result["chi_square"] == pytest.approx(20)
    assert result["p_value"] < 0.05
    assert result["cramers_v"] == pytest.approx(0.5)
    assert result["association_detected"] is True


def test_degrees_of_freedom():
    df = pd.DataFrame({
        "A": ["X", "X", "Y", "Y", "Z", "Z"],
        "B": ["P", "Q", "P", "Q", "P", "Q"],
    })

    result = analyze_categorical_relationship(df, "A", "B")

    assert result["degrees_of_freedom"] == 2


def test_contingency_table_counts():
    df = pd.DataFrame({
        "A": ["X", "X", "Y", "Y", "Y"],
        "B": ["P", "P", "P", "Q", "Q"],
    })

    result = analyze_categorical_relationship(df, "A", "B")

    assert result["contingency_table"] == {
        "X": {"P": 2, "Q": 0},
        "Y": {"P": 1, "Q": 2},
    }


def test_expected_frequencies_are_returned():
    df = pd.DataFrame({
        "A": ["X"] * 10 + ["Y"] * 10,
        "B": ["P"] * 10 + ["Q"] * 10,
    })

    result = analyze_categorical_relationship(df, "A", "B")

    assert "expected_frequencies" in result
    assert len(result["expected_frequencies"]) == 2


def test_missing_observations_are_excluded():
    df = pd.DataFrame({
        "A": ["X", "X", "Y", "Y", None],
        "B": ["P", "Q", "P", "Q", "P"],
    })

    result = analyze_categorical_relationship(df, "A", "B")

    assert result["total_observations"] == 4
    assert result["excluded_observations"] == 1


def test_all_missing_observations_raise_error():
    df = pd.DataFrame({
        "A": [None, None],
        "B": ["P", "Q"],
    })

    with pytest.raises(ValueError, match="No valid observations"):
        analyze_categorical_relationship(df, "A", "B")


def test_single_category_raises_error():
    df = pd.DataFrame({
        "A": ["X", "X", "X"],
        "B": ["P", "Q", "P"],
    })

    with pytest.raises(ValueError, match="at least two"):
        analyze_categorical_relationship(df, "A", "B")


def test_small_expected_frequencies_generate_warning():
    df = pd.DataFrame({
        "A": ["X", "X", "Y", "Y"],
        "B": ["P", "Q", "P", "Q"],
    })

    result = analyze_categorical_relationship(df, "A", "B")

    assert result["small_expected_frequency_warning"] is True
    assert result["expected_cells_below_5"] > 0
    assert len(result["warnings"]) > 0


def test_category_counts():
    df = pd.DataFrame({
        "A": ["X", "X", "Y", "Y", "Z", "Z"],
        "B": ["P", "Q", "P", "Q", "P", "Q"],
    })

    result = analyze_categorical_relationship(df, "A", "B")

    assert result["category_counts"] == {
        "A": 3,
        "B": 2,
    }


def test_non_mutation():
    df = pd.DataFrame({
        "A": ["X", "X", "Y", "Y"],
        "B": ["P", "Q", "P", "Q"],
    })

    original = df.copy(deep=True)

    analyze_categorical_relationship(df, "A", "B")

    pd.testing.assert_frame_equal(df, original)


def test_missing_column_raises_error():
    df = pd.DataFrame({
        "A": ["X", "Y"],
        "B": ["P", "Q"],
    })

    with pytest.raises(ValueError, match="Columns not found"):
        analyze_categorical_relationship(df, "A", "Missing")


def test_same_column_raises_error():
    df = pd.DataFrame({
        "A": ["X", "Y"],
    })

    with pytest.raises(ValueError, match="different"):
        analyze_categorical_relationship(df, "A", "A")


def test_numeric_column_raises_error():
    df = pd.DataFrame({
        "A": [1, 2, 3],
        "B": ["X", "Y", "X"],
    })

    with pytest.raises(ValueError, match="categorical"):
        analyze_categorical_relationship(df, "A", "B")


def test_boolean_column_raises_error():
    df = pd.DataFrame({
        "A": [True, False, True, False],
        "B": ["X", "Y", "X", "Y"],
    })

    with pytest.raises(ValueError, match="categorical"):
        analyze_categorical_relationship(df, "A", "B")


def test_non_dataframe_input_raises_error():
    with pytest.raises(TypeError, match="DataFrame"):
        analyze_categorical_relationship(
            [["X", "P"], ["Y", "Q"]],
            "A",
            "B",
        )


def test_empty_dataframe_raises_error():
    df = pd.DataFrame(columns=["A", "B"])

    with pytest.raises(ValueError, match="empty"):
        analyze_categorical_relationship(df, "A", "B")


def test_duplicate_column_names_raise_error():
    df = pd.DataFrame(
        [["X", "P"]],
        columns=["A", "A"],
    )

    with pytest.raises(ValueError, match="duplicate"):
        analyze_categorical_relationship(df, "A", "A")


def test_categorical_dtype_is_supported():
    df = pd.DataFrame({
        "A": pd.Series(
            ["X", "X", "Y", "Y"],
            dtype="category",
        ),
        "B": pd.Series(
            ["P", "Q", "P", "Q"],
            dtype="category",
        ),
    })

    result = analyze_categorical_relationship(df, "A", "B")

    assert result["total_observations"] == 4
    assert result["degrees_of_freedom"] == 1


def test_warning_is_false_when_expected_counts_are_sufficient():
    df = pd.DataFrame({
        "A": ["X"] * 100 + ["Y"] * 100,
        "B": (
            ["P"] * 50
            + ["Q"] * 50
            + ["P"] * 50
            + ["Q"] * 50
        ),
    })

    result = analyze_categorical_relationship(df, "A", "B")

    assert result["small_expected_frequency_warning"] is False
    assert result["expected_cells_below_5"] == 0



from data_engine.relationship_analyzer import discover_relationships


def test_discover_relationships_finds_all_pair_types():
    df = pd.DataFrame({
        "Sales": [10, 20, 30, 40, 50, 60],
        "Quantity": [1, 2, 3, 4, 5, 6],
        "Region": ["North", "South", "North", "South", "North", "South"],
        "Product": ["A", "B", "A", "B", "A", "B"],
    })

    result = discover_relationships(df)

    assert len(result["numerical_relationships"]) == 1
    assert len(result["categorical_numeric_relationships"]) == 4
    assert len(result["categorical_relationships"]) == 1


def test_discovery_summary_counts():
    df = pd.DataFrame({
        "Sales": [10, 20, 30, 40],
        "Quantity": [1, 2, 3, 4],
        "Region": ["North", "South", "North", "South"],
    })

    result = discover_relationships(df)

    assert result["summary"]["total_relationships"] == 3
    assert result["summary"]["numerical_relationships"] == 1
    assert result["summary"]["categorical_numeric_relationships"] == 2


def test_high_cardinality_columns_are_skipped():
    df = pd.DataFrame({
        "Sales": [10, 20, 30, 40],
        "Customer": ["A", "B", "C", "D"],
        "Region": ["North", "South", "North", "South"],
    })

    result = discover_relationships(df, max_categories=3)

    assert any(
        item["column"] == "Customer"
        for item in result["skipped_columns"]
    )


def test_constant_numerical_columns_do_not_create_correlations():
    df = pd.DataFrame({
        "Sales": [10, 20, 30, 40],
        "Constant": [5, 5, 5, 5],
    })

    result = discover_relationships(df)

    assert result["numerical_relationships"] == []


def test_weak_correlations_are_filtered():
    df = pd.DataFrame({
        "A": [1, 4, 2, 5, 3, 6],
        "B": [6, 2, 5, 1, 4, 3],
    })

    result = discover_relationships(
        df,
        correlation_threshold=0.9,
    )

    assert result["numerical_relationships"] == []


def test_discovery_handles_missing_values():
    df = pd.DataFrame({
        "Sales": [10, 20, None, 40, 50],
        "Quantity": [1, 2, 3, 4, 5],
        "Region": ["North", "South", "North", None, "South"],
    })

    result = discover_relationships(df)

    assert isinstance(result, dict)
    assert "summary" in result


def test_invalid_max_categories_raises_error():
    df = pd.DataFrame({
        "A": [1, 2, 3],
    })

    with pytest.raises(ValueError, match="max_categories"):
        discover_relationships(df, max_categories=1)


def test_invalid_correlation_threshold_raises_error():
    df = pd.DataFrame({
        "A": [1, 2, 3],
    })

    with pytest.raises(ValueError, match="correlation_threshold"):
        discover_relationships(df, correlation_threshold=1.5)


def test_boolean_columns_are_not_treated_as_categorical():
    df = pd.DataFrame({
        "Sales": [10, 20, 30, 40],
        "Active": [True, False, True, False],
        "Region": ["North", "South", "North", "South"],
    })

    result = discover_relationships(df)

    assert all(
        relationship["column1"] != "Active"
        and relationship["column2"] != "Active"
        for relationship in result["categorical_numeric_relationships"]
    )


def test_discovery_does_not_modify_original_dataframe():
    df = pd.DataFrame({
        "Sales": [10, 20, 30, 40],
        "Quantity": [1, 2, 3, 4],
        "Region": ["North", "South", "North", "South"],
    })

    original = df.copy(deep=True)

    discover_relationships(df)

    pd.testing.assert_frame_equal(df, original)
