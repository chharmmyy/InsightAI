
import pandas as pd
import pytest

from ai_engine.execution_controller import ExecutionController
from ai_engine.plan_validator import PlanValidator


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "Product": ["Laptop", "Phone", "Tablet", "Monitor"],
        "Sales": [50000, 30000, 20000, 15000],
        "Region": ["North", "South", "West", "North"],
        "Quantity": [5, 10, 8, 3],
    })


@pytest.fixture
def controller():
    return ExecutionController()


@pytest.fixture
def validator():
    return PlanValidator()


def execute_valid_plan(controller, validator, df, plan):
    validated_plan = validator.validate(plan, df)
    return controller.execute(validated_plan, df)


# 1. Test descriptive statistics
def test_execute_descriptive_statistics(
    controller, validator, sample_dataframe
):
    plan = {
        "operation": "descriptive_statistics",
        "parameters": {
            "columns": ["Sales", "Quantity"]
        },
    }

    result = execute_valid_plan(
        controller, validator, sample_dataframe, plan
    )

    assert "Sales" in result["statistics"]
    assert "Quantity" in result["statistics"]


# 2. Test group-by aggregation
def test_execute_group_by_aggregate(
    controller, validator, sample_dataframe
):
    plan = {
        "operation": "group_by_aggregate",
        "parameters": {
            "group_by": "Region",
            "metric": "Sales",
            "aggregation": "sum",
        },
    }

    result = execute_valid_plan(
        controller, validator, sample_dataframe, plan
    )

    north_sales = result.loc[
        result["Region"] == "North", "sum_Sales"
    ].iloc[0]

    assert north_sales == 65000


# 3. Test sorting
def test_execute_sort_data(
    controller, validator, sample_dataframe
):
    plan = {
        "operation": "sort_data",
        "parameters": {
            "column": "Sales",
            "ascending": False,
        },
    }

    result = execute_valid_plan(
        controller, validator, sample_dataframe, plan
    )

    assert result.iloc[0]["Sales"] == 50000
    assert result.iloc[-1]["Sales"] == 15000


# 4. Test filtering
def test_execute_filter_data(
    controller, validator, sample_dataframe
):
    plan = {
        "operation": "filter_data",
        "parameters": {
            "column": "Sales",
            "operator": "gt",
            "value": 20000,
        },
    }

    result = execute_valid_plan(
        controller, validator, sample_dataframe, plan
    )

    assert len(result) == 2
    assert (result["Sales"] > 20000).all()


# 5. Test correlation analysis
def test_execute_correlation_analysis(
    controller, validator, sample_dataframe
):
    plan = {
        "operation": "correlation_analysis",
        "parameters": {
            "columns": ["Sales", "Quantity"],
            "method": "pearson",
        },
    }

    result = execute_valid_plan(
        controller, validator, sample_dataframe, plan
    )

    assert "Sales" in result.columns
    assert "Quantity" in result.columns


# 6. Test top records
def test_execute_top_bottom_records(
    controller, validator, sample_dataframe
):
    plan = {
        "operation": "top_bottom_records",
        "parameters": {
            "column": "Sales",
            "n": 2,
            "largest": True,
        },
    }

    result = execute_valid_plan(
        controller, validator, sample_dataframe, plan
    )

    assert len(result) == 2
    assert result.iloc[0]["Sales"] == 50000


# 7. Test rejection of unsupported operations
def test_unsupported_operation_is_rejected(
    controller, sample_dataframe
):
    plan = {
        "operation": "delete_dataset",
        "parameters": {},
    }

    with pytest.raises(
        ValueError,
        match="Unsupported analysis operation"
    ):
        controller.execute(plan, sample_dataframe)


# 8. Test invalid plan structure
def test_invalid_plan_structure_is_rejected(
    controller, sample_dataframe
):
    with pytest.raises(
        ValueError,
        match="Invalid validated plan structure"
    ):
        controller.execute(
            {"operation": "sort_data"},
            sample_dataframe,
        )


# 9. Test non-dictionary plan
def test_non_dictionary_plan_is_rejected(
    controller, sample_dataframe
):
    with pytest.raises(
        TypeError,
        match="must be a dictionary"
    ):
        controller.execute("sort_data", sample_dataframe)


# 10. Test non-dictionary parameters
def test_non_dictionary_parameters_are_rejected(
    controller, sample_dataframe
):
    plan = {
        "operation": "sort_data",
        "parameters": [],
    }

    with pytest.raises(
        ValueError,
        match="Parameters must be a dictionary"
    ):
        controller.execute(plan, sample_dataframe)


# 11. Test original DataFrame remains unchanged
def test_original_dataframe_remains_unchanged(
    controller, validator, sample_dataframe
):
    original = sample_dataframe.copy(deep=True)

    plan = {
        "operation": "sort_data",
        "parameters": {
            "column": "Sales",
            "ascending": False,
        },
    }

    execute_valid_plan(
        controller, validator, sample_dataframe, plan
    )

    pd.testing.assert_frame_equal(
        sample_dataframe, original
    )


# 12. Test controller supports exactly six operations
def test_controller_supports_only_six_operations(controller):
    assert len(controller._operations) == 6
