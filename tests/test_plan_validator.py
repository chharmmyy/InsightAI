
import pandas as pd
import pytest

from ai_engine.plan_validator import PlanValidator


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "Product": ["Laptop", "Phone", "Tablet", "Monitor"],
        "Sales": [50000, 30000, 20000, 15000],
        "Region": ["North", "South", "West", "North"],
        "Quantity": [5, 10, 8, 3]
    })


@pytest.fixture
def validator():
    return PlanValidator()


@pytest.mark.parametrize(
    "plan",
    [
        {
            "operation": "descriptive_statistics",
            "parameters": {"columns": ["Sales", "Quantity"]}
        },
        {
            "operation": "group_by_aggregate",
            "parameters": {
                "group_by": "Region",
                "metric": "Sales",
                "aggregation": "sum"
            }
        },
        {
            "operation": "sort_data",
            "parameters": {"column": "Sales", "ascending": False}
        },
        {
            "operation": "filter_data",
            "parameters": {
                "column": "Sales",
                "operator": "gt",
                "value": 20000
            }
        },
        {
            "operation": "correlation_analysis",
            "parameters": {
                "columns": ["Sales", "Quantity"],
                "method": "pearson"
            }
        },
        {
            "operation": "top_bottom_records",
            "parameters": {
                "column": "Sales",
                "n": 5,
                "largest": True
            }
        }
    ]
)
def test_valid_plans_are_accepted(validator, sample_dataframe, plan):

    result = validator.validate(plan, sample_dataframe)

    assert result["operation"] == plan["operation"]
    assert isinstance(result["parameters"], dict)


@pytest.mark.parametrize(
    "plan",
    [
        {
            "operation": "unknown_operation",
            "parameters": {}
        },
        {
            "operation": "unsupported",
            "parameters": {"reason": "Not supported"}
        }
    ]
)
def test_unsupported_operations_are_rejected(
    validator, sample_dataframe, plan
):

    with pytest.raises(ValueError, match="Unsupported analysis operation"):
        validator.validate(plan, sample_dataframe)


def test_nonexistent_column_is_rejected(validator, sample_dataframe):

    plan = {
        "operation": "sort_data",
        "parameters": {"column": "Salary"}
    }

    with pytest.raises(ValueError, match="does not exist"):
        validator.validate(plan, sample_dataframe)


def test_text_column_is_rejected_for_top_records(
    validator, sample_dataframe
):

    plan = {
        "operation": "top_bottom_records",
        "parameters": {"column": "Product"}
    }

    with pytest.raises(ValueError, match="must be numerical"):
        validator.validate(plan, sample_dataframe)


def test_text_column_is_rejected_for_descriptive_statistics(
    validator, sample_dataframe
):

    plan = {
        "operation": "descriptive_statistics",
        "parameters": {"columns": ["Product"]}
    }

    with pytest.raises(ValueError, match="must be numerical"):
        validator.validate(plan, sample_dataframe)


def test_invalid_aggregation_is_rejected(validator, sample_dataframe):

    plan = {
        "operation": "group_by_aggregate",
        "parameters": {
            "group_by": "Region",
            "metric": "Sales",
            "aggregation": "average"
        }
    }

    with pytest.raises(ValueError, match="Unsupported aggregation"):
        validator.validate(plan, sample_dataframe)


def test_missing_required_parameter_is_rejected(
    validator, sample_dataframe
):

    plan = {
        "operation": "group_by_aggregate",
        "parameters": {
            "group_by": "Region",
            "metric": "Sales"
        }
    }

    with pytest.raises(ValueError, match="Missing required parameters"):
        validator.validate(plan, sample_dataframe)


def test_unexpected_parameter_is_rejected(validator, sample_dataframe):

    plan = {
        "operation": "sort_data",
        "parameters": {
            "column": "Sales",
            "ascending": False,
            "python_code": "print('hello')"
        }
    }

    with pytest.raises(ValueError, match="Unsupported parameters"):
        validator.validate(plan, sample_dataframe)


def test_invalid_sort_direction_is_rejected(
    validator, sample_dataframe
):

    plan = {
        "operation": "sort_data",
        "parameters": {
            "column": "Sales",
            "ascending": "descending"
        }
    }

    with pytest.raises(ValueError, match="ascending must be a boolean"):
        validator.validate(plan, sample_dataframe)


def test_invalid_filter_operator_is_rejected(
    validator, sample_dataframe
):

    plan = {
        "operation": "filter_data",
        "parameters": {
            "column": "Sales",
            "operator": "between",
            "value": 10000
        }
    }

    with pytest.raises(ValueError, match="Unsupported filter operator"):
        validator.validate(plan, sample_dataframe)


def test_filter_without_required_value_is_rejected(
    validator, sample_dataframe
):

    plan = {
        "operation": "filter_data",
        "parameters": {
            "column": "Sales",
            "operator": "gt"
        }
    }

    with pytest.raises(ValueError, match="requires a value"):
        validator.validate(plan, sample_dataframe)


def test_isna_filter_does_not_accept_value(
    validator, sample_dataframe
):

    plan = {
        "operation": "filter_data",
        "parameters": {
            "column": "Sales",
            "operator": "isna",
            "value": 10
        }
    }

    with pytest.raises(ValueError, match="does not require a value"):
        validator.validate(plan, sample_dataframe)


def test_invalid_correlation_method_is_rejected(
    validator, sample_dataframe
):

    plan = {
        "operation": "correlation_analysis",
        "parameters": {
            "columns": ["Sales", "Quantity"],
            "method": "invalid_method"
        }
    }

    with pytest.raises(ValueError, match="Unsupported correlation method"):
        validator.validate(plan, sample_dataframe)


def test_correlation_requires_two_numeric_columns(
    validator, sample_dataframe
):

    plan = {
        "operation": "correlation_analysis",
        "parameters": {
            "columns": ["Sales", "Product"]
        }
    }

    with pytest.raises(ValueError, match="must be numerical"):
        validator.validate(plan, sample_dataframe)


@pytest.mark.parametrize("n", [0, -1, 2.5, True])
def test_invalid_top_bottom_count_is_rejected(
    validator, sample_dataframe, n
):

    plan = {
        "operation": "top_bottom_records",
        "parameters": {
            "column": "Sales",
            "n": n
        }
    }

    with pytest.raises(ValueError, match="positive integer"):
        validator.validate(plan, sample_dataframe)


def test_invalid_largest_value_is_rejected(
    validator, sample_dataframe
):

    plan = {
        "operation": "top_bottom_records",
        "parameters": {
            "column": "Sales",
            "largest": "yes"
        }
    }

    with pytest.raises(ValueError, match="largest must be a boolean"):
        validator.validate(plan, sample_dataframe)


def test_non_dataframe_input_is_rejected(validator):

    with pytest.raises(TypeError, match="Pandas DataFrame"):
        validator.validate({}, ["not", "a", "dataframe"])


def test_empty_dataframe_is_rejected(validator):

    with pytest.raises(ValueError, match="Dataset cannot be empty"):
        validator.validate(
            {
                "operation": "sort_data",
                "parameters": {"column": "Sales"}
            },
            pd.DataFrame()
        )


def test_duplicate_dataset_columns_are_rejected(validator):

    df = pd.DataFrame(
        [[10, 20]],
        columns=["Sales", "Sales"]
    )

    plan = {
        "operation": "sort_data",
        "parameters": {"column": "Sales"}
    }

    with pytest.raises(ValueError, match="duplicate column names"):
        validator.validate(plan, df)


@pytest.mark.parametrize(
    "plan",
    [
        None,
        [],
        "invalid plan",
        {"operation": "sort_data"},
        {
            "operation": "sort_data",
            "parameters": {},
            "extra": True
        }
    ]
)
def test_invalid_plan_structure_is_rejected(
    validator, sample_dataframe, plan
):

    with pytest.raises(ValueError):
        validator.validate(plan, sample_dataframe)


def test_default_parameters_are_added(validator, sample_dataframe):

    plan = {
        "operation": "top_bottom_records",
        "parameters": {"column": "Sales"}
    }

    result = validator.validate(plan, sample_dataframe)

    assert result["parameters"]["n"] == 5
    assert result["parameters"]["largest"] is True


def test_string_group_by_is_preserved(validator, sample_dataframe):

    plan = {
        "operation": "group_by_aggregate",
        "parameters": {
            "group_by": "Region",
            "metric": "Sales",
            "aggregation": "sum"
        }
    }

    result = validator.validate(plan, sample_dataframe)

    assert result["parameters"]["group_by"] == "Region"
