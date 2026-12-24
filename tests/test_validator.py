
import pandas as pd

from data_engine.validator import validate_dataset


def test_valid_dataset():

    df = pd.DataFrame({
        "Product": ["Laptop", "Mobile", "Tablet"],
        "Sales": [50000, 30000, 20000]
    })

    result = validate_dataset(df)

    assert result["is_valid"] is True
    assert result["issues"] == []


def test_empty_dataset():

    df = pd.DataFrame()

    result = validate_dataset(df)

    assert result["is_valid"] is False
    assert "Dataset is empty." in result["issues"]

def test_duplicate_column_names():

    df = pd.DataFrame(
        [[50000, 5], [30000, 10]],
        columns=["Sales", "Sales"]
    )

    result = validate_dataset(df)

    assert result["is_valid"] is False
    assert "Dataset contains duplicate column names." in result["issues"]

def test_completely_empty_column():

    df = pd.DataFrame({
        "Product": ["Laptop", "Mobile", "Tablet"],
        "Sales": [None, None, None]
    })

    result = validate_dataset(df)

    assert result["is_valid"] is False
    assert "Dataset contains columns with all missing values." in result["issues"]