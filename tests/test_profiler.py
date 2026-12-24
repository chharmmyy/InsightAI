import pandas as pd

from data_engine.profiler import generate_profile


def test_profile_basic_information():

    df = pd.DataFrame({
        "Product": ["Laptop", "Mobile", "Tablet"],
        "Sales": [50000, 30000, 20000],
        "Quantity": [5, 10, 8]
    })

    profile = generate_profile(df)

    assert profile["rows"] == 3
    assert profile["columns"] == 3

    assert profile["column_names"] == [
        "Product", "Sales", "Quantity"
    ]

def test_missing_values_and_duplicates():

    df = pd.DataFrame({
        "Product": ["Laptop", "Mobile", "Laptop"],
        "Sales": [50000, None, 50000]
    })

    profile = generate_profile(df)

    assert profile["missing_values"]["Sales"] == 1
    assert profile["missing_values"]["Product"] == 0

    assert profile["duplicate_rows"] == 1

def test_numerical_summary():

    df = pd.DataFrame({
        "Sales": [100, 200, 300, 400]
    })

    profile = generate_profile(df)

    sales_summary = profile["numerical_summary"]["Sales"]

    assert sales_summary["mean"] == 250
    assert sales_summary["min"] == 100
    assert sales_summary["max"] == 400
    assert sales_summary["count"] == 4


def test_profile_preserves_duplicate_column_information():

    df = pd.DataFrame(
        [
            [100, 200],
            [None, 300],
            [300, None]
        ],
        columns=["Sales", "Sales"]
    )

    profile = generate_profile(df)

    assert profile["column_names"] == ["Sales", "Sales"]

    assert profile["data_types"]["Sales (column 1)"] == "float64"
    assert profile["data_types"]["Sales (column 2)"] == "float64"

    assert profile["missing_values"]["Sales (column 1)"] == 1
    assert profile["missing_values"]["Sales (column 2)"] == 1

    assert "Sales (column 1)" in profile["numerical_summary"]
    assert "Sales (column 2)" in profile["numerical_summary"]
