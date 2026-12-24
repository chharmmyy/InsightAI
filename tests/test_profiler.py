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