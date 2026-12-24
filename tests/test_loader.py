
import pandas as pd
import pytest

from data_engine.loader import load_dataset


def test_load_valid_csv(tmp_path):
    # Arrange: create a temporary CSV file
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text(
        "Product,Sales\nLaptop,50000\nMobile,30000",
        encoding="utf-8"
    )

    # Act: load the CSV file
    df = load_dataset(str(csv_file))

    # Assert: verify the result
    assert isinstance(df, pd.DataFrame)
    assert df.shape == (2, 2)
    assert df["Product"].tolist() == ["Laptop", "Mobile"]


def test_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_dataset("data/nonexistent.csv")


def test_unsupported_file_format(tmp_path):
    unsupported_file = tmp_path / "sample.txt"
    unsupported_file.write_text("Sample data", encoding="utf-8")

    with pytest.raises(ValueError):
        load_dataset(str(unsupported_file))


def test_load_valid_excel(tmp_path):
    # Arrange: create a temporary Excel file
    excel_file = tmp_path / "sample.xlsx"

    sample_df = pd.DataFrame({
        "Product": ["Laptop", "Mobile"],
        "Sales": [50000, 30000]
    })

    sample_df.to_excel(excel_file, index=False)

    # Act: load the Excel file
    df = load_dataset(str(excel_file))

    # Assert: verify the result
    assert isinstance(df, pd.DataFrame)
    assert df.shape == (2, 2)
    assert df["Product"].tolist() == ["Laptop", "Mobile"]
