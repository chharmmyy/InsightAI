
from pathlib import Path

import pandas as pd


def load_dataset(file_path: str) -> pd.DataFrame:
    """
    Load a CSV or XLSX file into a Pandas DataFrame.

    Args:
        file_path: Path to the dataset.

    Returns:
        A Pandas DataFrame containing the dataset.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file format is unsupported.
    """

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    file_extension = path.suffix.lower()

    if file_extension == ".csv":
        df = pd.read_csv(path)

    elif file_extension == ".xlsx":
        df = pd.read_excel(path, engine="openpyxl")

    else:
        raise ValueError(
            f"Unsupported file format: {file_extension}"
        )

    return df
