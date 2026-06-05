"""Reusable data loading and validation utilities."""

from pathlib import Path
from typing import Optional

import pandas as pd


def load_csv(
    filepath: str | Path,
    *,
    preview: bool = True,
    n_preview: int = 5,
) -> pd.DataFrame:
    """Load a CSV file and optionally print a quick preview.

    Parameters
    ----------
    filepath : str or Path
        Path to the CSV file.
    preview : bool, default True
        If True, print shape, dtypes, and first *n_preview* rows.
    n_preview : int, default 5
        Number of rows to display in the preview.

    Returns
    -------
    pd.DataFrame
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    if preview:
        print(f"Loaded {path.name}  |  shape: {df.shape}")
        print(f"\nColumn dtypes:\n{df.dtypes}\n")
        print(df.head(n_preview))

    return df


def validate_dataframe(
    df: pd.DataFrame,
    *,
    required_columns: Optional[list[str]] = None,
    max_missing_pct: float = 100.0,
) -> dict:
    """Run basic validation checks on a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
    required_columns : list[str], optional
        Columns that must be present.
    max_missing_pct : float, default 100.0
        Raise ValueError if any column exceeds this missing-data percentage.

    Returns
    -------
    dict
        Summary with keys: ``shape``, ``missing``, ``duplicates``.
    """
    report: dict = {
        "shape": df.shape,
        "missing": df.isnull().sum().to_dict(),
        "missing_pct": (df.isnull().mean() * 100).round(2).to_dict(),
        "duplicates": int(df.duplicated().sum()),
    }

    if required_columns:
        missing_cols = set(required_columns) - set(df.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

    for col, pct in report["missing_pct"].items():
        if pct > max_missing_pct:
            raise ValueError(
                f"Column '{col}' has {pct}% missing values "
                f"(threshold: {max_missing_pct}%)"
            )

    return report


def describe_dataset(df: pd.DataFrame) -> None:
    """Print a concise summary of a DataFrame's structure and content."""
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n")

    print("Column Info:")
    print("-" * 60)
    for col in df.columns:
        dtype = df[col].dtype
        n_unique = df[col].nunique()
        n_missing = df[col].isnull().sum()
        pct_missing = round(n_missing / len(df) * 100, 1)
        print(f"  {col:<30} {str(dtype):<12} unique={n_unique:<6} missing={n_missing} ({pct_missing}%)")

    print(f"\nDuplicate rows: {df.duplicated().sum()}")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024:.1f} KB")
