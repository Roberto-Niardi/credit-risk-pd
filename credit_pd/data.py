"""Load, validate and split the original UCI workbook."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

UCI_ZIP = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
WORKBOOK = "default of credit card clients.xls"
WORKBOOK_SHA256 = "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933"
TARGET = "default payment next month"
PAYMENT_STATUS = ["PAY_0", *[f"PAY_{month}" for month in range(2, 7)]]
BILL_AMOUNTS = [f"BILL_AMT{month}" for month in range(1, 7)]
PAYMENT_AMOUNTS = [f"PAY_AMT{month}" for month in range(1, 7)]
NUMERIC = ["LIMIT_BAL", "AGE", *BILL_AMOUNTS, *PAYMENT_AMOUNTS]
CATEGORICAL = ["EDUCATION", *PAYMENT_STATUS]
FEATURES = NUMERIC + CATEGORICAL
GROUPS = ["SEX", "MARRIAGE"]
EXPECTED_COLUMNS = [
    "ID", "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    *PAYMENT_STATUS, *BILL_AMOUNTS, *PAYMENT_AMOUNTS, TARGET,
]
SEED = 42


def load_workbook(path: Path) -> tuple[pd.DataFrame, str]:
    if not path.exists():
        with urlopen(UCI_ZIP, timeout=60) as response:
            archive = BytesIO(response.read())
        with ZipFile(archive) as source:
            data = source.read(WORKBOOK)
        verify_checksum(data)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    data = path.read_bytes()
    checksum = verify_checksum(data)
    frame = pd.read_excel(BytesIO(data), header=1, engine="xlrd")
    if list(frame.columns) != EXPECTED_COLUMNS or len(frame) != 30_000:
        raise ValueError("Unexpected workbook schema or row count.")
    if frame.isna().any().any() or not all(pd.api.types.is_integer_dtype(t) for t in frame.dtypes):
        raise ValueError("Expected complete integer-valued data.")
    if not frame["ID"].is_unique or set(frame[TARGET]) != {0, 1}:
        raise ValueError("Expected unique IDs and a binary target.")
    if (frame[["LIMIT_BAL", "AGE"]] <= 0).any().any() or (frame[PAYMENT_AMOUNTS] < 0).any().any():
        raise ValueError("Unexpected credit limit, age or amount paid.")
    return frame, checksum


def verify_checksum(data: bytes) -> str:
    checksum = sha256(data).hexdigest()
    if checksum != WORKBOOK_SHA256:
        raise ValueError("Workbook differs from the original UCI download. Check the source file.")
    return checksum


def split_indices(n: int, seed: int = SEED) -> dict[str, np.ndarray]:
    if n != 30_000:
        raise ValueError("The fixed split requires 30,000 observations.")
    order = np.random.default_rng(seed).permutation(n)
    return {"train": order[:20_000], "validation": order[20_000:25_000], "test": order[25_000:]}


def predictors(frame: pd.DataFrame) -> pd.DataFrame:
    features = frame.loc[:, FEATURES].copy()
    education = features["EDUCATION"]
    features["EDUCATION"] = education.astype(str).where(education.isin([1, 2, 3, 4]), "undocumented")
    for column in PAYMENT_STATUS:
        features[column] = features[column].astype(str)
    return features


def audit_training(frame: pd.DataFrame) -> dict:
    coded = [*GROUPS, *CATEGORICAL]
    return {
        "rows": len(frame),
        "default_rate": float(frame[TARGET].mean()),
        "repeated_predictor_rows_after_first": int(frame[FEATURES].duplicated().sum()),
        "negative_bill_entries": {c: int(frame[c].lt(0).sum()) for c in BILL_AMOUNTS},
        "coded_values": {
            column: {str(code): int(count) for code, count in frame[column].value_counts().sort_index().items()}
            for column in coded
        },
    }
