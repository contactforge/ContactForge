from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def project_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path
