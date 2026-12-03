"""Load endpoint configuration without overwriting explicit environment variables."""
import os
from pathlib import Path


def load_env(path):
    from dotenv import dotenv_values
    path = Path(path)
    if path.exists():
        for key, value in dotenv_values(path, interpolate=False).items():
            if value is not None:
                os.environ.setdefault(key, value)
