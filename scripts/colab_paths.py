"""Colab path helper — drive.mount script içinden değil notebook hücresinden yapılmalı."""

import os

DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/kaggle-trendyol-2026"


def get_data_dir(script_file: str) -> str:
    if os.environ.get("KAGGLE_DATA_DIR"):
        return os.environ["KAGGLE_DATA_DIR"]
    drive_data = os.path.join(DEFAULT_DRIVE_ROOT, "data")
    if os.path.isdir(drive_data):
        return drive_data
    return os.path.abspath(os.path.join(os.path.dirname(script_file), "../../../../data"))


def get_model_dir(script_file: str) -> str:
    if os.environ.get("KAGGLE_MODEL_DIR"):
        return os.environ["KAGGLE_MODEL_DIR"]
    drive_models = os.path.join(DEFAULT_DRIVE_ROOT, "models")
    if os.path.isdir("/content/drive/MyDrive") or os.path.isdir(drive_models):
        os.makedirs(drive_models, exist_ok=True)
        return drive_models
    return os.path.abspath(os.path.join(os.path.dirname(script_file), "../../../../models"))
