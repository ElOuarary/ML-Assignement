import csv
import os
import pickle
from contextlib import asynccontextmanager
from io import StringIO
from pathlib import Path
from shutil import copymode
from tempfile import TemporaryDirectory
from threading import Lock

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from python_multipart.exceptions import MultipartParseError
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.utils.validation import check_is_fitted
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile


class ModelMetrics(BaseModel):
    filename: str
    r2: float
    mae: float
    rmse: float


class EvaluationResult(BaseModel):
    test_rows: int
    models: list[ModelMetrics]


SUBMISSION_COLUMNS = ("filename", "r2", "mae", "rmse")
LEGACY_SUBMISSION_COLUMNS = ("filename", "accuracy", "r2", "mae", "rmse")
submissions_lock = Lock()


def migrate_submissions(path: Path):
    backup = path.with_suffix(".csv.bak")
    with TemporaryDirectory(dir=path.parent) as directory:
        updated = Path(directory) / path.name
        with (
            path.open(encoding="utf-8", newline="") as source,
            updated.open("w", encoding="utf-8", newline="") as output,
        ):
            reader = csv.reader(source, strict=True)
            next(reader)
            writer = csv.writer(output)
            writer.writerow(SUBMISSION_COLUMNS)
            for row in reader:
                if not row:
                    continue
                if len(row) != len(LEGACY_SUBMISSION_COLUMNS):
                    raise ValueError(f"Invalid submission row at CSV line {reader.line_num}.")
                filename, _, r2, mae, rmse = row
                writer.writerow((filename, r2, mae, rmse))

        copymode(path, updated)
        try:
            backup.hardlink_to(path)
        except FileExistsError:
            if not backup.samefile(path):
                raise
        updated.replace(path)


def initialize_submissions(path: Path):
    with submissions_lock:
        with path.open("a+", encoding="utf-8", newline="") as output:
            output.seek(0)
            header = next(csv.reader(output), None)
            if header is None:
                csv.writer(output).writerow(SUBMISSION_COLUMNS)
                return
        if tuple(header) == LEGACY_SUBMISSION_COLUMNS:
            migrate_submissions(path)
        elif tuple(header) != SUBMISSION_COLUMNS:
            raise ValueError(f"{path} must have the columns {', '.join(SUBMISSION_COLUMNS)}.")


def append_submissions(path: Path, models: list[ModelMetrics]):
    rows = StringIO(newline="")
    csv.DictWriter(rows, fieldnames=SUBMISSION_COLUMNS).writerows(
        model.model_dump() for model in models
    )

    with submissions_lock, path.open("r+b") as output:
        output.seek(-1, os.SEEK_END)
        separator = b"" if output.read(1) in (b"\n", b"\r") else b"\r\n"
        output.write(separator + rows.getvalue().encode("utf-8"))


def load_dataset(
    path: Path, features: list[str], target: str
) -> tuple[pd.DataFrame, np.ndarray]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        header = next(reader, [])
        if len(header) != len(set(header)):
            raise ValueError("The test CSV contains duplicate column names.")

        columns = [*features, target]
        missing = [column for column in columns if column not in header]
        if missing:
            raise ValueError(f"The test CSV is missing columns: {', '.join(missing)}")

        indices = [header.index(column) for column in columns]
        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"Invalid column count at CSV line {reader.line_num}.")
            try:
                values = [float(row[index]) for index in indices]
            except ValueError as error:
                raise ValueError(f"Expected numbers at CSV line {reader.line_num}.") from error
            if not np.isfinite(values).all():
                raise ValueError(f"Expected finite numbers at CSV line {reader.line_num}.")
            rows.append(values)

    if len(rows) < 2:
        raise ValueError("The test CSV must contain at least two data rows.")

    values = np.asarray(rows)
    return pd.DataFrame(values[:, :-1], columns=features), values[:, -1]


@asynccontextmanager
async def lifespan(app: FastAPI):
    csv_path = os.environ.get("TEST_CSV_PATH", "").strip()
    features = [name.strip() for name in os.environ.get("FEATURE_COLUMNS", "").split(",")]
    target = os.environ.get("TARGET_COLUMN", "").strip()
    max_files = int(os.environ.get("MAX_UPLOAD_FILES", "1"))
    if len(features) != len(set(features)) or target in features:
        raise ValueError("Feature columns must be unique and exclude the target column.")
    if max_files < 1:
        raise ValueError("MAX_UPLOAD_FILES must be a positive integer.")

    app.state.features, app.state.target = load_dataset(Path(csv_path), features, target)
    app.state.max_files = max_files
    app.state.submissions_path = Path("submissions.csv").resolve()
    initialize_submissions(app.state.submissions_path)
    yield


app = FastAPI(title="Linear Regression Evaluator", lifespan=lifespan)

COMPRESSED_PREFIXES = (b"\x78", b"\x1f\x8b", b"BZh", b"\x5d\x00", b"\xfd7zXZ\x00")


async def validate_upload(upload: UploadFile):
    filename = upload.filename or ""
    if not filename.lower().endswith(".joblib") or any(char in filename for char in "/\\"):
        raise HTTPException(422, "Each file must have a .joblib filename.")

    prefix = await upload.read(6)
    await upload.seek(0)
    binary_pickle = (
        len(prefix) >= 2 and prefix[0] == 0x80 and 2 <= prefix[1] <= pickle.HIGHEST_PROTOCOL
    )
    if not binary_pickle and not prefix.startswith(COMPRESSED_PREFIXES):
        raise HTTPException(422, f"{filename}: expected a Joblib model file.")


def evaluate(
    upload: UploadFile,
    features: pd.DataFrame,
    target: np.ndarray,
) -> ModelMetrics:
    filename = upload.filename
    try:
        model = joblib.load(upload.file)
    except Exception as error:
        raise HTTPException(422, f"{filename}: could not load the Joblib model.") from error

    if type(model) is not LinearRegression:
        raise HTTPException(422, f"{filename}: expected a scikit-learn LinearRegression model.")

    try:
        check_is_fitted(model)
        if model.n_features_in_ != features.shape[1]:
            raise HTTPException(422, f"{filename}: model and test feature counts differ.")

        model_input = features.to_numpy()
        if hasattr(model, "feature_names_in_"):
            if list(model.feature_names_in_) != list(features.columns):
                raise HTTPException(422, f"{filename}: feature names or order do not match.")
            model_input = features

        predictions = np.asarray(model.predict(model_input))
        if predictions.shape == (len(target), 1):
            predictions = predictions[:, 0]
        if predictions.shape != target.shape:
            raise HTTPException(422, f"{filename}: expected one prediction per test row.")

        r2 = r2_score(target, predictions)
        mae = mean_absolute_error(target, predictions)
        rmse = root_mean_squared_error(target, predictions)
    except (ValueError, TypeError, AttributeError, FloatingPointError) as error:
        raise HTTPException(422, f"{filename}: could not evaluate the fitted model.") from error

    if not np.isfinite([r2, mae, rmse]).all():
        raise HTTPException(422, f"{filename}: evaluation produced non-finite metrics.")
    return ModelMetrics(filename=filename, r2=r2, mae=mae, rmse=rmse)


@app.post(
    "/evaluate",
    response_model=EvaluationResult,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["files"],
                        "properties": {
                            "files": {
                                "type": "array",
                                "items": {"type": "string", "format": "binary"},
                            },
                        },
                    },
                },
            },
        },
    },
)
async def evaluate_models(request: Request):
    state = request.app.state
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip()
    if content_type.lower() != "multipart/form-data":
        raise HTTPException(415, "Use multipart/form-data to upload models.")

    try:
        async with request.form(max_files=state.max_files, max_fields=0) as form:
            uploads = form.getlist("files")
            if not uploads or len(uploads) != len(form.multi_items()):
                raise HTTPException(422, "Send one or more files using the 'files' field.")

            for upload in uploads:
                if not isinstance(upload, UploadFile):
                    raise HTTPException(422, "The 'files' field must contain uploads.")
                await validate_upload(upload)

            models = []
            for upload in uploads:
                result = await run_in_threadpool(
                    evaluate, upload, state.features, state.target
                )
                models.append(result)
    except MultipartParseError as error:
        raise HTTPException(400, "Invalid multipart upload.") from error

    await run_in_threadpool(append_submissions, state.submissions_path, models)
    return EvaluationResult(test_rows=len(state.target), models=models)
