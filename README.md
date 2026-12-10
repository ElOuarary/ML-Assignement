# Linear Regression Evaluator

This guide takes you from a clean checkout to a verified local run. The FastAPI server accepts a fitted scikit-learn `LinearRegression` model at `POST /evaluate`, scores it against a server-side CSV, and returns the result in the same response. Each successful model evaluation adds a row to `submissions.csv`.

## 1. Set up the environment

Run these commands from the repository root in a POSIX shell. Use Python 3.13 to match the Python series in the Google Colab `2026.10` CPU runtime.

```sh
python3.13 -m venv .venv-colab
. .venv-colab/bin/activate
python -m pip install -r requirements.txt
```

The server pins **scikit-learn 1.6.1**, matching the Colab `2026.10` CPU runtime. In Colab, select it under **Runtime → Change runtime type → Runtime Version**, then run the following cell before training or exporting a model. [Google Colab runtime versions](https://research.google.com/colaboratory/runtime-version-faq.html)

```python
import sklearn

assert sklearn.__version__ == "1.6.1", sklearn.__version__
```

If the check fails, use `%pip install scikit-learn==1.6.1` in the notebook, restart the runtime session, and run the check again before fitting the model. For a load error, compare the training and server Python and package versions using `pip freeze`. Matching scikit-learn addresses one part of Joblib compatibility.

## 2. Configure and launch the server

Start with the included demo data. Keep this terminal open while the server is running.

```sh
export TEST_CSV_PATH="$PWD/demo/test.csv"
export FEATURE_COLUMNS=units,bonus
export TARGET_COLUMN=target
export MAX_UPLOAD_FILES=1
export HOST=127.0.0.1
export PORT=8000

python run_api.py
```

| Setting | What to configure |
| --- | --- |
| `TEST_CSV_PATH` | Required. Path to a UTF-8 test CSV with a header and at least two labeled rows. The selected columns must contain finite numeric values. |
| `FEATURE_COLUMNS` | Required. Comma-separated feature names in the order used during training. The columns can appear in a different order in the CSV. |
| `TARGET_COLUMN` | Required. Name of the column containing the actual values. |
| `MAX_UPLOAD_FILES` | Positive integer. Maximum number of model files per request. Defaults to `1`. |
| `HOST`, `PORT` | Bind address and port. Default to `127.0.0.1` and `8000`. |

The server loads the dataset and settings at startup. Restart it after changing them. Once startup completes, the interactive API documentation is at `http://127.0.0.1:8000/docs`.

Keep the server on a private interface and accept Joblib files only from trusted sources. Loading a Joblib file can execute code on the server.

## 3. Verify with the included demo

In a second terminal, activate `.venv-colab` from the repository root. Generate the sample model from the included `demo/train.csv`. The generated Joblib file is ignored by Git.

```sh
. .venv-colab/bin/activate

python - <<'PY'
import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression

train = pd.read_csv("demo/train.csv")
model = LinearRegression(fit_intercept=False)
model.fit(train[["units", "bonus"]], train["target"])
joblib.dump(model, "demo/dummy-model.joblib")
PY

curl --fail-with-body -sS http://127.0.0.1:8000/evaluate \
  -F 'files=@demo/dummy-model.joblib'

tail -n 1 submissions.csv
```

Expect HTTP 200 with `test_rows: 4`, `r2` around `0.9714`, `mae: 0.25`, and `rmse: 0.5`. The last CSV row should contain `dummy-model.joblib` and the same scores.

## 4. Run with your own data

1. Replace the demo dataset path, feature list, and target column with your own values, then restart the server.
2. Export a fitted, single-target `sklearn.linear_model.LinearRegression` with `joblib.dump(model, "model.joblib")`.
3. Upload it as multipart form data using `-F 'files=@model.joblib'`. To submit a batch, raise `MAX_UPLOAD_FILES` on the server and repeat the `files` field once per model.

`submissions.csv` lives in the directory from which you start the server. Its columns are `filename,r2,mae,rmse`. Keep this file across restarts to preserve history. A successful upload adds one row per model, including repeat submissions. The server discards the uploaded model files after scoring. Failed requests add no rows.

On startup, the server migrates older submission logs to the current columns and preserves the original as `submissions.csv.bak`.

## Optional executable build

With the virtual environment active, run these commands on the target operating system and architecture.

```sh
python -m pip install "pyinstaller>=6.22,<7"
python -m PyInstaller --noconfirm --onefile --name regression-api \
  --hidden-import uvicorn.loops.asyncio \
  --hidden-import uvicorn.protocols.http.h11_impl \
  --hidden-import uvicorn.lifespan.on \
  run_api.py
```

Set the same server variables before starting `./dist/regression-api` on Linux or macOS, or `dist\regression-api.exe` on Windows. Keep the test CSV available at `TEST_CSV_PATH`.
