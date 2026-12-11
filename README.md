# HRPredict AI — Interactive Employee Attrition Analytics

A local academic project using the supplied IBM HR Analytics educational CSV, Python, Streamlit, Plotly and scikit-learn. It includes a custom HRPredict shield logo, clickable home brand control, Material navigation icons, website-style sidebar navigation, workforce analytics, three CPU-friendly classifiers, model evaluation, a hypothetical profile simulator and optional Oracle SQL starter scripts.

> The supplied IBM HR dataset is fictional educational data, not real IBM employee records. Do not use this prototype to make decisions about real employees.

## Windows + VS Code quick start

1. Extract the ZIP completely (do not run it from the ZIP preview).
2. In VS Code choose **File → Open Folder** and open the extracted `HRPredict_AI` folder. `app.py` and `requirements.txt` must be visible at the folder's top level.
3. Open **Terminal → New Terminal**.
4. Run:

```powershell
.\run_windows.bat
```

The Windows batch launcher finds Python 3.11, 3.12 or 3.13, creates `.venv`, installs dependencies using the full quoted path to `requirements.txt`, validates the bundled dataset, and starts Streamlit. Keep the terminal open. Open `http://localhost:8501` in your browser. Do not use VS Code's green **Run Python File** button for a Streamlit app.

### Manual Windows setup (if the launcher fails)

Run these commands one at a time from the folder containing `app.py`:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --prefer-binary -r .\requirements.txt
.\.venv\Scripts\python.exe check_setup.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If you have Python 3.12 or 3.13, replace `py -3.11` with `py -3.12` or `py -3.13`. If package installation fails, the computer needs internet access for the first installation.

## Dashboard sections

- **Branded navigation** — custom shield-and-analytics logo, clickable HRPredict AI home control, a matching browser tab icon, and Material icons for each workspace module.
- **Website-style sidebar navigation** — clickable buttons with active-page and hover states (no radio circles).
- **Executive Overview** — workforce KPIs, attrition distribution and aggregate patterns.
- **Workforce Analytics** — department, job role, overtime, tenure, satisfaction and record exploration.
- **AI Model Lab** — Logistic Regression, Random Forest and Hist Gradient Boosting comparison; threshold adjustment; confusion matrix; ROC and precision–recall plots.
- **Prediction Studio** — prediction for a hypothetical employee profile after model training.
- **Model Explainability** — global permutation feature importance.
- **Data Quality & Guide** — data checks and export of the model-ready data.

## Dataset

The CSV is bundled at:

```text
data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv
```

It contains 1,470 records and 35 source columns. The data preparation pipeline removes the target from features, drops the employee identifier and constant fields, and normalizes the `Attrition` target to Yes/No.

## Run on macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python check_setup.py
python -m streamlit run app.py
```

## Oracle SQL

The `oracle/` directory contains starter schema and aggregate analysis scripts. The dashboard does not require Oracle to run; automatic Oracle connectivity is not included in this version.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

## Responsible-use limitation

The data is fictional and suitable for classroom demonstrations only. Model probabilities are estimates, not certainties. Associations and feature importance do not establish causation. Do not use the project for hiring, firing, promotion, discipline or other decisions affecting real people.
