# Spam Email Detection with a Single Layer Perceptron

A web app that classifies an email as spam or not spam, and shows which words drove the
decision. The model is a single layer perceptron written from scratch with NumPy, on top
of TF-IDF features.

## Quick start (Windows PowerShell)

    py -m venv .venv
    Set-ExecutionPolicy -Scope Process Bypass
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    py scripts/download_data.py
    $env:PYTHONPATH="src"
    py -m spam_detector.train --data data/raw/enron_spam_data.csv
    py -m streamlit run app/streamlit_app.py

On Linux or macOS: `python3 -m venv .venv && source .venv/bin/activate`, then
`export PYTHONPATH=src` and use `python3` instead of `py`.
Run `$env:PYTHONPATH="src"` again whenever you open a new terminal.

## Features

- Check one email, with example emails and a threshold slider.
- "Why?" chart: the words pushing the score toward spam or not spam.
- Check many emails: upload a CSV and download the results.

## Experiments (run after training)

    py scripts/make_report.py            # training curve, confusion matrix, baseline comparison -> reports/
    py scripts/error_analysis.py         # emails the model gets wrong -> reports/errors.csv
    py scripts/evaluate_external.py data/external   # test on other corpora
    py scripts/cross_corpus.py data/external        # train on a mix of corpora

The files in `data/external/` are CSVs with `subject`, `body` and `label` columns.
They are not committed to Git.

## Tests

    py -m pytest -q

## Structure

    src/spam_detector/   preprocessing, perceptron, training, prediction and explanation
    app/                 Streamlit user interface
    scripts/             data download and experiments
    tests/               unit, integration, system (including a headless app test)
    docs/                SDLC, requirements, design, risks, test log, contributions

## Team workflow
See `CONTRIBUTING.md`. Project board: TODO link.
