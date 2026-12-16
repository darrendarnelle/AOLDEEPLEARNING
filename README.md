# Spam Email Detection with a Single Layer Perceptron

A web app that classifies an email as spam or not spam. The model is a single layer
perceptron written from scratch with NumPy, on top of TF-IDF features.

## Quick start

    python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python scripts/download_data.py
    PYTHONPATH=src python -m spam_detector.train --data data/raw/enron_spam_data.csv
    streamlit run app/streamlit_app.py

On Windows PowerShell, set the path first: `$env:PYTHONPATH="src"`.

## Tests

    python -m pytest -q

## Structure

    src/spam_detector/   preprocessing, perceptron, training, prediction
    app/                 Streamlit user interface
    scripts/             data download
    tests/               unit, integration, system
    docs/                SDLC, requirements, design, risks, test log, contributions

## Team workflow
See `CONTRIBUTING.md`. Project board: TODO link.
