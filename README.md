# Linear Regression Setup (From Google Colab)

This project contains your Colab linear regression code adapted for a local Python environment.

## Project Files

- `linear_regression_lab.py`: main script containing all three regression sections.
- `requirements.txt`: Python dependencies.
- `.gitignore`: ignores virtual env and cache files.
- `data/Housing - Housing(1).csv.csv`: optional CSV used by the housing section.

## Create and Activate Virtual Environment (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the Script

```powershell
python linear_regression_lab.py
```

## Dataset Path

The script looks for the housing dataset at:

`data/Housing - Housing(1).csv.csv`

If the file is missing, only that section is skipped and the other regression demos still run.
