# Store Sales Forecasting with LSTM

This project predicts future store sales with a trained LSTM model and a Streamlit app.

## Project Structure

```text
.
+-- app.py
+-- data/
|   +-- store_sales.csv
+-- models/
|   +-- lstm_model.pkl
|   +-- lstm_model_sorted.pkl
|   +-- scaler_X.pkl
|   +-- scaler_X_sorted.pkl
|   +-- scaler_y.pkl
|   +-- scaler_y_sorted.pkl
+-- notebooks/
|   +-- lstm_project.ipynb
|   +-- lstm_project with sort.ipynb
+-- README.md
+-- requirements.txt
```

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the App

```bash
streamlit run app.py
```

The app loads `data/store_sales.csv`, uses the saved model artifacts from `models/`, and displays a sales forecast chart plus a forecast table.

## Notes

- `app.py` is the main Streamlit entry point.
- `notebooks/` contains the training and experimentation notebooks.
- `models/` contains the trained LSTM models and scalers.
- The sorted model is selected by default because it was trained after sorting the source data by date.
