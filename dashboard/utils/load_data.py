import pandas as pd
import streamlit as st
import os


# ==========================================
# BASE PATHS
# ==========================================

DATA_PATH = "dashboard/dashboard_data"


# ==========================================
# LOAD ALL DATA
# ==========================================

@st.cache_data
def load_all_data():

    data = {}

    # ======================================
    # RANDOM FOREST FILES
    # ======================================

    try:
        data["rf_rul"] = pd.read_csv(
            os.path.join(DATA_PATH, "rf_rul_predictions.csv")
        )
    except:
        data["rf_rul"] = pd.DataFrame()

    try:
        data["rf_failure"] = pd.read_csv(
            os.path.join(DATA_PATH, "rf_failure_prob.csv")
        )
    except:
        data["rf_failure"] = pd.DataFrame()

    try:
        data["rf_classifier_metrics"] = pd.read_csv(
            os.path.join(DATA_PATH, "rf_classifier_metrics.csv")
        )
    except:
        data["rf_classifier_metrics"] = pd.DataFrame()

    try:
        data["rf_rul_metrics"] = pd.read_csv(
            os.path.join(DATA_PATH, "rf_rul_metrics.csv")
        )
    except:
        data["rf_rul_metrics"] = pd.DataFrame()

    try:
        data["cf_rf"] = pd.read_csv(
            os.path.join(DATA_PATH, "cf_with_repair.csv")
        )
    except:
        data["cf_rf"] = pd.DataFrame()
        
    try:
        data["cf_raw"] = pd.read_csv(
            os.path.join(DATA_PATH, "cf_raw.csv")
        )
    except:
        data["cf_raw"] = pd.DataFrame()
    try:
        data["train_failure_labeled"] = pd.read_csv(
            os.path.join(DATA_PATH, "train_failure_labeled.csv")
        )
    except:
        data["train_failure_labeled"] = pd.DataFrame()

    try:
        data["train_smote_balanced"] = pd.read_csv(
            os.path.join(DATA_PATH, "train_smote_balanced.csv")
        )
    except:
        data["train_smote_balanced"] = pd.DataFrame()
    # ======================================
    # LSTM FILES
    # ======================================

    try:
        data["lstm_rul"] = pd.read_csv(
            os.path.join(DATA_PATH, "lstm_rul_predictions.csv")
        )
    except:
        data["lstm_rul"] = pd.DataFrame()

    try:
        data["lstm_failure"] = pd.read_csv(
            os.path.join(DATA_PATH, "lstm_failure_prob.csv")
        )
    except:
        data["lstm_failure"] = pd.DataFrame()

    try:
        data["lstm_regression_metrics"] = pd.read_csv(
            os.path.join(DATA_PATH, "lstm_regression_metrics.csv")
        )
    except:
        data["lstm_regression_metrics"] = pd.DataFrame()

    try:
        data["lstm_classifier_metrics"] = pd.read_csv(
            os.path.join(DATA_PATH, "lstm_classifier_metrics.csv")
        )
    except:
        data["lstm_classifier_metrics"] = pd.DataFrame()

    try:
        data["cf_lstm"] = pd.read_csv(
            os.path.join(DATA_PATH, "lstm_counterfactuals.csv")
        )
    except:
        data["cf_lstm"] = pd.DataFrame()

    # ======================================
    # MAIN TEST DATA
    # ======================================

    try:
        data["test_data"] = pd.read_csv(
            os.path.join(DATA_PATH, "test_with_rul_failure.csv")
        )
    except:
        data["test_data"] = pd.DataFrame()

    return data