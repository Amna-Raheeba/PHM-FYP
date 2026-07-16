Predictive PHM System for IT Infrastructure Using AI, Failure Imagination, and Counterfactual Repair Reasoning

Project Overview
This project presents an AI-based Predictive Prognostics and Health Management (PHM) system for engine health monitoring. The system predicts Remaining Useful Life (RUL), estimates failure risk, explains model predictions, and provides counterfactual repair suggestions through an interactive dashboard.

The project was developed using the NASA CMAPSS FD001 benchmark dataset. It is a research prototype designed to demonstrate how predictive maintenance can be combined with explainable AI and decision-support tools.

Problem Statement
Engine failures can cause downtime, safety risks, and expensive maintenance. The goal of this project is to predict engine degradation before failure occurs so that maintenance can be planned in advance.

Dataset
The project uses the NASA CMAPSS FD001 dataset, which is a public benchmark dataset for Remaining Useful Life prediction.

Why this dataset?
- It is publicly available.
- It contains run-to-failure engine degradation data.
- It is widely used in predictive maintenance research.
- It provides sensor readings over multiple cycles.

Methods Used
The following methods were used in this project:
- Random Forest for baseline machine learning comparison.
- LSTM for sequence-based RUL prediction.
- SMOTE for handling class imbalance.
- VAE for synthetic sample generation and failure imagination.
- SHAP for model explainability.
- Counterfactual reasoning for repair suggestion generation.

Workflow
1. Load NASA CMAPSS data.
2. Clean and preprocess the dataset.
3. Calculate Remaining Useful Life (RUL).
4. Apply RUL cap and failure threshold.
5. Handle class imbalance using SMOTE and VAE.
6. Train Random Forest and LSTM models.
7. Evaluate the models using RMSE, MAE, R², precision, recall, F1-score, and AUC.
8. Explain predictions using SHAP.
9. Generate counterfactual repair suggestions.
10. Display results in a Streamlit dashboard.

Results
RUL Prediction
- LSTM RMSE: 14.95
- LSTM MAE: 11.73
- LSTM R²: 0.8705
- Random Forest RMSE: 18.48

Classification
- Precision: 0.927
- Recall: 0.6506
- F1-score: 0.7646
- AUC: 0.9971

Dashboard Features
The Streamlit dashboard includes:
- Home page
- Real-time monitoring
- Counterfactual explanations
- Failure imagination
- Model comparison
- AI assistant

Key Contributions
- Predictive maintenance using NASA CMAPSS FD001.
- Comparison of Random Forest and LSTM.
- Handling class imbalance with SMOTE and VAE.
- Explainable AI using SHAP.
- Counterfactual repair suggestions.
- Interactive dashboard for easy use.

Limitations
This project has some limitations:
- It is tested on benchmark simulation data, not live industrial data.
- It uses only the FD001 subset of NASA CMAPSS.
- Repair suggestions are rule-based and not certified maintenance instructions.
- The system is a prototype and not a fully deployed industrial solution.

Future Work
Future improvements may include:
- Testing on other CMAPSS subsets.
- Applying the system to real industrial or datacenter data.
- Adding live sensor streaming.
- Improving failure detection for sudden failures.
- Validating counterfactual repair suggestions with domain experts.
- Deploying the dashboard in a cloud environment.

Requirements
- Python 3.10+
- pandas
- numpy
- scikit-learn
- tensorflow / keras
- imbalanced-learn
- shap
- streamlit
- matplotlib
- seaborn

Acknowledgements
- NASA CMAPSS dataset.
- Open-source Python libraries used in the project.
- Guidance from academic research in predictive maintenance and explainable AI.

License
This project is for academic and research purposes.
