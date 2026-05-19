from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
GRAPHS = ROOT / "graphs"
NOTEBOOKS = ROOT / "notebooks"
OUT = DOCS / "PHM_FYP_Documentation.docx"

BLUE = RGBColor(46, 116, 181)
DARK_BLUE = RGBColor(31, 77, 120)
MUTED = RGBColor(85, 85, 85)


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_width(cell, width_dxa):
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.first_child_found_in("w:tcW")
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(width_dxa))
    tc_w.set(qn("w:type"), "dxa")


def set_table_geometry(table, widths):
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    table.autofit = False
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.first_child_found_in("w:tblW")
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), "9360")
    tbl_w.set(qn("w:type"), "dxa")
    tbl_ind = tbl_pr.first_child_found_in("w:tblInd")
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:w"), "120")
    tbl_ind.set(qn("w:type"), "dxa")
    for row in table.rows:
        for idx, cell in enumerate(row.cells):
            set_cell_width(cell, widths[idx])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def style_doc(doc):
    sec = doc.sections[0]
    sec.top_margin = Inches(1)
    sec.bottom_margin = Inches(1)
    sec.left_margin = Inches(1)
    sec.right_margin = Inches(1)
    sec.header_distance = Inches(0.492)
    sec.footer_distance = Inches(0.492)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10

    title = styles["Title"]
    title.font.name = "Calibri"
    title.font.size = Pt(24)
    title.font.color.rgb = RGBColor(11, 37, 69)
    title.paragraph_format.space_after = Pt(8)

    for name, size, color, before, after in [
        ("Heading 1", 16, BLUE, 16, 8),
        ("Heading 2", 13, BLUE, 12, 6),
        ("Heading 3", 12, DARK_BLUE, 8, 4),
    ]:
        st = styles[name]
        st.font.name = "Calibri"
        st.font.size = Pt(size)
        st.font.color.rgb = color
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(after)


def paragraph(doc, text="", style=None, bold_prefix=None):
    p = doc.add_paragraph(style=style)
    if bold_prefix and text.startswith(bold_prefix):
        r = p.add_run(bold_prefix)
        r.bold = True
        p.add_run(text[len(bold_prefix):])
    else:
        p.add_run(text)
    return p


def bullets(doc, items):
    for item in items:
        doc.add_paragraph(item, style="List Bullet")


def numbered(doc, items):
    for item in items:
        doc.add_paragraph(item, style="List Number")


def heading(doc, text, level=1):
    doc.add_heading(text, level=level)


def caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    r.italic = True
    r.font.size = Pt(9)
    r.font.color.rgb = MUTED


def add_table(doc, headers, rows, widths=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = h
        set_cell_shading(hdr[i], "F2F4F7")
        for p in hdr[i].paragraphs:
            for run in p.runs:
                run.bold = True
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
    if widths:
        set_table_geometry(table, widths)
    paragraph(doc)
    return table


def add_image(doc, rel_path, title):
    path = ROOT / rel_path
    if path.exists():
        doc.add_picture(str(path), width=Inches(5.9))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption(doc, title)


def page_break(doc):
    doc.add_page_break()


def build():
    doc = Document()
    style_doc(doc)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Aircraft Engine Prognostics and Health Management Using AI")
    r.bold = True
    r.font.size = Pt(22)
    r.font.color.rgb = RGBColor(11, 37, 69)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Remaining Useful Life Prediction, Failure Risk Estimation, Explainable AI, Counterfactual Analysis, Repair Suggestions, and Dashboard Visualization")
    r.font.size = Pt(13)
    r.font.color.rgb = MUTED
    paragraph(doc)
    add_table(
        doc,
        ["Field", "Details"],
        [
            ["Project Type", "Final Year Project documentation"],
            ["Dataset", "NASA CMAPSS turbofan engine degradation dataset"],
            ["Prepared By", "[Student Name / Registration No.]"],
            ["Supervisor", "[Supervisor Name]"],
            ["Department", "[Department Name]"],
            ["Institution", "[Institution Name]"],
            ["Session", "[Academic Session]"],
        ],
        [2500, 6860],
    )
    page_break(doc)

    heading(doc, "Project Submission", 1)
    paragraph(doc, "This project report is submitted in partial fulfillment of the requirements for the award of the degree of [Degree Name] in [Department Name], [Institution Name].")
    paragraph(doc, "The work presented in this report describes a research and engineering project for aircraft engine Remaining Useful Life prediction and maintenance decision support using the NASA CMAPSS dataset.")
    page_break(doc)

    heading(doc, "Certificate", 1)
    paragraph(doc, "This is to certify that the project titled \"Aircraft Engine Prognostics and Health Management Using AI\" has been carried out by [Student Name] under the supervision of [Supervisor Name]. The report is based on the student's own implementation and analysis, using publicly available NASA CMAPSS data and locally generated project outputs.")
    paragraph(doc, "Supervisor Signature: __________________________")
    paragraph(doc, "Date: __________________________")
    page_break(doc)

    heading(doc, "Acknowledgment", 1)
    paragraph(doc, "I would like to express sincere gratitude to my supervisor, teachers, department, family, and peers for their guidance and support throughout this project. I also acknowledge NASA for making the CMAPSS turbofan degradation dataset publicly available for research in prognostics and health management.")
    page_break(doc)

    heading(doc, "Abstract", 1)
    paragraph(doc, "Aircraft engine maintenance is a critical area where early prediction of degradation can support safer and more cost-effective decisions. This project develops an AI-based Prognostics and Health Management system for predicting Remaining Useful Life of turbofan engines using the NASA CMAPSS dataset. The system includes preprocessing, feature selection, Random Forest and XGBoost baseline models, an LSTM deep learning model, failure risk estimation derived from predicted RUL, SHAP-based explainability, counterfactual analysis, repair action mapping, and a Streamlit dashboard for visualization.")
    paragraph(doc, "The best RUL prediction result in the current project files is achieved by the LSTM model with RMSE 14.9524, MAE 11.7328, and R2 0.8705. Random Forest and XGBoost baselines achieved RMSE values of approximately 18.48 and 18.69 respectively on FD001. Classification-style evaluation using an RUL threshold reported precision 0.927, recall 0.6506, F1-score 0.7646, and AUC 0.9971. Counterfactual analysis generated 150 candidates with mean validity 1.0. The project is a research prototype and dashboard-based decision support system; it is not claimed as a certified real aircraft deployment.")
    page_break(doc)

    heading(doc, "Table of Contents", 1)
    numbered(doc, [
        "Introduction",
        "Literature Review and Background Study",
        "Requirement Analysis",
        "Methodology and System Design",
        "Implementation",
        "Results and Evaluation",
        "Dashboard and User Interface",
        "Conclusion and Future Work",
        "References",
    ])
    heading(doc, "List of Figures", 1)
    bullets(doc, [
        "RUL prediction scatter plot",
        "LSTM training curve",
        "RF/XGBoost comparison plot",
        "SHAP bar and beeswarm plots",
        "Counterfactual before/after graph",
        "Confusion matrix, ROC curve, and precision-recall curve",
    ])
    heading(doc, "List of Tables", 1)
    bullets(doc, [
        "Dataset subsets",
        "Functional and non-functional requirements",
        "Tools and technologies",
        "Model comparison metrics",
        "Counterfactual quality metrics",
    ])
    page_break(doc)

    heading(doc, "Chapter 1: Introduction", 1)
    heading(doc, "1.1 Background", 2)
    paragraph(doc, "Prognostics and Health Management is an engineering field focused on monitoring equipment condition, estimating degradation, predicting failures, and supporting maintenance planning. In aircraft engines, degradation may appear gradually through changes in sensor readings such as temperature, pressure, airflow, vibration, and operating settings. Instead of waiting for failure, PHM systems estimate how much useful life remains before a component or engine reaches an unsafe condition.")
    heading(doc, "1.2 Problem Statement", 2)
    paragraph(doc, "The problem addressed in this project is the prediction of Remaining Useful Life for aircraft turbofan engines from multivariate time-series sensor data. A useful system should not only output a number, but should also estimate failure risk, explain important sensor contributions, suggest possible feature-level recovery directions through counterfactuals, and present the information in a dashboard that a user can inspect.")
    heading(doc, "1.3 Objectives", 2)
    bullets(doc, [
        "Use the NASA CMAPSS dataset for aircraft engine degradation analysis.",
        "Preprocess sensor data, remove low-value constant sensors, and generate sequence windows.",
        "Train Random Forest and XGBoost baseline models for RUL prediction.",
        "Train an LSTM model to learn temporal degradation patterns.",
        "Derive failure risk categories from predicted RUL thresholds.",
        "Use SHAP for explainable AI and counterfactual analysis for actionable what-if explanations.",
        "Map important feature changes to repair or inspection suggestions.",
        "Develop a Streamlit dashboard for result visualization and engine-level exploration.",
    ])
    heading(doc, "1.4 Scope", 2)
    paragraph(doc, "The scope of the project is limited to research and prototype-level decision support using the NASA CMAPSS dataset. The dashboard visualizes stored model outputs and generated analysis files. It does not use live aircraft sensor streams, certified aviation systems, or real airline operational data.")
    heading(doc, "1.5 Expected Contribution", 2)
    paragraph(doc, "The project combines RUL prediction, risk estimation, explainability, counterfactual reasoning, repair mapping, and visualization in one coherent PHM workflow. The main contribution is the integration of these components into an honest, reproducible final year project system.")

    heading(doc, "Chapter 2: Literature Review and Background Study", 1)
    heading(doc, "2.1 Predictive Maintenance and RUL Prediction", 2)
    paragraph(doc, "Predictive maintenance uses data-driven methods to estimate when maintenance should be performed. RUL prediction is one of its central tasks because it estimates the number of cycles or time units remaining before failure. In turbofan datasets, RUL is commonly modeled as a regression problem using sensor histories.")
    heading(doc, "2.2 NASA CMAPSS Dataset", 2)
    paragraph(doc, "CMAPSS is a simulated turbofan engine degradation dataset widely used in PHM research. It contains multiple subsets with different operating conditions and fault modes. This project primarily trains and evaluates the main workflow on FD001 while also storing comparison outputs for FD002 and FD003. FD004 files are present in the dataset folder and can support future extension.")
    add_table(doc, ["Subset", "Operating Conditions", "Fault Modes", "Project Use"], [
        ["FD001", "One", "One", "Main training and evaluation workflow"],
        ["FD002", "Multiple", "One", "Additional comparison output"],
        ["FD003", "One", "Multiple", "Additional comparison output"],
        ["FD004", "Multiple", "Multiple", "Available in data folder for future extension"],
    ], [1300, 2200, 1900, 3960])
    heading(doc, "2.3 Machine Learning and Deep Learning Methods", 2)
    paragraph(doc, "Random Forest and XGBoost are tree-based regression methods that work well with engineered features such as mean and standard deviation of recent sensor windows. LSTM networks are recurrent deep learning models designed for sequential data. They are suitable for degradation modeling because they can learn temporal relationships across sensor cycles.")
    heading(doc, "2.4 Explainable AI and Counterfactuals", 2)
    paragraph(doc, "Explainable AI helps users understand why a model produced a prediction. SHAP estimates feature contribution values, showing which sensors increased or decreased a model output. Counterfactual explanations ask what minimum feature changes could move an instance toward a desired outcome, such as higher predicted RUL.")
    heading(doc, "2.5 Research Gap", 2)
    paragraph(doc, "Many student projects stop at model accuracy. This project extends the workflow by including explainability, counterfactual analysis, repair suggestion mapping, and a dashboard that connects model outputs to inspection-oriented decision support.")

    heading(doc, "Chapter 3: Requirement Analysis", 1)
    heading(doc, "3.1 Functional Requirements", 2)
    bullets(doc, [
        "Load and preprocess CMAPSS training, testing, and RUL truth files.",
        "Generate LSTM sequences using a 30-cycle time window.",
        "Train and compare RF, XGBoost, and LSTM RUL models.",
        "Calculate regression metrics including RMSE, MAE, R2 where available, and NASA score where generated.",
        "Estimate health status using predicted RUL thresholds.",
        "Generate SHAP visualizations and counterfactual explanations.",
        "Display dashboard pages for overview, RUL prediction, failure risk, counterfactuals, repairs, engine explorer, and sensor analytics.",
    ])
    heading(doc, "3.2 Non-Functional Requirements", 2)
    bullets(doc, [
        "Reproducibility through saved datasets, trained models, metrics, and plots.",
        "Interpretability through SHAP plots and counterfactual output tables.",
        "Usability through a Streamlit dashboard with filters and visual charts.",
        "Honesty by clearly stating dataset limitations and avoiding deployment claims.",
        "Maintainability through separated notebooks, data outputs, models, graphs, and dashboard code.",
    ])
    heading(doc, "3.3 Tools and Technologies", 2)
    add_table(doc, ["Category", "Tools"], [
        ["Language", "Python"],
        ["Data processing", "Pandas, NumPy, Scikit-learn"],
        ["Models", "Random Forest, XGBoost, TensorFlow/Keras LSTM"],
        ["Explainability", "SHAP"],
        ["Counterfactuals", "DiCE-style counterfactual workflow and generated CSV outputs"],
        ["Visualization", "Matplotlib, Seaborn, Plotly"],
        ["Dashboard", "Streamlit"],
        ["Storage", "CSV, NPY, PKL, Keras model files"],
    ], [2200, 7160])

    heading(doc, "Chapter 4: Methodology and System Design", 1)
    heading(doc, "4.1 Dataset Preparation", 2)
    paragraph(doc, "Raw CMAPSS text files are loaded and converted into structured columns containing engine ID, time cycle, operating settings, and sensor readings. RUL labels are calculated from each engine's final cycle in the training data and read from the official RUL files for test data.")
    heading(doc, "4.2 Feature Selection and Scaling", 2)
    paragraph(doc, "The preprocessing script drops sensors s_1, s_5, s_6, s_10, s_16, s_18, and s_19 because they are treated as low-variance or unhelpful in FD001. It also drops setting_3. The retained features are setting_1, setting_2, and selected sensors from s_2 to s_21. MinMaxScaler is fitted only on training data and then applied to test data to avoid test leakage.")
    heading(doc, "4.3 Sequence and Flat Feature Generation", 2)
    paragraph(doc, "For the LSTM model, each training example is a sliding 30-cycle sequence with shape samples by 30 timesteps by features. For the tree models, each window is converted into flat features using mean and standard deviation values. Engine IDs are saved with both sequence and flat arrays so validation can be performed by engine rather than random overlapping windows.")
    heading(doc, "4.4 Model Training Pipeline", 2)
    numbered(doc, [
        "Load cleaned CMAPSS files.",
        "Calculate RUL labels and failure labels.",
        "Scale selected features.",
        "Create 30-cycle LSTM sequences and flat RF/XGBoost features.",
        "Train RF and XGBoost baselines.",
        "Train LSTM with engine-based validation and early stopping.",
        "Evaluate on test engines using true RUL labels.",
        "Save predictions, metrics, trained models, SHAP files, counterfactuals, and plots.",
        "Visualize outputs in the dashboard.",
    ])
    heading(doc, "4.5 Failure Risk Estimation", 2)
    paragraph(doc, "Failure risk is derived from predicted RUL rather than from a separately certified failure classifier. In the dashboard, RUL values less than or equal to 30 cycles are treated as Critical, values up to 50 cycles are treated as Warning, and higher values are treated as Healthy. A risk score is calculated from clipped predicted RUL relative to a cap of 125 cycles.")
    heading(doc, "4.6 System Architecture", 2)
    paragraph(doc, "The system architecture consists of data ingestion, preprocessing, model training, evaluation, explainability, counterfactual reasoning, repair mapping, and dashboard visualization layers. The dashboard reads saved CSV, NPY, model-output, and graph artifacts instead of directly retraining models at runtime.")
    add_table(doc, ["Layer", "Responsibility"], [
        ["Data Layer", "CMAPSS files, cleaned CSVs, final outputs, and metrics"],
        ["Preprocessing Layer", "Feature selection, scaling, RUL labels, sequence windows"],
        ["Model Layer", "RF, XGBoost, and LSTM prediction models"],
        ["Explanation Layer", "SHAP values and plots"],
        ["Counterfactual Layer", "What-if feature changes and repair mapping"],
        ["Dashboard Layer", "Streamlit pages and Plotly visualizations"],
    ], [2200, 7160])

    heading(doc, "Chapter 5: Implementation", 1)
    heading(doc, "5.1 Important Code Logic", 2)
    paragraph(doc, "Only the important implementation ideas are included here. Complete files are kept in the project repository.")
    heading(doc, "5.2 RUL Labeling", 2)
    paragraph(doc, "For training data, RUL is calculated as the difference between an engine's maximum cycle and the current cycle. For test data, the official RUL file gives the true RUL after the final observed cycle.")
    heading(doc, "5.3 LSTM Architecture", 2)
    paragraph(doc, "The LSTM model uses a Bidirectional LSTM layer with 128 units, dropout, batch normalization, a second LSTM layer with 64 units, dense layers, and a final linear output neuron for RUL regression. The model uses Adam optimizer and Huber loss.")
    heading(doc, "5.4 Dashboard Key Logic", 2)
    paragraph(doc, "The dashboard defines threshold constants FAILURE_THRESHOLD = 30, WARNING_THRESHOLD = 50, and RUL_CAP = 125. It computes health status from predicted RUL, derives risk score, displays regression and classification metrics, shows SHAP contribution charts, and provides counterfactual repair suggestions.")
    heading(doc, "5.5 Repair Mapping", 2)
    paragraph(doc, "Repair suggestions are mapped from changed or important features to readable inspection actions. For example, s_4 maps to turbine performance inspection, s_9 maps to fuel delivery inspection, s_15 maps to lubrication system checks, and s_20 maps to vibration-level checks. These are project-level recommendation mappings and should be treated as decision-support suggestions, not certified maintenance orders.")

    heading(doc, "Chapter 6: Results and Evaluation", 1)
    heading(doc, "6.1 Regression Results", 2)
    add_table(doc, ["Model", "RMSE", "MAE", "R2 / NASA Score"], [
        ["LSTM", "14.9524", "11.7328", "R2 = 0.8705"],
        ["Random Forest", "18.4839", "13.6428", "NASA = 678.2707"],
        ["XGBoost", "18.6943", "13.3874", "NASA = 834.0969"],
    ], [2200, 1700, 1700, 3760])
    paragraph(doc, "The LSTM model achieved the best RMSE and MAE among the stored project results, indicating that temporal sequence modeling improved RUL prediction compared with the tree-based baselines.")
    add_image(doc, "graphs/04_lstm_scatter.png", "Figure 1: LSTM predicted vs actual RUL")
    add_image(doc, "graphs/04_lstm_training.png", "Figure 2: LSTM training curve")
    add_image(doc, "graphs/03_rf_xgb_scatter.png", "Figure 3: Random Forest and XGBoost prediction comparison")
    heading(doc, "6.2 Multi-Dataset Comparison", 2)
    add_table(doc, ["Dataset", "RF RMSE", "XGB RMSE", "LSTM RMSE", "LSTM MAE"], [
        ["FD001", "18.4839", "18.6943", "14.33", "Not stored in same file"],
        ["FD002", "31.0958", "30.3889", "28.1485", "18.5532"],
        ["FD003", "18.2085", "18.3714", "14.9920", "11.0691"],
    ], [1400, 1800, 1800, 1800, 2560])
    heading(doc, "6.3 Failure Risk Metrics", 2)
    add_table(doc, ["Metric", "Value"], [
        ["Precision", "0.927"],
        ["Recall", "0.6506"],
        ["F1-score", "0.7646"],
        ["AUC", "0.9971"],
    ], [2500, 6860])
    paragraph(doc, "These metrics are classification-style results based on a failure threshold. They should be interpreted as threshold-based risk evaluation, not proof of an independently deployed failure classifier.")
    add_image(doc, "graphs/09_confusion_matrix.png", "Figure 4: Confusion matrix")
    add_image(doc, "graphs/09_roc_curve.png", "Figure 5: ROC curve")
    add_image(doc, "graphs/09_pr_curve.png", "Figure 6: Precision-recall curve")
    heading(doc, "6.4 Explainability Results", 2)
    paragraph(doc, "SHAP plots were generated to show which features contributed most strongly to the model output. These plots support interpretability by connecting predictions to sensor and operating-setting behavior.")
    add_image(doc, "graphs/06_shap_bar.png", "Figure 7: SHAP global feature importance")
    add_image(doc, "graphs/06_shap_beeswarm.png", "Figure 8: SHAP beeswarm explanation")
    heading(doc, "6.5 Counterfactual Results", 2)
    add_table(doc, ["Metric", "Value"], [
        ["Validity mean", "1.0"],
        ["Proximity mean", "0.022892"],
        ["Sparsity mean", "2.5533"],
        ["Diversity mean", "0.26515"],
        ["Total counterfactuals", "150"],
    ], [3000, 6360])
    paragraph(doc, "The counterfactual output suggests feature changes that could move selected cases toward improved predicted RUL. These changes are interpreted as explanation and repair-planning signals, not as physically guaranteed interventions.")
    add_image(doc, "graphs/08_before_after.png", "Figure 9: Counterfactual before/after comparison")
    add_image(doc, "graphs/08_cf_quality.png", "Figure 10: Counterfactual quality plot")

    heading(doc, "Chapter 7: Dashboard and User Interface", 1)
    paragraph(doc, "The dashboard is implemented in Streamlit and organizes the project outputs into user-facing pages. It is designed for exploration of saved predictions, metrics, risk status, explanations, counterfactuals, repair actions, and sensor analytics.")
    heading(doc, "7.1 Dashboard Pages", 2)
    bullets(doc, [
        "Overview: summary of project-level KPIs and current output files.",
        "RUL Prediction: true vs predicted RUL, error view, and downloadable prediction table.",
        "Failure Risk: critical/warning/healthy status, confusion matrix, and risk worklist.",
        "Counterfactual Analysis: selected cases, feature changes, RUL gain, and quality measures.",
        "Repair Actions: repair mapping, priority levels, and aggregate RUL recovery estimates.",
        "Engine Explorer: single-engine prediction, risk score, SHAP signals, and sensor timeline.",
        "Sensor Analytics: sensor correlations, degradation views, and generated EDA assets.",
    ])
    heading(doc, "7.2 Dashboard Design Note", 2)
    paragraph(doc, "The dashboard does not claim real-time aircraft monitoring. It visualizes the saved outputs generated from the NASA CMAPSS data and the project's trained models.")

    heading(doc, "Chapter 8: Conclusion and Future Work", 1)
    heading(doc, "8.1 Conclusion", 2)
    paragraph(doc, "This project successfully developed a complete AI-based PHM prototype for aircraft engine RUL prediction using the NASA CMAPSS dataset. The workflow includes preprocessing, baseline machine learning models, an LSTM model, threshold-based failure risk estimation, SHAP explainability, counterfactual analysis, repair suggestion mapping, and dashboard visualization. The best stored result is the LSTM model with RMSE 14.9524, MAE 11.7328, and R2 0.8705.")
    heading(doc, "8.2 Limitations", 2)
    bullets(doc, [
        "The dataset is simulated NASA CMAPSS data, not live airline or manufacturer data.",
        "Failure risk is derived from predicted RUL thresholds and risk-score transformation.",
        "Repair suggestions are feature-to-action mappings and require domain validation.",
        "The dashboard is a research prototype and has not been deployed as an aviation-certified system.",
        "FD004 is present in the data folder but the current stored comparison table focuses on FD001, FD002, and FD003.",
    ])
    heading(doc, "8.3 Future Work", 2)
    bullets(doc, [
        "Use real-time sensor streams after proper system integration and safety validation.",
        "Train and evaluate a dedicated failure classifier in addition to RUL-derived risk.",
        "Extend evaluation across all CMAPSS subsets including FD004.",
        "Improve counterfactual physical constraints with expert rules.",
        "Deploy the dashboard on cloud infrastructure for controlled access.",
        "Add model monitoring, drift detection, and retraining workflows.",
        "Validate repair suggestions with aerospace maintenance domain experts.",
    ])

    heading(doc, "References", 1)
    numbered(doc, [
        "A. Saxena and K. Goebel, Turbofan Engine Degradation Simulation Data Set, NASA Ames Prognostics Data Repository.",
        "A. Saxena, K. Goebel, D. Simon, and N. Eklund, Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation.",
        "S. Hochreiter and J. Schmidhuber, Long Short-Term Memory, Neural Computation, 1997.",
        "T. Chen and C. Guestrin, XGBoost: A Scalable Tree Boosting System, KDD, 2016.",
        "L. Breiman, Random Forests, Machine Learning, 2001.",
        "S. Lundberg and S. Lee, A Unified Approach to Interpreting Model Predictions, NeurIPS, 2017.",
        "R. Mothilal, A. Sharma, and C. Tan, Explaining Machine Learning Classifiers through Diverse Counterfactual Explanations, FAT*, 2020.",
        "Project files in D:\\PHM-FYP including notebooks, dashboard code, metrics CSV files, trained models, and generated graphs.",
    ])

    doc.core_properties.title = "Aircraft Engine PHM Using AI"
    doc.core_properties.subject = "Final Year Project Documentation"
    doc.core_properties.author = "PHM-FYP"
    doc.save(OUT)
    return OUT


if __name__ == "__main__":
    print(build())
