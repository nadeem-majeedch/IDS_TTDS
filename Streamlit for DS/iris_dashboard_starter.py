"""Iris Data Science and Machine Learning Dashboard — STUDENT STARTER.

This is the lab starter version of iris_dashboard.py. Three code parts are
missing. Complete the TODOs and test each page as you go:

    TODO 1 — Cleaning    : prepare_data()
    TODO 2 — Training    : train_and_evaluate_models()
    TODO 3 — Prediction  : show_prediction()

Run the starter from the project folder with:

    streamlit run iris_dashboard_starter.py

The other pages already work. Until TODO 1 is complete, they use the raw
dataset and show a short starter note.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier


# ---------------------------------------------------------------------------
# 1. Page configuration and shared settings
# ---------------------------------------------------------------------------

# set_page_config() must be the first Streamlit command in the app.
st.set_page_config(
    page_title="Iris Data Science and Machine Learning Dashboard",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded",
)

FEATURE_COLUMNS = [
    "SepalLengthCm",
    "SepalWidthCm",
    "PetalLengthCm",
    "PetalWidthCm",
]
TARGET_COLUMN = "Species"
REQUIRED_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]

FEATURE_LABELS = {
    "SepalLengthCm": "Sepal Length",
    "SepalWidthCm": "Sepal Width",
    "PetalLengthCm": "Petal Length",
    "PetalWidthCm": "Petal Width",
}

SPECIES_ORDER = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
SPECIES_COLORS = {
    "Iris-setosa": "#2563EB",
    "Iris-versicolor": "#D97706",
    "Iris-virginica": "#0E7490",
}

MODEL_NAMES = ["Decision Tree", "KNN", "Logistic Regression"]
MODEL_COLORS = {
    "Decision Tree": "#2563EB",
    "KNN": "#D97706",
    "Logistic Regression": "#0E7490",
}
MODEL_CODE = {
    "Decision Tree": "DecisionTreeClassifier(random_state=42)",
    "KNN": "KNeighborsClassifier(n_neighbors=5)",
    "Logistic Regression": "LogisticRegression(max_iter=200)",
}
MODEL_DESCRIPTIONS = {
    "Decision Tree": "Learns a small set of if/else rules from the training data.",
    "KNN": "Looks at the 5 nearest training flowers and takes a majority vote.",
    "Logistic Regression": "Draws linear boundaries between species and gives probabilities.",
}

PAGE_NAMES = [
    "Home Dashboard",
    "Dataset Explorer",
    "Data Cleaning and Preprocessing",
    "Exploratory Data Analysis",
    "Data Visualization",
    "Machine Learning",
    "Model Evaluation",
    "Model Comparison",
    "Iris Prediction",
    "About and Learning Guide",
]
MODEL_PAGES = [
    "Machine Learning",
    "Model Evaluation",
    "Model Comparison",
    "Iris Prediction",
]

WORKFLOW_HTML = """
<div class="workflow">
  <div class="wf-step"><span>1</span>Load &amp; Validate</div>
  <div class="wf-arrow">→</div>
  <div class="wf-step"><span>2</span>Explore</div>
  <div class="wf-arrow">→</div>
  <div class="wf-step"><span>3</span>Clean</div>
  <div class="wf-arrow">→</div>
  <div class="wf-step"><span>4</span>EDA &amp; Charts</div>
  <div class="wf-arrow">→</div>
  <div class="wf-step"><span>5</span>Split Data</div>
  <div class="wf-arrow">→</div>
  <div class="wf-step"><span>6</span>Train Models</div>
  <div class="wf-arrow">→</div>
  <div class="wf-step"><span>7</span>Evaluate</div>
  <div class="wf-arrow">→</div>
  <div class="wf-step"><span>8</span>Predict</div>
</div>
"""

CUSTOM_CSS = """
<style>
  html, body, [class*="css"] { font-family: "Segoe UI", Arial, sans-serif; }
  .stApp { background: #F7F9FC; }
  .block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1400px; }
  [data-testid="stToolbar"] { display: none; }
  h1 { color: #0B1F3A; letter-spacing: -0.02em; }
  h2, h3 { color: #0B1F3A; }
  .hero-sub { color: #475569; font-size: 1.12rem; margin-top: -0.35rem; margin-bottom: 1.1rem; }

  /* Sidebar */
  section[data-testid="stSidebar"] { background: #0B1F3A; }
  section[data-testid="stSidebar"] * { color: #E2E8F0; }
  section[data-testid="stSidebar"] .stRadio label { padding: 0.18rem 0.35rem; border-radius: 0.35rem; }
  section[data-testid="stSidebar"] .stRadio label:hover { background: rgba(255, 255, 255, 0.08); }

  /* Metric cards */
  [data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #DCE5EE;
    border-radius: 0.65rem;
    padding: 0.85rem 1rem;
    box-shadow: 0 1px 2px rgba(11, 31, 58, 0.04);
  }
  [data-testid="stMetricLabel"] { color: #475569; }

  /* Tabs and primary buttons use the dashboard teal */
  [data-testid="stTab"] { border-radius: 0.4rem 0.4rem 0 0; padding: 0.35rem 0.8rem; }
  [data-testid="stTab"]:hover { background: #EEF3F8; }
  [data-testid="stTab"][aria-selected="true"] { background: #E0F2FE !important; color: #0B4A6F !important; font-weight: 600; }
  [data-testid="stTab"] .react-aria-SelectionIndicator { background-color: #0E7490 !important; }
  button[kind="primary"], button[data-testid="stBaseButton-primary"] {
    background-color: #0E7490 !important;
    border-color: #0E7490 !important;
  }
  button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {
    background-color: #0B5F75 !important;
    border-color: #0B5F75 !important;
  }
  button[kind="primary"] p, button[data-testid="stBaseButton-primary"] p { color: #FFFFFF !important; }

  /* Workflow strip */
  .workflow { display: flex; flex-wrap: wrap; gap: 0.28rem; align-items: stretch; margin: 0.5rem 0 0.3rem; }
  .wf-step {
    flex: 1 1 88px;
    background: #FFFFFF;
    border: 1px solid #DCE5EE;
    border-top: 3px solid #0E7490;
    border-radius: 0.5rem;
    padding: 0.42rem 0.45rem;
    font-size: 0.71rem;
    color: #0B1F3A;
    font-weight: 600;
    line-height: 1.22;
  }
  .wf-step span {
    display: inline-block;
    background: #E0F2FE;
    color: #0B4A6F;
    border-radius: 999px;
    padding: 0 0.28rem;
    margin-right: 0.22rem;
    font-size: 0.64rem;
  }
  .wf-arrow { color: #0E7490; font-weight: 700; font-size: 0.8rem; align-self: center; }
</style>
"""


def apply_custom_css():
    """Add a small amount of CSS for the sidebar, cards, and workflow strip."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 2. Dataset loading and preprocessing
# ---------------------------------------------------------------------------


def make_fallback_dataset():
    """Return the Iris dataset from Scikit-learn with the same column names."""
    iris_bundle = load_iris(as_frame=True)
    data = iris_bundle.data.copy()
    data.columns = FEATURE_COLUMNS
    data[TARGET_COLUMN] = [
        f"Iris-{name}" for name in iris_bundle.target_names[iris_bundle.target]
    ]
    return data[REQUIRED_COLUMNS].copy()


@st.cache_data
def load_dataset():
    """Load Iris.csv when it is valid; otherwise use Scikit-learn's Iris data.

    Returns:
        raw_data: table with the four features and Species, before cleaning.
        source: short text that clearly names the data source.
        notes: list of messages about fallback or loading problems.
    """
    notes = []
    csv_path = Path(__file__).resolve().parent / "Iris.csv"

    if csv_path.exists():
        try:
            try:
                data = pd.read_csv(csv_path)
            except UnicodeDecodeError:
                data = pd.read_csv(csv_path, encoding="latin-1")

            data.columns = [str(column).strip() for column in data.columns]

            # Remove unnecessary index columns such as Id or Unnamed: 0.
            index_columns = [
                column
                for column in data.columns
                if column.lower() == "id" or column.lower().startswith("unnamed")
            ]
            data = data.drop(columns=index_columns)

            missing_columns = [
                column for column in REQUIRED_COLUMNS if column not in data.columns
            ]
            if missing_columns:
                notes.append(
                    "Iris.csv is missing these required columns: "
                    + ", ".join(missing_columns)
                    + ". Using the Scikit-learn dataset instead."
                )
            else:
                data = data[REQUIRED_COLUMNS].copy()
                for column in FEATURE_COLUMNS:
                    data[column] = pd.to_numeric(data[column], errors="coerce")
                data[TARGET_COLUMN] = (
                    data[TARGET_COLUMN].astype("string").str.strip()
                )
                data[TARGET_COLUMN] = data[TARGET_COLUMN].replace("", pd.NA)

                valid = data.dropna(subset=REQUIRED_COLUMNS).drop_duplicates()
                species_found = sorted(valid[TARGET_COLUMN].unique().tolist())
                enough_rows = len(valid) >= 20
                expected_species = set(species_found) == set(SPECIES_ORDER)
                enough_per_species = (
                    len(species_found) > 0
                    and valid[TARGET_COLUMN].value_counts().min() >= 2
                )

                if enough_rows and expected_species and enough_per_species:
                    return (
                        data.reset_index(drop=True),
                        "Local CSV file: Iris.csv (Kaggle Iris Flower dataset)",
                        notes,
                    )

                notes.append(
                    "Iris.csv does not contain enough valid rows or the expected "
                    "three species labels for training. Using the Scikit-learn "
                    "dataset instead."
                )
        except Exception:
            notes.append(
                "Iris.csv could not be read. Using the Scikit-learn dataset instead."
            )
    else:
        notes.append(
            "Iris.csv was not found in the project folder. Using the built-in "
            "Iris dataset from Scikit-learn instead."
        )

    return (
        make_fallback_dataset(),
        "Scikit-learn built-in Iris dataset (fallback)",
        notes,
    )


def prepare_data(raw_data):
    """Clean the data for analysis and model training.

    Steps: coerce features to numbers, remove rows with missing required
    values, remove duplicate rows, and reset the row index.
    """
    # TODO 1: Clean the data for analysis and training.
    #
    # 1. Make a copy of raw_data.
    # 2. Convert the four feature columns to numbers with
    #    pd.to_numeric(..., errors="coerce").
    # 3. Clean the Species column: convert to string, strip spaces, and
    #    replace empty text with pd.NA.
    # 4. Remove rows with missing values in REQUIRED_COLUMNS.
    # 5. Remove duplicate rows.
    # 6. Convert the feature columns to float and Species to str.
    # 7. Return the clean table with reset_index(drop=True).
    raise NotImplementedError("TODO 1: Complete prepare_data().")


def species_counts_table(data):
    """Return species counts and percentages in a fixed, readable order."""
    counts = (
        data[TARGET_COLUMN]
        .value_counts()
        .reindex(SPECIES_ORDER)
        .fillna(0)
        .astype(int)
    )
    total = max(len(data), 1)
    percentages = counts / total * 100
    return pd.DataFrame(
        {
            "Species": SPECIES_ORDER,
            "Count": counts.values,
            "Percentage": [f"{value:.1f}%" for value in percentages.values],
        }
    )


def get_slider_range(series):
    """Return low, high, and default values for a 0.1 cm slider."""
    low = float(np.floor(series.min() * 10) / 10)
    high = float(np.ceil(series.max() * 10) / 10)
    default = float(round(float(series.median()), 1))
    default = min(max(default, low), high)
    return low, high, default


# ---------------------------------------------------------------------------
# 3. Model training and evaluation (cached once per app session)
# ---------------------------------------------------------------------------


@st.cache_resource
def train_and_evaluate_models():
    """Train the three models on the same split and calculate all metrics."""
    raw_data, _source, _notes = load_dataset()
    clean_data = prepare_data(raw_data)
    if clean_data.empty:
        raise ValueError("No usable rows remain after cleaning.")

    # X holds the four measurements. y will hold the encoded species labels.
    X = clean_data[FEATURE_COLUMNS].copy()

    # TODO 2a: Encode the species labels.
    # Use LabelEncoder to create these two values:
    #   encoder   -> the fitted LabelEncoder
    #   y_encoded -> the encoded labels for clean_data[TARGET_COLUMN]
    encoder = None
    y_encoded = None
    if encoder is None or y_encoded is None:
        raise NotImplementedError(
            "TODO 2a: Encode the target labels with LabelEncoder."
        )

    # TODO 2b: Split the data into training and testing sets.
    # Use train_test_split with test_size=0.2, random_state=42,
    # and stratify=y_encoded.
    X_train = X_test = y_train = y_test = None
    if X_train is None or X_test is None or y_train is None or y_test is None:
        raise NotImplementedError(
            "TODO 2b: Split X and y_encoded with train_test_split."
        )

    # TODO 2c: Create the three models with these exact settings.
    # "Decision Tree"       -> DecisionTreeClassifier(random_state=42)
    # "KNN"                 -> KNeighborsClassifier(n_neighbors=5)
    # "Logistic Regression" -> LogisticRegression(max_iter=200)
    models = {}
    if not models:
        raise NotImplementedError(
            "TODO 2c: Create the Decision Tree, KNN, and Logistic Regression models."
        )

    class_ids = list(range(len(encoder.classes_)))
    results = {}

    for model_name in MODEL_NAMES:
        model = models[model_name]
        # TODO 2d: Train this model on the training set and predict the test set.
        # Store the predicted encoded labels in y_pred.
        y_pred = None
        if y_pred is None:
            raise NotImplementedError(
                "TODO 2d: Fit with model.fit(X_train, y_train) and predict "
                "with y_pred = model.predict(X_test)."
            )

        accuracy = float(accuracy_score(y_test, y_pred))
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average="macro", zero_division=0
        )
        matrix = confusion_matrix(y_test, y_pred, labels=class_ids)

        report_dict = classification_report(
            y_test,
            y_pred,
            labels=class_ids,
            target_names=list(encoder.classes_),
            output_dict=True,
            zero_division=0,
        )
        report = pd.DataFrame(report_dict).transpose()
        report.index.name = "Class or average"
        report = report.rename(
            columns={
                "precision": "Precision",
                "recall": "Recall",
                "f1-score": "F1-score",
                "support": "Support",
            }
        )
        report["Precision"] = report["Precision"].astype(float).round(2)
        report["Recall"] = report["Recall"].astype(float).round(2)
        report["F1-score"] = report["F1-score"].astype(float).round(2)
        report["Support"] = report["Support"].round(0).astype(int)

        results[model_name] = {
            "accuracy": accuracy,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "y_pred": y_pred,
            "y_pred_labels": encoder.inverse_transform(y_pred),
            "confusion_matrix": matrix,
            "report": report,
        }

    comparison = pd.DataFrame(
        [
            {
                "Model": model_name,
                "Accuracy": results[model_name]["accuracy"],
                "Precision": results[model_name]["precision"],
                "Recall": results[model_name]["recall"],
                "F1-score": results[model_name]["f1"],
            }
            for model_name in MODEL_NAMES
        ]
    )

    return {
        "clean_data": clean_data,
        "encoder": encoder,
        "X": X,
        "y_encoded": y_encoded,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_test_labels": encoder.inverse_transform(y_test),
        "models": models,
        "results": results,
        "comparison": comparison,
    }


def get_model_bundle():
    """Return the trained models, or show a friendly error and return None."""
    try:
        return train_and_evaluate_models()
    except NotImplementedError as error:
        st.warning(f"Starter mode: {error}")
        st.info(
            "This page needs the model training code. Complete TODO 1 and "
            "TODO 2 in `iris_dashboard_starter.py`, then reload the page."
        )
        if "TODO 1" in str(error):
            st.caption(
                "Start with `prepare_data()` because training uses the cleaned data."
            )
        return None
    except Exception as error:
        st.error(
            "The machine learning models could not be trained. "
            "Please check the dataset and try again."
        )
        with st.expander("Technical details (for debugging)"):
            st.code(f"{type(error).__name__}: {error}", language="text")
        return None


# ---------------------------------------------------------------------------
# 4. Chart helpers
# ---------------------------------------------------------------------------


def show_chart(fig, explanation):
    """Display a Matplotlib figure with a short explanation and close it."""
    st.pyplot(fig)
    if explanation:
        st.caption("How to read this chart: " + explanation)
    plt.close(fig)


def make_species_bar_figure(counts, horizontal=False, title="Species Distribution"):
    """Create a bar chart of species counts with count and percent labels."""
    counts = counts.reindex(SPECIES_ORDER).fillna(0).astype(int)
    total = max(int(counts.sum()), 1)
    colors = [SPECIES_COLORS[species] for species in counts.index]

    if horizontal:
        fig, ax = plt.subplots(figsize=(6.6, 3.7))
        bars = ax.barh(counts.index, counts.values, color=colors, height=0.58)
        for bar, value in zip(bars, counts.values):
            ax.text(
                value + max(counts.max(), 1) * 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"{value} ({value / total * 100:.1f}%)",
                va="center",
                fontsize=9.5,
                color="#0B1F3A",
            )
        ax.set_xlim(0, max(counts.max(), 1) * 1.28)
        ax.invert_yaxis()
        ax.set_xlabel("Number of flowers")
        ax.set_ylabel("Species")
    else:
        fig, ax = plt.subplots(figsize=(6.6, 4.0))
        bars = ax.bar(counts.index, counts.values, color=colors, width=0.6)
        for bar, value in zip(bars, counts.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + max(counts.max(), 1) * 0.02,
                f"{value} ({value / total * 100:.1f}%)",
                ha="center",
                fontsize=9.5,
                color="#0B1F3A",
            )
        ax.set_ylim(0, max(counts.max(), 1) * 1.22)
        ax.set_xlabel("Species")
        ax.set_ylabel("Number of flowers")

    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    fig.tight_layout()
    return fig


def make_correlation_heatmap(corr, title):
    """Create an annotated seaborn heatmap for a correlation matrix."""
    labels = [FEATURE_LABELS[column] for column in corr.columns]
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "Correlation", "shrink": 0.85},
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Feature")
    ax.set_ylabel("Feature")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    return fig


def make_confusion_matrix_figure(matrix, labels, title):
    """Create a seaborn heatmap for a confusion matrix."""
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        linewidths=0.6,
        linecolor="white",
        annot_kws={"size": 12},
        ax=ax,
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Predicted species")
    ax.set_ylabel("Actual species")
    plt.setp(ax.get_xticklabels(), rotation=12, ha="right")
    fig.tight_layout()
    return fig


def make_metric_bar_figure(comparison, metric):
    """Create a bar chart that compares one metric across the three models."""
    models = comparison["Model"].tolist()
    values = comparison[metric].to_numpy() * 100
    colors = [MODEL_COLORS[model] for model in models]
    display_names = [
        model.replace("Decision Tree", "Decision\nTree").replace(
            "Logistic Regression", "Logistic\nRegression"
        )
        for model in models
    ]

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    bars = ax.bar(range(len(models)), values, color=colors, width=0.6)
    ax.set_title(f"{metric} Comparison", fontsize=12.5, fontweight="bold", pad=8)
    ax.set_xlabel("Model")
    ax.set_ylabel(f"{metric} (%)")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(display_names)
    ax.set_ylim(0, 110)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1.5,
            f"{value:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#0B1F3A",
        )
    fig.tight_layout()
    return fig


def make_probability_figure(probabilities, labels, model_name):
    """Create a horizontal bar chart of class probabilities as percentages."""
    percentages = probabilities * 100
    colors = [SPECIES_COLORS.get(label, "#0E7490") for label in labels]
    fig, ax = plt.subplots(figsize=(5.8, 3.3))
    bars = ax.barh(labels, percentages, color=colors, height=0.55)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_title(
        f"Class Probabilities — {model_name}", fontsize=12, fontweight="bold", pad=8
    )
    ax.set_xlabel("Probability (%)")
    ax.set_ylabel("Species")
    for bar, value in zip(bars, percentages):
        ax.text(
            value + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}%",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#0B1F3A",
        )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 5. Home Dashboard
# ---------------------------------------------------------------------------


def show_home(raw_data, clean_data, dataset_source, load_notes):
    """Show the landing page with metrics, overview, chart, and workflow."""
    st.title("Iris Data Science and Machine Learning Dashboard")
    st.markdown(
        '<p class="hero-sub">Explore Data, Visualize Relationships, Train Models, '
        'and Predict Iris Species.</p>',
        unsafe_allow_html=True,
    )

    for note in load_notes:
        st.warning(note)
    st.info(f"**Dataset source:** {dataset_source}")
    st.write(
        "Welcome! This dashboard follows a complete basic Data Science workflow "
        "with the Iris flower dataset. Explore the data, check data quality, make "
        "charts, train three classification models, compare their results, and "
        "predict the species of a new flower. Use the sidebar to move through the "
        "sections in order."
    )

    # Four main dashboard metrics use the loaded data before cleaning.
    raw_missing = int(raw_data[REQUIRED_COLUMNS].isna().sum().sum())
    metric_columns = st.columns(4)
    metric_columns[0].metric(
        "Total Records", len(raw_data), border=True, help="Number of rows loaded from the dataset."
    )
    metric_columns[1].metric(
        "Total Features",
        len(FEATURE_COLUMNS),
        border=True,
        help="The four numerical flower measurements used as model inputs.",
    )
    metric_columns[2].metric(
        "Number of Species",
        int(raw_data[TARGET_COLUMN].dropna().nunique()),
        border=True,
        help="The number of different Iris species in the target column.",
    )
    metric_columns[3].metric(
        "Missing Values",
        raw_missing,
        border=True,
        help="Missing cells in the four features and the Species column.",
    )
    st.caption(
        f"Metrics describe the loaded data. After cleaning, {len(clean_data)} records "
        "are ready for analysis and model training."
    )

    st.divider()
    st.subheader("The Data Science Workflow")
    st.markdown(WORKFLOW_HTML, unsafe_allow_html=True)
    st.caption(
        "Each section in the sidebar maps to one step of this workflow. "
        "You can move through the sections in any order."
    )

    st.divider()
    st.subheader("Sample Records")
    st.write("The first five cleaned records. Each row describes one flower.")
    st.dataframe(clean_data.head(5), hide_index=True, width="stretch")

    feature_col, species_col = st.columns(2)
    with feature_col:
        st.subheader("Feature Descriptions")
        st.markdown(
            "- **Sepal Length (`SepalLengthCm`):** length of the sepal, in cm.\n"
            "- **Sepal Width (`SepalWidthCm`):** width of the sepal, in cm.\n"
            "- **Petal Length (`PetalLengthCm`):** length of the petal, in cm.\n"
            "- **Petal Width (`PetalWidthCm`):** width of the petal, in cm."
        )
        st.caption("These four measurements are the features (X).")
    with species_col:
        st.subheader("Species Descriptions")
        st.markdown(
            "- **Iris-setosa:** small flowers with short, narrow petals.\n"
            "- **Iris-versicolor:** medium flowers with medium-sized petals.\n"
            "- **Iris-virginica:** large flowers with long, wide petals."
        )
        st.caption("The species name is the target (y) that the models learn to predict.")

    chart_col, summary_col = st.columns([1.35, 1])
    with chart_col:
        st.subheader("Species Distribution")
        counts = (
            clean_data[TARGET_COLUMN]
            .value_counts()
            .reindex(SPECIES_ORDER)
            .fillna(0)
            .astype(int)
        )
        breakdown = ", ".join(
            f"{species}: {count}" for species, count in counts.items()
        )
        show_chart(
            make_species_bar_figure(
                counts, title="Number of Flowers per Species"
            ),
            "Each bar shows how many flowers belong to one species ("
            + breakdown
            + "). Balanced classes help the models learn each species fairly.",
        )
    with summary_col:
        st.subheader("Feature Summary")
        summary = (
            clean_data[FEATURE_COLUMNS]
            .agg(["mean", "std", "min", "max"])
            .transpose()
            .round(2)
        )
        summary.index = [FEATURE_LABELS[column] for column in summary.index]
        summary.columns = ["Mean", "Std. Dev.", "Min", "Max"]
        st.dataframe(summary, width="stretch")
        st.caption(
            "All measurements are in centimeters. The table shows the mean, "
            "standard deviation, minimum, and maximum for each feature."
        )

    st.info(
        "Next step: open **Dataset Explorer** to inspect the full table, then "
        "**Data Cleaning and Preprocessing** to see how the models get clean data."
    )


# ---------------------------------------------------------------------------
# 6. Dataset Explorer
# ---------------------------------------------------------------------------


def show_dataset_explorer(raw_data, dataset_source):
    """Let students inspect the table, structure, statistics, and filters."""
    st.title("Dataset Explorer")
    st.write(
        "Look closely at the data before analysis. This page shows the full "
        "table, the first and last rows, dimensions, column names, data types, "
        "unique values, statistics, missing values, and species counts."
    )
    st.caption(f"Dataset source: {dataset_source}")

    tab_full, tab_rows, tab_structure, tab_statistics, tab_filter = st.tabs(
        [
            "Complete Dataset",
            "First & Last Rows",
            "Structure & Unique Values",
            "Statistics & Missing Values",
            "Filter Records",
        ]
    )

    with tab_full:
        st.subheader("Complete Dataset")
        st.caption(
            "The Id column was removed during loading because it is only a row "
            "number. Scroll, sort, or resize columns in the table."
        )
        st.dataframe(raw_data, hide_index=True, width="stretch", height=430)

    with tab_rows:
        st.subheader("First Five and Last Five Rows")
        first_col, last_col = st.columns(2)
        with first_col:
            st.markdown("**First 5 records (`head(5)`)**")
            st.dataframe(raw_data.head(5), hide_index=True, width="stretch")
        with last_col:
            st.markdown("**Last 5 records (`tail(5)`)**")
            st.dataframe(raw_data.tail(5), hide_index=True, width="stretch")
        st.caption(
            "Previewing the start and end of a table is a quick way to catch "
            "column problems, strange values, or missing entries."
        )

    with tab_structure:
        st.subheader("Dimensions, Columns, and Data Types")
        dim_cols = st.columns(3)
        dim_cols[0].metric("Rows", raw_data.shape[0], border=True)
        dim_cols[1].metric("Columns", raw_data.shape[1], border=True)
        dim_cols[2].metric(
            "Unique Species", raw_data[TARGET_COLUMN].nunique(), border=True
        )
        st.markdown("**Column names:** " + ", ".join(raw_data.columns))
        st.markdown(
            "**Unique species:** "
            + ", ".join(sorted(raw_data[TARGET_COLUMN].dropna().unique()))
        )

        structure = pd.DataFrame(
            {
                "Column": raw_data.columns,
                "Data Type": raw_data.dtypes.astype(str).values,
                "Missing Values": raw_data.isna().sum().values,
                "Unique Values": raw_data.nunique(dropna=True).values,
            }
        )
        st.dataframe(structure, hide_index=True, width="stretch")

        st.markdown("**Species distribution**")
        st.dataframe(
            species_counts_table(raw_data), hide_index=True, width="stretch"
        )

        st.markdown("**Show unique values for one column**")
        unique_column = st.selectbox(
            "Select a column",
            list(raw_data.columns),
            key="explorer_unique_column",
        )
        unique_values = sorted(
            raw_data[unique_column].dropna().unique().tolist(), key=str
        )
        st.caption(f"`{unique_column}` has {len(unique_values)} unique value(s).")
        st.dataframe(
            pd.DataFrame({unique_column: unique_values}),
            hide_index=True,
            width="stretch",
        )

    with tab_statistics:
        st.subheader("Descriptive Statistics")
        st.write(
            "`describe()` summarizes each numerical column with count, mean, "
            "standard deviation, minimum, quartiles, and maximum."
        )
        st.dataframe(raw_data.describe().round(2), width="stretch")

        st.subheader("Missing Values")
        missing = pd.DataFrame(
            {
                "Column": raw_data.columns,
                "Missing Values": raw_data.isna().sum().values,
                "Percentage": [
                    f"{value / max(len(raw_data), 1) * 100:.1f}%"
                    for value in raw_data.isna().sum().values
                ],
            }
        )
        total_missing = int(raw_data.isna().sum().sum())
        if total_missing == 0:
            st.success("No missing values were found in the loaded data.")
        else:
            st.warning(
                f"{total_missing} missing value(s) found. Rows with missing "
                "required values are removed in Data Cleaning and Preprocessing."
            )
        st.dataframe(missing, hide_index=True, width="stretch")

    with tab_filter:
        st.subheader("Filter Records")
        st.write(
            "Choose a species, choose a feature, and set a range for that "
            "feature. The table updates to show only matching records."
        )
        filter_cols = st.columns(2)
        species_choice = filter_cols[0].selectbox(
            "Select species",
            ["All species"] + SPECIES_ORDER,
            key="explorer_filter_species",
        )
        feature_choice = filter_cols[1].selectbox(
            "Select feature",
            FEATURE_COLUMNS,
            format_func=lambda column: FEATURE_LABELS[column],
            key="explorer_filter_feature",
        )

        numeric_values = raw_data[feature_choice].dropna()
        low = float(np.floor(numeric_values.min() * 10) / 10)
        high = float(np.ceil(numeric_values.max() * 10) / 10)
        selected_range = st.slider(
            f"{FEATURE_LABELS[feature_choice]} range (cm)",
            min_value=low,
            max_value=high,
            value=(low, high),
            step=0.1,
            key="explorer_filter_range",
        )

        mask = raw_data[feature_choice].between(
            selected_range[0], selected_range[1]
        )
        if species_choice != "All species":
            mask = mask & (raw_data[TARGET_COLUMN] == species_choice)
        filtered = raw_data[mask]

        st.caption(f"Showing {len(filtered)} of {len(raw_data)} records.")
        if filtered.empty:
            st.warning(
                "No records match the selected filters. Widen the range or "
                "choose another species."
            )
        else:
            st.dataframe(filtered, hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# 7. Data Cleaning and Preprocessing
# ---------------------------------------------------------------------------


def show_data_cleaning(raw_data, dataset_source):
    """Show missing-value checks, duplicate checks, X/y split, and encoding."""
    st.title("Data Cleaning and Preprocessing")
    st.write(
        "Clean data is the base of every model. Here we check missing values "
        "and duplicates, separate features from the target, and encode the "
        "species labels as numbers."
    )
    st.caption(f"Dataset source: {dataset_source}")

    try:
        clean_data = prepare_data(raw_data)
    except NotImplementedError as error:
        st.warning(f"Starter mode: {error}")
        st.info(
            "Complete `prepare_data()` to activate this page. After you finish "
            "TODO 1, this page shows the cleaning steps, the original and "
            "encoded species labels, and the cleaned row counts."
        )
        st.markdown(
            "**Your TODO 1 checklist for `prepare_data(raw_data)`:**\n"
            "1. Make a copy of `raw_data`.\n"
            "2. Convert the four feature columns to numbers with "
            '`pd.to_numeric(..., errors="coerce")`.\n'
            "3. Clean `Species`: convert to text, strip extra spaces, and "
            "replace empty text with `pd.NA`.\n"
            "4. Remove rows with missing values in `REQUIRED_COLUMNS`.\n"
            "5. Remove duplicate rows.\n"
            "6. Set the feature columns to `float` and `Species` to `str`.\n"
            "7. Return the clean table with `reset_index(drop=True)`."
        )
        return
    after_missing = raw_data.dropna(subset=REQUIRED_COLUMNS)
    rows_loaded = len(raw_data)
    removed_missing = rows_loaded - len(after_missing)
    removed_duplicates = len(after_missing) - len(clean_data)
    missing_total = int(raw_data[REQUIRED_COLUMNS].isna().sum().sum())

    summary_cols = st.columns(4)
    summary_cols[0].metric("Rows Loaded", rows_loaded, border=True)
    summary_cols[1].metric("Removed: Missing", removed_missing, border=True)
    summary_cols[2].metric("Removed: Duplicates", removed_duplicates, border=True)
    summary_cols[3].metric("Rows After Cleaning", len(clean_data), border=True)

    st.subheader("1. Check Missing Values")
    st.write(
        "A missing value is an empty cell. Missing measurements make it "
        "impossible to compare a flower, and a missing species name cannot be "
        "learned. We check every required column and remove rows with missing "
        "values before analysis and training."
    )
    missing_table = pd.DataFrame(
        {
            "Column": REQUIRED_COLUMNS,
            "Missing Values": [
                int(raw_data[column].isna().sum()) for column in REQUIRED_COLUMNS
            ],
        }
    )
    missing_table["Percentage"] = (
        missing_table["Missing Values"] / max(rows_loaded, 1) * 100
    ).round(1).astype(str) + "%"
    st.dataframe(missing_table, hide_index=True, width="stretch")
    if missing_total == 0:
        st.success("No missing values were found in the required columns.")
    else:
        st.warning(
            f"{missing_total} missing value(s) found. "
            f"{removed_missing} row(s) with missing values were removed."
        )

    st.subheader("2. Check Duplicate Records")
    st.write(
        "A duplicate row repeats exactly the same measurements and species "
        "label. Duplicate flowers can make one pattern count twice, so we keep "
        "only one copy of each row."
    )
    duplicate_count = int(after_missing.duplicated().sum())
    if duplicate_count == 0:
        st.success("No duplicate rows were found.")
    else:
        st.warning(
            f"{duplicate_count} duplicate row(s) found. Duplicate copies were "
            "removed, so each flower is counted once."
        )
        st.dataframe(
            after_missing[after_missing.duplicated(keep=False)],
            hide_index=True,
            width="stretch",
        )

    st.subheader("3. Separate Features (X) and Target (y)")
    st.write(
        "**Features (X)** are the inputs the model receives: the four flower "
        "measurements. **The target (y)** is the answer the model should learn: "
        "the species name."
    )
    X = clean_data[FEATURE_COLUMNS]
    y = clean_data[TARGET_COLUMN]
    split_cols = st.columns(2)
    split_cols[0].metric(
        "Features (X)",
        f"{X.shape[0]} rows × {X.shape[1]} columns",
        border=True,
        help="Four numerical measurements for each flower.",
    )
    split_cols[1].metric(
        "Target (y)",
        f"{y.shape[0]} labels",
        border=True,
        help="One species name for each flower.",
    )
    preview = X.head(5).copy()
    preview["Species (y)"] = y.head(5).values
    st.dataframe(preview, hide_index=True, width="stretch")

    st.subheader("4. Encode Target Labels with LabelEncoder")
    st.write(
        "Classification models need numbers, not text. `LabelEncoder` gives "
        "each species a number from 0 to 2. The four features are already "
        "numeric measurements in centimeters, so we keep them as numbers and "
        "do not encode or one-hot encode them."
    )
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    mapping = pd.DataFrame(
        {
            "Original Species Label": encoder.classes_,
            "Encoded Value": range(len(encoder.classes_)),
        }
    )
    mapping_col, encoded_col = st.columns(2)
    with mapping_col:
        st.markdown("**Original labels and encoded values**")
        st.dataframe(mapping, hide_index=True, width="stretch")
        st.caption(
            "LabelEncoder sorts the class names alphabetically before it assigns "
            "the integers 0, 1, and 2."
        )
    with encoded_col:
        st.markdown("**First 10 target values after encoding**")
        st.dataframe(
            pd.DataFrame(
                {"Species": y.head(10).values, "Encoded Value": y_encoded[:10]}
            ),
            hide_index=True,
            width="stretch",
        )
    st.code(
        "encoder = LabelEncoder()\ny_encoded = encoder.fit_transform(y)",
        language="python",
    )

    st.info(
        "The Machine Learning, Model Evaluation, and Iris Prediction sections "
        f"use this cleaned dataset ({len(clean_data)} rows) and the same encoded "
        "target labels."
    )


# ---------------------------------------------------------------------------
# 8. Exploratory Data Analysis
# ---------------------------------------------------------------------------


def show_eda(data):
    """Show numerical summaries, species analysis, and correlations."""
    st.title("Exploratory Data Analysis")
    st.write(
        "Exploratory Data Analysis (EDA) means asking questions about the data "
        "with summaries and charts before building models. This page looks at "
        "one feature at a time, then at species counts, then at relationships "
        "between features."
    )
    st.caption(
        f"Analysis uses the cleaned dataset: {len(data)} rows and "
        f"{len(FEATURE_COLUMNS)} numerical features."
    )

    st.subheader("Numerical Statistics")
    selected_feature = st.selectbox(
        "Select a numerical feature",
        FEATURE_COLUMNS,
        format_func=lambda column: FEATURE_LABELS[column],
        key="eda_feature",
    )
    values = data[selected_feature]
    stat_cols = st.columns(5)
    stat_cols[0].metric(
        "Mean", f"{values.mean():.2f}", border=True,
        help="The average value.",
    )
    stat_cols[1].metric(
        "Median", f"{values.median():.2f}", border=True,
        help="The middle value when all values are sorted.",
    )
    stat_cols[2].metric(
        "Minimum", f"{values.min():.2f}", border=True,
        help="The smallest value in the column.",
    )
    stat_cols[3].metric(
        "Maximum", f"{values.max():.2f}", border=True,
        help="The largest value in the column.",
    )
    stat_cols[4].metric(
        "Std. Deviation", f"{values.std():.2f}", border=True,
        help="Standard deviation: how spread out the values are around the mean.",
    )
    st.caption(
        f"All values are in centimeters (cm). For **{FEATURE_LABELS[selected_feature]}**, "
        f"the mean is {values.mean():.2f} cm and the median is {values.median():.2f} cm. "
        "When the mean and median are close, the distribution is roughly symmetric."
    )

    st.divider()
    st.subheader("Species Analysis")
    counts = (
        data[TARGET_COLUMN]
        .value_counts()
        .reindex(SPECIES_ORDER)
        .fillna(0)
        .astype(int)
    )
    species_col, chart_col = st.columns([1, 1.45])
    with species_col:
        st.markdown("**Species counts and percentages**")
        st.dataframe(
            species_counts_table(data), hide_index=True, width="stretch"
        )
        st.caption(
            "The percentage shows the share of all rows that belong to each "
            "species. The target classes are balanced in this dataset."
        )
    with chart_col:
        show_chart(
            make_species_bar_figure(
                counts,
                horizontal=True,
                title="Class Distribution of Iris Species",
            ),
            "Each bar shows the number of flowers in one species. Longer bars "
            "mean more examples of that species in the dataset.",
        )

    st.divider()
    st.subheader("Correlation Analysis")
    st.write(
        "Correlation measures how strongly two numerical features move together. "
        "It is shown on a scale from **-1 to +1**."
    )
    corr = data[FEATURE_COLUMNS].corr()
    pairs = (
        corr.where(~np.eye(len(corr), dtype=bool))
        .stack()
        .sort_values(ascending=False)
    )
    (top_row, top_col), top_value = pairs.index[0], float(pairs.iloc[0])
    top_label_a = FEATURE_LABELS[top_col]
    top_label_b = FEATURE_LABELS[top_row]

    heatmap_col, info_col = st.columns([1.25, 1])
    with heatmap_col:
        show_chart(
            make_correlation_heatmap(corr, "Correlation Heatmap"),
            "Colours and numbers show the correlation between each pair of "
            "features. Blue means a positive relationship, red means a negative "
            "relationship, and values near zero mean a weak linear relationship.",
        )
    with info_col:
        st.markdown("**Correlation matrix values**")
        corr_display = corr.round(2).copy()
        corr_display.index = [FEATURE_LABELS[c] for c in corr_display.index]
        corr_display.columns = [FEATURE_LABELS[c] for c in corr_display.columns]
        st.dataframe(corr_display, width="stretch")
        st.info(
            f"Strongest positive correlation: **{top_label_a}** and "
            f"**{top_label_b}** (r = {top_value:.2f}). These two measurements "
            "tend to increase together."
        )
        st.markdown(
            "- **Near +1:** strong positive relationship; one value tends to "
            "rise when the other rises.\n"
            "- **Near -1:** strong negative relationship; one value tends to "
            "fall when the other rises.\n"
            "- **Near 0:** weak linear relationship.\n"
            "- Correlation describes association, **not causation**. A high "
            "correlation does not prove that one feature causes the other."
        )


# ---------------------------------------------------------------------------
# 9. Data Visualization
# ---------------------------------------------------------------------------


def show_visualization(data):
    """Show six interactive charts, each with title, labels, and explanation."""
    st.title("Data Visualization")
    st.write(
        "Charts make patterns easy to see. Choose a visualization below. Each "
        "chart has its own controls and a short guide on how to read it."
    )
    st.caption(
        f"All charts use the cleaned dataset ({len(data)} flowers) and consistent "
        "species colours."
    )

    choices = [
        "1. Species Distribution",
        "2. Feature Histogram",
        "3. Scatter Plot",
        "4. Box Plot",
        "5. Pair Plot",
        "6. Correlation Heatmap",
    ]
    choice = st.selectbox("Choose a visualization", choices, key="viz_choice")
    st.divider()

    # Visualization 1: species distribution.
    if choice == choices[0]:
        st.subheader("Visualization 1: Species Distribution")
        counts = (
            data[TARGET_COLUMN]
            .value_counts()
            .reindex(SPECIES_ORDER)
            .fillna(0)
            .astype(int)
        )
        show_chart(
            make_species_bar_figure(counts, title="Species Distribution"),
            "Each bar shows how many flowers belong to one species. The "
            "percentage is the share of all flowers in the dataset.",
        )

    # Visualization 2: feature histogram.
    elif choice == choices[1]:
        st.subheader("Visualization 2: Feature Histogram")
        histogram_feature = st.selectbox(
            "Select a feature for the histogram",
            FEATURE_COLUMNS,
            format_func=lambda column: FEATURE_LABELS[column],
            key="viz_histogram_feature",
        )
        feature_values = data[histogram_feature]
        mean_value = feature_values.mean()
        median_value = feature_values.median()
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        sns.histplot(
            data=data,
            x=histogram_feature,
            bins=15,
            kde=True,
            color="#0E7490",
            edgecolor="white",
            alpha=0.75,
            ax=ax,
        )
        ax.axvline(
            mean_value,
            color="#E5484D",
            linestyle="--",
            linewidth=1.6,
            label=f"Mean = {mean_value:.2f} cm",
        )
        ax.set_title(
            f"Distribution of {FEATURE_LABELS[histogram_feature]} (cm)",
            fontsize=13,
            fontweight="bold",
            pad=10,
        )
        ax.set_xlabel(f"{FEATURE_LABELS[histogram_feature]} (cm)")
        ax.set_ylabel("Number of flowers")
        ax.legend(frameon=True)
        fig.tight_layout()
        show_chart(
            fig,
            "Each bar counts flowers in a small measurement range. The smooth "
            "curve shows the overall shape. The dashed line marks the mean "
            f"({mean_value:.2f} cm); the median is {median_value:.2f} cm. Compare "
            "them to judge whether the distribution is symmetric or skewed.",
        )

    # Visualization 3: scatter plot.
    elif choice == choices[2]:
        st.subheader("Visualization 3: Scatter Plot")
        scatter_cols = st.columns(2)
        x_feature = scatter_cols[0].selectbox(
            "X-axis feature",
            FEATURE_COLUMNS,
            index=0,
            format_func=lambda column: FEATURE_LABELS[column],
            key="viz_scatter_x",
        )
        y_feature = scatter_cols[1].selectbox(
            "Y-axis feature",
            FEATURE_COLUMNS,
            index=2,
            format_func=lambda column: FEATURE_LABELS[column],
            key="viz_scatter_y",
        )
        if x_feature == y_feature:
            st.warning(
                "Choose two different features for the X and Y axes to see a "
                "useful scatter plot."
            )
        else:
            fig, ax = plt.subplots(figsize=(7.4, 4.8))
            sns.scatterplot(
                data=data,
                x=x_feature,
                y=y_feature,
                hue=TARGET_COLUMN,
                hue_order=SPECIES_ORDER,
                palette=SPECIES_COLORS,
                s=58,
                alpha=0.9,
                edgecolor="white",
                linewidth=0.5,
                ax=ax,
            )
            ax.set_title(
                f"{FEATURE_LABELS[x_feature]} vs {FEATURE_LABELS[y_feature]} "
                "by Species",
                fontsize=13,
                fontweight="bold",
                pad=10,
            )
            ax.set_xlabel(f"{FEATURE_LABELS[x_feature]} (cm)")
            ax.set_ylabel(f"{FEATURE_LABELS[y_feature]} (cm)")
            ax.legend(
                title="Species",
                loc="upper left",
                bbox_to_anchor=(1.01, 1.0),
                frameon=False,
            )
            fig.tight_layout()
            show_chart(
                fig,
                "Each dot is one flower. The x-axis shows "
                f"{FEATURE_LABELS[x_feature].lower()} and the y-axis shows "
                f"{FEATURE_LABELS[y_feature].lower()}. Colour shows the species. "
                "Look for groups that are easy to separate and groups that overlap.",
            )

    # Visualization 4: box plot.
    elif choice == choices[3]:
        st.subheader("Visualization 4: Box Plot")
        box_feature = st.selectbox(
            "Select a feature for the box plot",
            FEATURE_COLUMNS,
            index=3,
            format_func=lambda column: FEATURE_LABELS[column],
            key="viz_box_feature",
        )
        fig, ax = plt.subplots(figsize=(7.4, 4.2))
        sns.boxplot(
            data=data,
            x=TARGET_COLUMN,
            y=box_feature,
            hue=TARGET_COLUMN,
            order=SPECIES_ORDER,
            hue_order=SPECIES_ORDER,
            palette=SPECIES_COLORS,
            legend=False,
            width=0.55,
            ax=ax,
        )
        ax.set_title(
            f"Box Plot of {FEATURE_LABELS[box_feature]} by Species",
            fontsize=13,
            fontweight="bold",
            pad=10,
        )
        ax.set_xlabel("Species")
        ax.set_ylabel(f"{FEATURE_LABELS[box_feature]} (cm)")
        plt.setp(ax.get_xticklabels(), rotation=10, ha="right")
        fig.tight_layout()
        show_chart(
            fig,
            "The line inside each box is the median. The box covers the middle "
            "50% of the values, and the whiskers show the usual range. Dots "
            "beyond the whiskers are outliers. Boxes that do not overlap much "
            "suggest that a feature separates the species well.",
        )

    # Visualization 5: pair plot.
    elif choice == choices[4]:
        st.subheader("Visualization 5: Pair Plot")
        st.write(
            "A pair plot shows every scatter plot between the four features "
            "and the distribution of each single feature."
        )
        st.caption("The pair plot has many panels, so it may take a moment to appear.")
        pair_data = data[FEATURE_COLUMNS + [TARGET_COLUMN]].rename(
            columns=FEATURE_LABELS
        )
        pair_grid = sns.pairplot(
            pair_data,
            hue=TARGET_COLUMN,
            hue_order=SPECIES_ORDER,
            palette=SPECIES_COLORS,
            diag_kind="hist",
            height=1.95,
            plot_kws={
                "s": 22,
                "alpha": 0.8,
                "edgecolor": "white",
                "linewidth": 0.3,
            },
            diag_kws={"edgecolor": "white", "alpha": 0.75},
        )
        pair_grid.fig.suptitle(
            "Pair Plot of All Four Iris Features",
            y=1.01,
            fontsize=14,
            fontweight="bold",
        )
        if pair_grid.legend is not None:
            pair_grid.legend.set_title("Species")
        st.pyplot(pair_grid.fig)
        st.caption(
            "How to read this chart: each dot is one flower. The diagonal panels "
            "show the distribution of one feature, and the other panels show "
            "scatter plots for each pair of features. Colour shows species. "
            "Petal length and petal width separate the species most clearly."
        )
        plt.close(pair_grid.fig)

    # Visualization 6: correlation heatmap.
    else:
        st.subheader("Visualization 6: Correlation Heatmap")
        corr = data[FEATURE_COLUMNS].corr()
        show_chart(
            make_correlation_heatmap(corr, "Correlation Heatmap of Numerical Features"),
            "Each cell shows the correlation between two features from -1 to +1. "
            "Values close to +1 (blue) mean the features rise together; values "
            "close to -1 (red) mean one falls when the other rises; values near "
            "0 mean a weak linear relationship. Correlation is not causation.",
        )


# ---------------------------------------------------------------------------
# 10. Machine Learning
# ---------------------------------------------------------------------------


def show_machine_learning(bundle):
    """Explain and demonstrate the supervised classification workflow."""
    st.title("Machine Learning")
    st.write(
        "**Classification** means teaching a model to put each flower into one "
        "of a fixed set of classes. This is **supervised learning** because every "
        "training flower has a known species label. The workflow is: choose "
        "features and target, split the data, train each model, and check accuracy."
    )

    encoder = bundle["encoder"]
    X = bundle["X"]
    y_encoded = bundle["y_encoded"]
    clean_data = bundle["clean_data"]
    results = bundle["results"]

    st.subheader("1. Feature and Target Selection")
    st.write(
        "We use the four numerical measurements as **X** (the inputs) and the "
        "encoded species label as **y** (the answer to predict)."
    )
    shape_cols = st.columns(2)
    shape_cols[0].metric(
        "Features (X)",
        f"{X.shape[0]} rows × {X.shape[1]} columns",
        border=True,
        help="Four measurements for each of the cleaned flowers.",
    )
    shape_cols[1].metric(
        "Target (y)",
        f"{len(y_encoded)} encoded labels",
        border=True,
        help="Species labels encoded as 0, 1, and 2.",
    )
    preview = X.head(5).copy()
    preview["Species"] = clean_data[TARGET_COLUMN].head(5).values
    preview["Encoded Species"] = y_encoded[:5]
    st.dataframe(preview, hide_index=True, width="stretch")
    st.caption(
        "The feature columns keep the same names and order in training and "
        "prediction: " + ", ".join(FEATURE_COLUMNS) + "."
    )

    st.subheader("2. Train-Test Split")
    st.write(
        "We split the data into two parts. The **training data** teaches the "
        "model. The **testing data** stays hidden during training and is used "
        "only to check how well the model works on new flowers."
    )
    st.code(
        "X_train, X_test, y_train, y_test = train_test_split(\n"
        "    X, y, test_size=0.2, random_state=42, stratify=y\n"
        ")",
        language="python",
    )
    st.caption(
        "In this app, `y` is the encoded species label from LabelEncoder. "
        "`test_size=0.2` keeps 20% of the flowers for testing, `random_state=42` "
        "makes the split repeatable, and `stratify=y` keeps the same species "
        "proportions in both parts."
    )
    total_rows = len(X)
    train_rows = len(bundle["X_train"])
    test_rows = len(bundle["X_test"])
    split_cols = st.columns(4)
    split_cols[0].metric("Training Rows", train_rows, border=True)
    split_cols[1].metric("Testing Rows", test_rows, border=True)
    split_cols[2].metric("Training Share", f"{train_rows / total_rows * 100:.0f}%", border=True)
    split_cols[3].metric("Testing Share", f"{test_rows / total_rows * 100:.0f}%", border=True)

    train_labels = encoder.inverse_transform(bundle["y_train"])
    test_labels = encoder.inverse_transform(bundle["y_test"])
    split_table = pd.DataFrame(
        {
            "Species": list(encoder.classes_),
            "Training Rows": [
                int(np.sum(train_labels == species)) for species in encoder.classes_
            ],
            "Testing Rows": [
                int(np.sum(test_labels == species)) for species in encoder.classes_
            ],
        }
    )
    st.markdown("**Rows per species in each part of the split**")
    st.dataframe(split_table, hide_index=True, width="stretch")

    st.subheader("3. Train Three Models")
    st.write(
        "All three models use the same `X_train`, `y_train`, `X_test`, and "
        "`y_test`. Each model is created, trained with `fit()`, used to predict "
        "the test flowers with `predict()`, and scored with accuracy."
    )
    model_cols = st.columns(3)
    for column, model_name in zip(model_cols, MODEL_NAMES):
        with column:
            st.markdown(f"**{model_name}**")
            st.metric(
                "Test Accuracy",
                f"{results[model_name]['accuracy'] * 100:.2f}%",
                border=True,
            )
            st.caption(MODEL_DESCRIPTIONS[model_name])

    st.subheader("4. Inspect a Model")
    selected_model = st.selectbox(
        "Select a model to inspect its test results",
        MODEL_NAMES,
        key="ml_inspect_model",
    )
    result = results[selected_model]
    correct = int(np.sum(result["y_pred"] == bundle["y_test"]))
    errors = len(bundle["y_test"]) - correct
    inspect_cols = st.columns(3)
    inspect_cols[0].metric(
        "Accuracy", f"{result['accuracy'] * 100:.2f}%", border=True
    )
    inspect_cols[1].metric("Correct on Test Set", correct, border=True)
    inspect_cols[2].metric("Incorrect on Test Set", errors, border=True)

    inspection = pd.DataFrame(
        {
            "Actual Species": bundle["y_test_labels"],
            "Predicted Species": result["y_pred_labels"],
        }
    )
    inspection["Correct?"] = np.where(
        inspection["Actual Species"] == inspection["Predicted Species"],
        "Yes",
        "No",
    )
    st.markdown(f"**First 10 test predictions from {selected_model}**")
    st.dataframe(inspection.head(10), hide_index=True, width="stretch")
    st.caption(
        f"Showing the first 10 of {len(inspection)} test flowers. "
        "Open **Model Evaluation** for the full classification report and the "
        "confusion matrix."
    )

    with st.expander("Show the training code for the selected model"):
        st.code(
            f"model = {MODEL_CODE[selected_model]}\n"
            "model.fit(X_train, y_train)\n"
            "y_pred = model.predict(X_test)\n"
            "accuracy = accuracy_score(y_test, y_pred)",
            language="python",
        )


# ---------------------------------------------------------------------------
# 11. Model Evaluation
# ---------------------------------------------------------------------------


def show_model_evaluation(bundle):
    """Show accuracy, precision, recall, F1, report, and confusion matrix."""
    st.title("Model Evaluation")
    st.write(
        "Evaluation tells us how well a trained model predicts flowers it has "
        "never seen. Choose a model below to inspect its test results."
    )

    encoder = bundle["encoder"]
    selected_model = st.selectbox(
        "Select a trained model", MODEL_NAMES, key="evaluation_model"
    )
    result = bundle["results"][selected_model]
    labels = list(encoder.classes_)
    n_test = len(bundle["y_test"])

    metric_cols = st.columns(4)
    metric_cols[0].metric(
        "Accuracy",
        f"{result['accuracy'] * 100:.2f}%",
        border=True,
        help="Share of all test flowers that were classified correctly.",
    )
    metric_cols[1].metric(
        "Precision (Macro)",
        f"{result['precision'] * 100:.2f}%",
        border=True,
        help="For each species: of the flowers predicted as that species, how many were correct? Then average across species.",
    )
    metric_cols[2].metric(
        "Recall (Macro)",
        f"{result['recall'] * 100:.2f}%",
        border=True,
        help="For each species: of the actual flowers of that species, how many were found? Then average across species.",
    )
    metric_cols[3].metric(
        "F1-score (Macro)",
        f"{result['f1'] * 100:.2f}%",
        border=True,
        help="A balanced score that combines precision and recall. Then average across species.",
    )
    st.caption(
        "Precision, recall, and F1-score use **macro averaging**: each species "
        "gets equal weight. The test set has "
        f"{n_test} flowers, so one mistake changes accuracy by "
        f"{100 / n_test:.2f} percentage points."
    )

    st.subheader("Classification Report")
    st.write(
        "The report lists precision, recall, F1-score, and support (the number "
        "of test flowers) for each species. The **macro avg** row is the "
        "unweighted average across the three species. The **weighted avg** row "
        "weights each species by its support."
    )
    st.dataframe(result["report"], width="stretch")

    st.subheader("Confusion Matrix")
    matrix = result["confusion_matrix"]
    matrix_col, notes_col = st.columns([1.2, 1])
    with matrix_col:
        show_chart(
            make_confusion_matrix_figure(
                matrix, labels, f"Confusion Matrix — {selected_model}"
            ),
            "Each row is the actual species and each column is the predicted "
            "species. Correct predictions are on the diagonal. Numbers outside "
            "the diagonal are mistakes.",
        )
    with notes_col:
        st.markdown("**What the cells mean**")
        mistakes = []
        for row_index, actual_species in enumerate(labels):
            for col_index, predicted_species in enumerate(labels):
                count = int(matrix[row_index, col_index])
                if row_index != col_index and count > 0:
                    mistakes.append(
                        f"{count} actual **{actual_species}** flower(s) were "
                        f"predicted as **{predicted_species}**."
                    )
        if mistakes:
            st.markdown("- " + "\n- ".join(mistakes))
        else:
            st.success("The model made no mistakes on the test set.")
        st.markdown(
            f"- Correct predictions (diagonal): **{int(np.trace(matrix))} of "
            f"{n_test}** test flowers.\n"
            "- Rows show the true species; columns show what the model guessed."
        )

    st.subheader("What Do the Metrics Mean?")
    left, right = st.columns(2)
    with left:
        st.markdown(
            "- **Accuracy:** out of all test flowers, the share the model "
            "classified correctly. It is the simplest overall score.\n"
            "- **Precision (macro):** for each species, of all flowers the model "
            "predicted as that species, how many really were that species? "
            "High precision means few false alarms.\n"
            "- **Recall (macro):** for each species, of all real flowers of that "
            "species, how many did the model find? High recall means few missed "
            "flowers."
        )
    with right:
        st.markdown(
            "- **F1-score (macro):** the harmonic mean of precision and recall. "
            "It balances the two, so it is useful when both false alarms and "
            "missed flowers matter.\n"
            "- **Confusion matrix:** a table that shows exactly which species "
            "were confused with which other species. It shows more detail than "
            "a single accuracy number.\n"
            "- **Macro average:** calculate the metric for each species, then "
            "take the plain average. Each species counts equally."
        )


# ---------------------------------------------------------------------------
# 12. Model Comparison
# ---------------------------------------------------------------------------


def show_model_comparison(bundle):
    """Compare all models in a table and in four metric bar charts."""
    st.title("Model Comparison")
    st.write(
        "The three models were trained on the same training data and tested on "
        "the same test flowers. The table and charts below use the calculated "
        "test results from this app."
    )

    comparison = bundle["comparison"]
    n_test = len(bundle["y_test"])

    st.subheader("Model Comparison Table")
    display_table = comparison.copy()
    metric_columns = ["Accuracy", "Precision", "Recall", "F1-score"]
    for column in metric_columns:
        display_table[column] = display_table[column].map(
            lambda value: f"{value * 100:.2f}%"
        )
    st.dataframe(display_table, hide_index=True, width="stretch")
    st.caption(
        "Precision, recall, and F1-score are macro averages across the three "
        "species. Values are percentages from 0% to 100%."
    )

    best_accuracy = comparison["Accuracy"].max()
    best_models = comparison.loc[
        comparison["Accuracy"] == best_accuracy, "Model"
    ].tolist()
    if len(best_models) == 1:
        best_text = f"**{best_models[0]}**"
    else:
        best_text = "**" + " and ".join(best_models) + "** (tie)"
    st.success(
        f"Best test accuracy: {best_text} with **{best_accuracy * 100:.2f}%**. "
        f"This is the highest accuracy among the three models on the {n_test} "
        "test flowers."
    )
    st.info(
        "**Do not judge a model by accuracy alone.** Also compare precision, "
        "recall, F1-score, and the confusion matrix. Two models can have similar "
        "accuracy but make different kinds of mistakes. Always look at "
        "performance across several metrics and on each species."
    )

    st.subheader("Metric Comparison Charts")
    explanations = {
        "Accuracy": "The share of all test flowers classified correctly. Higher is better.",
        "Precision": "For each species, how many predicted flowers were correct? Then average across species. Higher is better.",
        "Recall": "For each species, how many real flowers were found? Then average across species. Higher is better.",
        "F1-score": "A balance of precision and recall, averaged across species. Higher is better.",
    }
    for start in (0, 2):
        left, right = st.columns(2)
        for column, metric in zip((left, right), metric_columns[start:start + 2]):
            with column:
                show_chart(
                    make_metric_bar_figure(comparison, metric),
                    explanations[metric],
                )

    st.caption(
        f"The test set has only {n_test} flowers, so the results can change a "
        "little if the split changes. One extra mistake changes accuracy by "
        f"{100 / n_test:.2f} percentage points. Use these results to learn the "
        "workflow, not as a final benchmark."
    )


# ---------------------------------------------------------------------------
# 13. Iris Prediction
# ---------------------------------------------------------------------------


def show_prediction(bundle):
    """Predict the species for user measurements with the trained models."""
    st.title("Predict Your Iris Flower Species")
    st.write(
        "The model uses the four flower measurements to predict the most likely "
        "Iris species."
    )
    st.caption(
        "Predictions use the three models trained on the training data. "
        "The models are cached and are not retrained for each prediction."
    )

    clean_data = bundle["clean_data"]
    encoder = bundle["encoder"]
    models = bundle["models"]

    left, right = st.columns([1.45, 1], gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Flower Measurements")
            input_cols = st.columns(2)
            sepal_sl = get_slider_range(clean_data["SepalLengthCm"])
            sepal_sw = get_slider_range(clean_data["SepalWidthCm"])
            petal_pl = get_slider_range(clean_data["PetalLengthCm"])
            petal_pw = get_slider_range(clean_data["PetalWidthCm"])

            sepal_length = input_cols[0].slider(
                "Sepal Length (cm)",
                min_value=sepal_sl[0],
                max_value=sepal_sl[1],
                value=sepal_sl[2],
                step=0.1,
                key="predict_sepal_length",
            )
            sepal_width = input_cols[1].slider(
                "Sepal Width (cm)",
                min_value=sepal_sw[0],
                max_value=sepal_sw[1],
                value=sepal_sw[2],
                step=0.1,
                key="predict_sepal_width",
            )
            petal_length = input_cols[0].slider(
                "Petal Length (cm)",
                min_value=petal_pl[0],
                max_value=petal_pl[1],
                value=petal_pl[2],
                step=0.1,
                key="predict_petal_length",
            )
            petal_width = input_cols[1].slider(
                "Petal Width (cm)",
                min_value=petal_pw[0],
                max_value=petal_pw[1],
                value=petal_pw[2],
                step=0.1,
                key="predict_petal_width",
            )
            model_name = st.selectbox(
                "Choose a model", MODEL_NAMES, key="prediction_model"
            )
            st.caption(MODEL_DESCRIPTIONS[model_name])

        button_cols = st.columns(2)
        predict_clicked = button_cols[0].button(
            "Predict Iris Species",
            type="primary",
            width="stretch",
            key="predict_button",
        )
        compare_clicked = button_cols[1].button(
            "Compare All Three Models",
            width="stretch",
            key="compare_button",
        )
        st.caption(
            "Change a measurement and click a button again to update the result. "
            "The sliders start at the median value of each feature."
        )

    with right:
        with st.container(border=True):
            st.subheader("How It Works")
            st.markdown(
                "1. Set the four measurements in centimeters.\n"
                "2. Choose one of the three trained models.\n"
                "3. Click **Predict Iris Species** to see the predicted species "
                "and the class probabilities.\n"
                "4. Click **Compare All Three Models** to see the predictions "
                "from every model for the same flower."
            )
            st.caption(
                "The input is a DataFrame with the same four feature columns "
                "and column order that the models saw during training."
            )

    if predict_clicked or compare_clicked:
        # TODO 3a: Build a one-row input table named input_data.
        # Use [sepal_length, sepal_width, petal_length, petal_width] as the
        # values and FEATURE_COLUMNS as the column names (same order as training).
        input_data = None
        if input_data is None:
            st.warning(
                "TODO 3a: Build the input_data DataFrame with the four slider "
                "values and the FEATURE_COLUMNS column names."
            )
            return
        if not np.all(np.isfinite(input_data.to_numpy(dtype=float))):
            st.error(
                "Please enter valid numeric measurements inside the allowed ranges."
            )
            return

    if predict_clicked:
        st.subheader("Prediction Result")
        try:
            model = models[model_name]
            # TODO 3b: Predict the encoded species for input_data and convert it
            # back to the species name with encoder.inverse_transform().
            prediction = None
            predicted_species = None
            if prediction is None or predicted_species is None:
                raise NotImplementedError(
                    "TODO 3b: Use model.predict(input_data)[0] and decode the "
                    "result with encoder.inverse_transform([prediction])[0]."
                )
            st.success(
                f"Predicted species: {predicted_species}   |   Model: {model_name}"
            )

            if hasattr(model, "predict_proba"):
                # TODO 3c: Get the class probabilities for this flower.
                # probabilities -> one probability per species in model.classes_
                # probability_labels -> species names in the same order
                probabilities = None
                probability_labels = None
                if probabilities is None or probability_labels is None:
                    raise NotImplementedError(
                        "TODO 3c: Use model.predict_proba(input_data)[0] and "
                        "encoder.inverse_transform(model.classes_)."
                    )
                probability_table = pd.DataFrame(
                    {
                        "Species": probability_labels,
                        "Probability": [
                            f"{value * 100:.2f}%" for value in probabilities
                        ],
                    }
                )
                table_col, chart_col = st.columns([1, 1.3])
                with table_col:
                    st.markdown("**Class probabilities**")
                    st.dataframe(
                        probability_table, hide_index=True, width="stretch"
                    )
                    st.caption(
                        "The probabilities for one flower add up to 100%. "
                        "The highest value is the model's confidence in the "
                        "predicted species."
                    )
                with chart_col:
                    show_chart(
                        make_probability_figure(
                            probabilities, probability_labels, model_name
                        ),
                        "Longer bars mean higher probability. The bar with the "
                        "largest value matches the predicted species.",
                    )
            else:
                st.info("This model does not provide class probabilities.")
        except NotImplementedError as error:
            st.warning(f"Starter mode: {error}")
        except Exception:
            st.error(
                "The prediction could not be completed. Check that all "
                "measurements are valid numbers and try again."
            )

    elif compare_clicked:
        st.subheader("All-Model Prediction Comparison")
        try:
            rows = []
            probability_columns = list(encoder.classes_)
            for name in MODEL_NAMES:
                model = models[name]
                # TODO 3d: Predict with every model in MODEL_NAMES.
                # Use model.predict(input_data)[0] and convert it to a species
                # name with encoder.inverse_transform().
                prediction = None
                predicted_species = None
                if prediction is None or predicted_species is None:
                    raise NotImplementedError(
                        "TODO 3d: Predict and decode the species for each model "
                        "in the All-Model Prediction Comparison."
                    )
                row = {
                    "Model": name,
                    "Predicted Species": predicted_species,
                }
                if hasattr(model, "predict_proba"):
                    # TODO 3e: Get and format the class probabilities for this model.
                    probabilities = None
                    labels = None
                    if probabilities is None or labels is None:
                        raise NotImplementedError(
                            "TODO 3e: Use model.predict_proba(input_data)[0] "
                            "and encoder.inverse_transform(model.classes_)."
                        )
                    for label, value in zip(labels, probabilities):
                        row[label] = f"{value * 100:.2f}%"
                else:
                    for label in probability_columns:
                        row[label] = "Not available"
                rows.append(row)
            comparison_table = pd.DataFrame(rows)[
                ["Model", "Predicted Species"] + probability_columns
            ]
            st.dataframe(comparison_table, hide_index=True, width="stretch")
            st.caption(
                "Different algorithms can give different answers for the same "
                "flower, especially when the measurements are close to a boundary "
                "between two species. The percentage columns show each model's "
                "class probabilities."
            )
        except NotImplementedError as error:
            st.warning(f"Starter mode: {error}")
        except Exception:
            st.error(
                "The model comparison could not be completed. Check the "
                "measurements and try again."
            )


# ---------------------------------------------------------------------------
# 14. About and Learning Guide
# ---------------------------------------------------------------------------


def show_learning_guide(dataset_source):
    """Explain key terms, tools, and the end-to-end workflow."""
    st.title("About and Learning Guide")
    st.write(
        "This page explains the ideas behind the dashboard in simple language. "
        "Use it as a glossary while you work through the other sections."
    )
    st.caption(f"Current dataset source: {dataset_source}")

    st.subheader("Key Terms")
    left, right = st.columns(2)
    with left:
        st.markdown("#### What is a dataset?")
        st.write(
            "A dataset is an organized table of information. In this project, "
            "each row is one Iris flower and each column is a property of that "
            "flower."
        )
        st.markdown("#### What are features?")
        st.write(
            "Features are the input columns the model uses to make a decision. "
            "Here, the features are sepal length, sepal width, petal length, and "
            "petal width."
        )
        st.markdown("#### What is a target?")
        st.write(
            "The target is the answer the model should learn to predict. Here, "
            "the target is the species name."
        )
        st.markdown("#### What is EDA?")
        st.write(
            "Exploratory Data Analysis (EDA) is the step where you summarize "
            "and plot data to understand its patterns, spread, and relationships "
            "before training a model."
        )
        st.markdown("#### What is classification?")
        st.write(
            "Classification is a supervised learning task where the model puts "
            "each example into one of a fixed set of classes. Predicting an Iris "
            "species is a classification task."
        )
    with right:
        st.markdown("#### What is training data?")
        st.write(
            "Training data is the part of the dataset the model learns from. "
            "The model sees both the features and the correct target for these "
            "flowers."
        )
        st.markdown("#### What is testing data?")
        st.write(
            "Testing data is kept separate from training. It is used only after "
            "training to check how well the model works on flowers it has not "
            "seen before."
        )
        st.markdown("#### What is accuracy?")
        st.write(
            "Accuracy is the share of all test predictions that are correct. "
            "For example, 28 correct predictions out of 30 test flowers gives "
            "an accuracy of 93.33%."
        )
        st.markdown("#### What is a confusion matrix?")
        st.write(
            "A confusion matrix is a table that compares the actual species "
            "with the predicted species. It shows which species are classified "
            "correctly and which ones are confused with each other."
        )
        st.markdown("#### What is a prediction?")
        st.write(
            "A prediction is the output of a trained model for a new input. "
            "In the Iris Prediction section, the input is four measurements and "
            "the output is the most likely species."
        )

    st.divider()
    st.subheader("The Role of Each Tool")
    tools_table = pd.DataFrame(
        {
            "Tool": [
                "Python",
                "pandas",
                "NumPy",
                "Streamlit",
                "Matplotlib",
                "Seaborn",
                "Scikit-learn",
            ],
            "Role in This Dashboard": [
                "The programming language used to write the whole application.",
                "Loads the CSV file and works with tables (DataFrames): filtering, grouping, and summaries.",
                "Provides numerical operations such as arrays, math, and summary calculations.",
                "Builds the interactive web interface: sidebar, buttons, sliders, tables, charts, and pages.",
                "Creates basic figures such as bar charts, histograms, scatter plots, and box plots.",
                "Creates statistical charts, including heatmaps and the pair plot, with less code.",
                "Provides the train-test split, the three machine learning models, and the evaluation metrics.",
            ],
        }
    )
    st.dataframe(tools_table, hide_index=True, width="stretch")

    st.divider()
    st.subheader("The Complete Data Science Workflow")
    st.markdown(
        "1. **Load:** read `Iris.csv` (or the Scikit-learn fallback) and check the required columns.\n"
        "2. **Explore:** view the rows, data types, missing values, and basic statistics.\n"
        "3. **Clean:** handle missing values and duplicates, then separate features (X) from the target (y).\n"
        "4. **Preprocess:** encode the species labels as numbers with `LabelEncoder`.\n"
        "5. **EDA:** summarize each feature, count species, and study correlations.\n"
        "6. **Visualize:** draw histograms, scatter plots, box plots, a pair plot, and a heatmap.\n"
        "7. **Split:** keep 80% of the flowers for training and 20% for testing, with the same species balance in both parts.\n"
        "8. **Train:** fit Decision Tree, KNN, and Logistic Regression on the training data only.\n"
        "9. **Evaluate and compare:** calculate accuracy, precision, recall, F1-score, and confusion matrices on the test data.\n"
        "10. **Predict:** use the trained models to predict the species of a new flower from its four measurements."
    )

    st.info(
        "**About this dashboard.** It is a teaching example for undergraduate "
        "BS Data Science students. The test set contains only 30 flowers, so the "
        "scores are for learning, not for a final benchmark. The dataset comes "
        "from the Kaggle UCI Iris dataset (https://www.kaggle.com/datasets/uciml/iris). "
        "If `Iris.csv` is missing or invalid, the app uses the built-in Iris "
        "dataset from Scikit-learn so that the lesson can continue."
    )


# ---------------------------------------------------------------------------
# 15. Sidebar navigation and main application
# ---------------------------------------------------------------------------


def main():
    """Build the sidebar and show the selected page."""
    apply_custom_css()
    sns.set_theme(style="whitegrid")

    cleaning_message = ""
    try:
        raw_data, dataset_source, load_notes = load_dataset()
        try:
            clean_data = prepare_data(raw_data)
        except NotImplementedError as error:
            clean_data = raw_data.copy()
            cleaning_message = str(error)
    except Exception:
        st.error(
            "The Iris dataset could not be loaded. Check that the project files "
            "and the required packages are installed, then restart the app."
        )
        st.stop()

    if clean_data.empty:
        st.error(
            "No usable rows remain after cleaning. Check Iris.csv, or remove the "
            "file to use the built-in Scikit-learn dataset."
        )
        st.stop()

    st.sidebar.title("Iris Dashboard")
    st.sidebar.caption("Data Science & Machine Learning")
    st.sidebar.caption("Student lab starter")
    page = st.sidebar.radio("Sections", PAGE_NAMES, key="navigation")

    st.sidebar.markdown("---")
    st.sidebar.caption("**Dataset source**")
    st.sidebar.caption(dataset_source)
    if load_notes:
        st.sidebar.caption("Fallback dataset is in use. See Home Dashboard for details.")

    st.sidebar.markdown("---")
    st.sidebar.caption("**Workflow**")
    st.sidebar.caption("Load → Explore → Clean → Visualize → Train → Evaluate → Predict")
    st.sidebar.markdown("---")
    st.sidebar.caption(
        "For undergraduate BS Data Science students. Built with Python, "
        "Streamlit, and Scikit-learn."
    )

    # The trained models are loaded only on pages that need them.
    bundle = None
    if page in MODEL_PAGES:
        bundle = get_model_bundle()
        if bundle is None:
            return

    if cleaning_message and page in (
        "Home Dashboard",
        "Exploratory Data Analysis",
        "Data Visualization",
    ):
        st.info(
            f"**Starter mode:** {cleaning_message} This page uses the raw "
            "dataset until TODO 1 is complete."
        )

    if page == "Home Dashboard":
        show_home(raw_data, clean_data, dataset_source, load_notes)
    elif page == "Dataset Explorer":
        show_dataset_explorer(raw_data, dataset_source)
    elif page == "Data Cleaning and Preprocessing":
        show_data_cleaning(raw_data, dataset_source)
    elif page == "Exploratory Data Analysis":
        show_eda(clean_data)
    elif page == "Data Visualization":
        show_visualization(clean_data)
    elif page == "Machine Learning":
        show_machine_learning(bundle)
    elif page == "Model Evaluation":
        show_model_evaluation(bundle)
    elif page == "Model Comparison":
        show_model_comparison(bundle)
    elif page == "Iris Prediction":
        show_prediction(bundle)
    elif page == "About and Learning Guide":
        show_learning_guide(dataset_source)


if __name__ == "__main__":
    main()











