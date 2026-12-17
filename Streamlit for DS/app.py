"""
Data Science and Machine Learning Learning Dashboard

This single-file Streamlit application is a classroom demonstration for
undergraduate students in Introduction to Data Science. It uses the Iris
flower dataset to show data exploration, EDA, charts, classification models,
model comparison, and interactive predictions.

Run the application from the project folder with:

    streamlit run app.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier


# ---------------------------------------------------------------------------
# 1. Page configuration and shared settings
# ---------------------------------------------------------------------------

# set_page_config() must be the first Streamlit command in the application.
st.set_page_config(
    page_title="Data Science and Machine Learning Learning Dashboard",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Use a clean chart style for all matplotlib and seaborn figures.
sns.set_theme(style="whitegrid")

# The four numerical measurements used as model features.
FEATURE_COLUMNS = [
    "SepalLengthCm",
    "SepalWidthCm",
    "PetalLengthCm",
    "PetalWidthCm",
]

TARGET_COLUMN = "Species"

# Readable names used in chart titles and axis labels.
FEATURE_LABELS = {
    "SepalLengthCm": "Sepal Length",
    "SepalWidthCm": "Sepal Width",
    "PetalLengthCm": "Petal Length",
    "PetalWidthCm": "Petal Width",
}

# The three flower species in the Iris dataset.
SPECIES_ORDER = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]

# A fixed colour for each species, so charts look consistent.
SPECIES_COLORS = {
    "Iris-setosa": "#4C78A8",
    "Iris-versicolor": "#F58518",
    "Iris-virginica": "#54A24B",
}

# The three beginner-friendly classification models used in this lesson.
MODEL_NAMES = ["Decision Tree", "KNN", "Logistic Regression"]
MODEL_COLORS = ["#4C78A8", "#F58518", "#54A24B"]

PAGE_NAMES = [
    "Home / Dashboard",
    "Dataset Explorer",
    "Exploratory Data Analysis",
    "Data Visualization",
    "Machine Learning",
    "Model Comparison",
    "Make Predictions",
    "About / Learning Guide",
]


# ---------------------------------------------------------------------------
# 2. Load the dataset and prepare the data
# ---------------------------------------------------------------------------


@st.cache_data
def load_data():
    """
    Load the Iris dataset from the local Iris.csv file.

    If the file is missing or cannot be used, load the built-in Iris dataset
    from Scikit-learn instead. The function returns the table and a short
    description of the data source.
    """
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Iris.csv")

    if os.path.exists(csv_path):
        try:
            iris_data = pd.read_csv(csv_path)

            # Remove spaces around column names.
            iris_data.columns = [str(column).strip() for column in iris_data.columns]

            # Remove unnecessary index columns such as Id or Unnamed: 0.
            index_columns = []
            for column in iris_data.columns:
                if column.lower() == "id" or column.lower().startswith("unnamed"):
                    index_columns.append(column)
            iris_data = iris_data.drop(columns=index_columns)

            # Keep only the columns needed by the application.
            if all(column in iris_data.columns for column in required_columns):
                iris_data = iris_data[required_columns].copy()
                iris_data[TARGET_COLUMN] = iris_data[TARGET_COLUMN].astype(str).str.strip()

                # Convert the feature columns to numbers.
                for column in FEATURE_COLUMNS:
                    iris_data[column] = pd.to_numeric(iris_data[column], errors="coerce")

                species_found = set(iris_data[TARGET_COLUMN].dropna().unique())
                if species_found == set(SPECIES_ORDER):
                    return iris_data, "Local file: Iris.csv (Kaggle Iris dataset)"
        except Exception:
            # If the local file is broken, use the fallback dataset below.
            pass

    # Fallback: the built-in Iris dataset from Scikit-learn.
    fallback = load_iris(as_frame=True)
    iris_data = fallback.data.copy()
    iris_data.columns = FEATURE_COLUMNS
    iris_data[TARGET_COLUMN] = [
        "Iris-" + name for name in fallback.target_names[fallback.target]
    ]
    iris_data = iris_data[required_columns]
    return iris_data, "Scikit-learn built-in Iris dataset (fallback)"


def prepare_data(iris_data):
    """
    Return a clean copy of the data for analysis and model training.

    Rows with missing measurements or a missing species name are removed.
    """
    data = iris_data.copy()
    for column in FEATURE_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])
    data = data.reset_index(drop=True)
    return data


def get_species_order(data):
    """Return the species that are present in the data, in a fixed order."""
    present_species = data[TARGET_COLUMN].unique()
    return [species for species in SPECIES_ORDER if species in present_species]


# ---------------------------------------------------------------------------
# 3. Train the models once and calculate their results
# ---------------------------------------------------------------------------


@st.cache_resource
def train_and_evaluate_models():
    """
    Train the three models and calculate all evaluation results.

    Streamlit caches the result with st.cache_resource. This means the models
    are trained once for the application cache lifecycle. A rerun (for example,
    a click on a button or a slider move) reuses the same trained models.
    """
    iris_data, _dataset_source = load_data()
    data = prepare_data(iris_data)

    # X contains the four flower measurements. y contains the correct species.
    X = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN]

    # Use the same split for all three models. stratify=y keeps the species
    # proportions the same in the training part and the testing part.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Create the three beginner-friendly classification models.
    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Logistic Regression": LogisticRegression(max_iter=200),
    }

    results = {}

    for model_name in MODEL_NAMES:
        # Pick the model, then train it with the training data.
        model = models[model_name]
        model.fit(X_train, y_train)

        # Predict the species of the test flowers.
        y_pred = model.predict(X_test)

        # Calculate the evaluation results.
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(
            y_test,
            y_pred,
            output_dict=True,
            zero_division=0,
        )
        class_labels = list(model.classes_)
        matrix = confusion_matrix(y_test, y_pred, labels=class_labels)

        results[model_name] = {
            "accuracy": accuracy,
            "predictions": y_pred,
            "report": pd.DataFrame(report).transpose(),
            "confusion_matrix": matrix,
            "labels": class_labels,
        }

    # Return everything the dashboard pages need. The trained models are stored
    # in the "models" dictionary and are reused by the Make Predictions page.
    return {
        "models": models,
        "results": results,
        "X": X,
        "y": y,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }


# ---------------------------------------------------------------------------
# 4. Small helper functions for tables and charts
# ---------------------------------------------------------------------------


def format_classification_report(report):
    """Make the classification report table easier to read."""
    table = report.copy()
    table.columns = ["Precision", "Recall", "F1-score", "Support"]
    table["Precision"] = table["Precision"].round(2)
    table["Recall"] = table["Recall"].round(2)
    table["F1-score"] = table["F1-score"].round(2)
    table["Support"] = table["Support"].round(0).astype(int)
    table.index.name = "Class or average"
    return table


def make_confusion_matrix_figure(matrix, labels, title):
    """Create a simple seaborn heatmap for a confusion matrix."""
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted species")
    ax.set_ylabel("Actual species")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    return fig


def show_chart(fig, explanation):
    """Show a matplotlib or seaborn figure and close it to save memory."""
    fig.tight_layout()
    st.pyplot(fig)
    st.markdown(explanation)
    plt.close(fig)


def get_slider_settings(series):
    """Get slider limits and a default value from a column of numbers."""
    minimum = float(np.floor(series.min() * 10) / 10)
    maximum = float(np.ceil(series.max() * 10) / 10)
    default = float(round(series.median(), 1))
    return minimum, maximum, default


def show_dataset_source(dataset_source):
    """Tell the user which dataset source is being used."""
    if dataset_source.startswith("Scikit-learn"):
        st.warning(
            "The local file Iris.csv was not found or could not be read. "
            "The application is using the built-in Iris dataset from "
            "Scikit-learn instead."
        )
    st.caption("Dataset source: " + dataset_source)


# ---------------------------------------------------------------------------
# 5. Section 1: Home / Dashboard
# ---------------------------------------------------------------------------


def show_home(iris_data, data, dataset_source):
    """Show the main dashboard with key metrics and a visual summary."""
    # Application header.
    st.title("Data Science and Machine Learning Learning Dashboard")
    st.subheader(
        "An Interactive Learning Application Using Python, Streamlit and Scikit-learn"
    )
    st.markdown(
        "Welcome! This dashboard is a classroom guide to a complete basic Data "
        "Science workflow. Explore the Iris flower dataset, make charts, train "
        "three classification models, compare them, and try your own prediction."
    )
    show_dataset_source(dataset_source)

    st.divider()

    # Key metrics.
    st.header("Key Metrics")
    total_records = len(data)
    total_features = len(FEATURE_COLUMNS)
    total_species = data[TARGET_COLUMN].nunique()
    missing_values = int(
        iris_data[FEATURE_COLUMNS + [TARGET_COLUMN]].isna().sum().sum()
    )

    metric_columns = st.columns(4)
    metric_columns[0].metric("Total Records", total_records)
    metric_columns[1].metric("Total Features", total_features)
    metric_columns[2].metric("Number of Species", total_species)
    metric_columns[3].metric("Number of Missing Values", missing_values)
    st.caption(
        "Total Features counts the four numerical measurements. Species is the target."
    )

    st.divider()

    # Dataset overview.
    st.header("Dataset Overview")
    st.markdown(
        "The **Iris dataset** contains measurements of iris flowers. Each row is "
        "one flower. We have four measurements and one species name for each flower. "
        "The dataset has three species, with 50 flowers from each species."
    )

    st.subheader("First Five Records")
    st.dataframe(data.head(5), hide_index=True, width="stretch")

    feature_column, species_column = st.columns(2)

    with feature_column:
        st.subheader("The Four Features")
        st.markdown(
            "- **SepalLengthCm:** the length of the sepal, in centimeters.\n"
            "- **SepalWidthCm:** the width of the sepal, in centimeters.\n"
            "- **PetalLengthCm:** the length of the petal, in centimeters.\n"
            "- **PetalWidthCm:** the width of the petal, in centimeters."
        )
        st.caption("These four numerical columns are the model features (X).")

    with species_column:
        st.subheader("The Three Species")
        st.markdown(
            "- **Iris-setosa:** usually has short and narrow petals.\n"
            "- **Iris-versicolor:** usually has medium-sized petals.\n"
            "- **Iris-virginica:** usually has long and wide petals."
        )
        st.caption("The Species column is the target (y) that we want to predict.")

    st.divider()

    # Visual summary.
    st.header("Visual Summary")
    species_order = get_species_order(data)
    counts = data[TARGET_COLUMN].value_counts().reindex(species_order)

    chart_column, summary_column = st.columns([1.5, 1])

    with chart_column:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(
            counts.index,
            counts.values,
            color=[SPECIES_COLORS[species] for species in counts.index],
            width=0.6,
        )
        ax.set_title("Species Distribution")
        ax.set_xlabel("Species")
        ax.set_ylabel("Number of flowers")
        for index, value in enumerate(counts.values):
            ax.text(index, value + 1, str(value), ha="center")
        ax.set_ylim(0, counts.max() + 15)
        show_chart(
            fig,
            "**How to read this chart:** each bar shows how many flowers belong "
            "to one species. This dataset has 50 flowers of each species.",
        )

    with summary_column:
        st.subheader("Average Measurements")
        average_petal_length = data["PetalLengthCm"].mean()
        average_sepal_length = data["SepalLengthCm"].mean()
        st.metric("Average Petal Length", f"{average_petal_length:.2f} cm")
        st.metric("Average Sepal Length", f"{average_sepal_length:.2f} cm")
        st.caption("Averages are calculated from all complete rows in the dataset.")

    st.info(
        "Use the sidebar to open the other sections. Each section teaches one "
        "part of the Data Science workflow."
    )


# ---------------------------------------------------------------------------
# 6. Section 2: Dataset Explorer
# ---------------------------------------------------------------------------


def show_dataset_explorer(iris_data):
    """Let students inspect the dataset, its structure, and single columns."""
    st.title("Dataset Explorer")
    st.markdown(
        "Use this page to look closely at the data before doing any analysis. "
        "You can view the full table, check the shape, read the data types, and "
        "explore one column at a time."
    )
    st.info(
        "The Id column from the original CSV file is removed when the data is "
        "loaded, because it is only a row number and not a flower measurement."
    )

    species_order = get_species_order(iris_data)

    tab_full, tab_rows, tab_structure, tab_statistics, tab_missing, tab_column = (
        st.tabs(
            [
                "Complete Dataset",
                "First and Last Rows",
                "Shape and Species",
                "Statistics",
                "Missing Values",
                "Column Explorer",
            ]
        )
    )

    # Tab 1: complete dataset with a simple species filter.
    with tab_full:
        st.subheader("Complete Dataset")
        st.markdown(
            "Select a species to filter the table, or choose **All species** to "
            "see every record. You can scroll, sort, and resize columns in the table."
        )
        species_filter = st.selectbox(
            "Filter by species",
            ["All species"] + species_order,
            key="explorer_species_filter",
        )

        if species_filter == "All species":
            filtered_data = iris_data
        else:
            filtered_data = iris_data[
                iris_data[TARGET_COLUMN] == species_filter
            ]

        st.write(
            "Showing",
            len(filtered_data),
            "of",
            len(iris_data),
            "records.",
        )
        st.dataframe(filtered_data, hide_index=True, width="stretch")

    # Tab 2: first rows and last rows.
    with tab_rows:
        st.subheader("First and Last Rows")
        preview_rows = st.number_input(
            "How many rows do you want to see?",
            min_value=1,
            max_value=10,
            value=5,
            step=1,
            key="explorer_preview_rows",
        )
        st.caption("The default is five rows. This is the usual way to peek at a new dataset.")

        first_column, last_column = st.columns(2)
        with first_column:
            st.markdown(f"**First {preview_rows} rows**")
            st.dataframe(iris_data.head(preview_rows), hide_index=True, width="stretch")
        with last_column:
            st.markdown(f"**Last {preview_rows} rows**")
            st.dataframe(iris_data.tail(preview_rows), hide_index=True, width="stretch")

    # Tab 3: shape, column names, data types, and species counts.
    with tab_structure:
        st.subheader("Shape and Species")
        structure_columns = st.columns(3)
        structure_columns[0].metric("Rows", iris_data.shape[0])
        structure_columns[1].metric("Columns", iris_data.shape[1])
        structure_columns[2].metric("Unique Species", iris_data[TARGET_COLUMN].nunique())

        st.markdown("**Dataset shape:** " + str(iris_data.shape))
        st.markdown("**Column names:** " + ", ".join(iris_data.columns))
        st.markdown("**Unique species:** " + ", ".join(species_order))

        st.markdown("**Data types**")
        data_types = pd.DataFrame(
            {
                "Column": iris_data.columns,
                "Data Type": iris_data.dtypes.astype(str).values,
            }
        )
        st.dataframe(data_types, hide_index=True, width="stretch")

        st.markdown("**Species counts**")
        species_counts = (
            iris_data[TARGET_COLUMN]
            .value_counts()
            .reindex(species_order)
            .reset_index()
        )
        species_counts.columns = ["Species", "Count"]
        st.dataframe(species_counts, hide_index=True, width="stretch")

    # Tab 4: descriptive statistics.
    with tab_statistics:
        st.subheader("Descriptive Statistics")
        st.markdown(
            "The `describe()` function gives a quick summary of every numerical "
            "column: count, mean, standard deviation, minimum, quartiles, and maximum."
        )
        st.dataframe(iris_data.describe().round(2), width="stretch")
        st.caption(
            "Count is the number of values. The 50% value is the median. "
            "The 25% and 75% values are the first and third quartiles."
        )

    # Tab 5: missing values.
    with tab_missing:
        st.subheader("Missing Values")
        missing_table = pd.DataFrame(
            {
                "Column": iris_data.columns,
                "Missing Values": iris_data.isna().sum().values,
            }
        )
        st.dataframe(missing_table, hide_index=True, width="stretch")
        total_missing = int(iris_data.isna().sum().sum())
        if total_missing == 0:
            st.success("This dataset has no missing values. Every cell contains a value.")
        else:
            st.warning(f"This dataset has {total_missing} missing values in total.")

    # Tab 6: explore one selected column.
    with tab_column:
        st.subheader("Column Explorer")
        selected_column = st.selectbox(
            "Select a column to explore",
            list(iris_data.columns),
            key="explorer_selected_column",
        )

        unique_values = iris_data[selected_column].dropna().unique()
        if pd.api.types.is_numeric_dtype(iris_data[selected_column]):
            sorted_values = np.sort(unique_values)
        else:
            sorted_values = sorted(unique_values)

        st.write(
            "The column",
            selected_column,
            "has",
            len(sorted_values),
            "unique values.",
        )
        st.dataframe(
            pd.DataFrame({selected_column: sorted_values}),
            hide_index=True,
            width="stretch",
        )

        if pd.api.types.is_numeric_dtype(iris_data[selected_column]):
            st.markdown(f"**Basic statistics for {selected_column}**")
            statistics = iris_data[selected_column].describe().round(2)
            st.dataframe(
                statistics.to_frame(name="Value"),
                width="stretch",
            )
        else:
            st.info(
                "This column is not numerical, so it does not have numerical "
                "statistics such as a mean or a median."
            )


# ---------------------------------------------------------------------------
# 7. Section 3: Exploratory Data Analysis (EDA)
# ---------------------------------------------------------------------------


def show_eda(iris_data, data):
    """Show simple numerical, categorical, missing-value, and correlation analysis."""
    st.title("Exploratory Data Analysis (EDA)")
    st.markdown(
        "**Exploratory Data Analysis (EDA)** means looking at the data carefully "
        "before building a model. We check typical values, the spread of the data, "
        "the number of flowers in each species, missing values, and relationships "
        "between measurements."
    )
    st.info(
        "EDA helps us understand the dataset and spot problems early. In this "
        "section, we use simple summaries and one correlation heatmap."
    )

    species_order = get_species_order(data)

    # Numerical analysis.
    st.header("Numerical Analysis")
    selected_feature = st.selectbox(
        "Select a numerical feature",
        FEATURE_COLUMNS,
        key="eda_feature",
    )
    feature_series = data[selected_feature]
    st.caption(
        f"{selected_feature} is shown as {FEATURE_LABELS[selected_feature]} in the charts."
    )

    numeric_columns = st.columns(5)
    numeric_columns[0].metric("Mean", f"{feature_series.mean():.2f}")
    numeric_columns[1].metric("Median", f"{feature_series.median():.2f}")
    numeric_columns[2].metric("Minimum", f"{feature_series.min():.2f}")
    numeric_columns[3].metric("Maximum", f"{feature_series.max():.2f}")
    numeric_columns[4].metric("Standard Deviation", f"{feature_series.std():.2f}")

    st.markdown(
        "The **mean** is the average. The **median** is the middle value when the "
        "numbers are sorted. The **standard deviation** tells us how spread out "
        "the values are. A larger value means the measurements vary more."
    )

    st.divider()

    # Categorical analysis.
    st.header("Categorical Analysis")
    counts = data[TARGET_COLUMN].value_counts().reindex(species_order)
    percentages = counts / counts.sum() * 100
    species_table = pd.DataFrame(
        {
            "Species": species_order,
            "Frequency": counts.values,
            "Percentage (%)": percentages.round(2).values,
        }
    )
    st.dataframe(species_table, hide_index=True, width="stretch")
    st.markdown(
        "The **frequency** is the number of flowers in a species. The "
        "**percentage** shows how large that group is compared with the whole dataset. "
        "Here, each species has 50 flowers, so each species is one third of the data."
    )

    st.divider()

    # Missing value analysis.
    st.header("Missing Value Analysis")
    missing_counts = pd.DataFrame(
        {
            "Column": iris_data.columns,
            "Missing Values": iris_data.isna().sum().values,
        }
    )
    st.dataframe(missing_counts, hide_index=True, width="stretch")
    total_missing = int(iris_data.isna().sum().sum())
    if total_missing == 0:
        st.success("There are no missing values in this dataset.")
    else:
        st.warning(
            f"There are {total_missing} missing values. Rows with missing "
            "measurements are removed before model training."
        )

    st.divider()

    # Correlation analysis.
    st.header("Correlation Analysis")
    st.markdown(
        "**Correlation** is a number between -1 and +1. It tells us how strongly "
        "two numerical features move together in a straight-line pattern.\n\n"
        "- A value near **+1** means that when one feature increases, the other "
        "tends to increase too.\n"
        "- A value near **-1** means that when one feature increases, the other "
        "tends to decrease.\n"
        "- A value near **0** means there is little straight-line relationship.\n\n"
        "Correlation does **not** prove that one feature causes the other to change."
    )

    correlation = data[FEATURE_COLUMNS].corr()

    with st.expander("View the correlation matrix as a table"):
        st.dataframe(correlation.round(2), width="stretch")

    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "Correlation"},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap of Iris Measurements")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Feature")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    show_chart(
        fig,
        "**How to read this heatmap:** each cell shows the correlation between "
        "two features. Dark red means a strong positive correlation. Dark blue "
        "means a negative correlation. Values near zero are light in colour.",
    )


# ---------------------------------------------------------------------------
# 8. Section 4: Data Visualization
# ---------------------------------------------------------------------------


def show_visualization(data):
    """Show six charts with interactive feature selection."""
    st.title("Data Visualization")
    st.markdown(
        "Charts help us see patterns that are hard to notice in a table. Use the "
        "tabs below to open each chart. Matplotlib and seaborn create the figures, "
        "and `st.pyplot()` shows them on the page."
    )

    species_order = get_species_order(data)

    tab_bar, tab_hist, tab_scatter, tab_box, tab_pair, tab_heatmap = st.tabs(
        [
            "Bar Chart",
            "Histogram",
            "Scatter Plot",
            "Box Plot",
            "Pair Plot",
            "Correlation Heatmap",
        ]
    )

    # Chart 1: bar chart of species counts.
    with tab_bar:
        st.subheader("Chart 1: Bar Chart")
        st.markdown("A bar chart compares the number of records in each species.")
        counts = data[TARGET_COLUMN].value_counts().reindex(species_order)

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(
            counts.index,
            counts.values,
            color=[SPECIES_COLORS[species] for species in counts.index],
            width=0.6,
        )
        ax.set_title("Number of Flowers in Each Species")
        ax.set_xlabel("Species")
        ax.set_ylabel("Number of records")
        for index, value in enumerate(counts.values):
            ax.text(index, value + 1, str(value), ha="center")
        ax.set_ylim(0, counts.max() + 15)
        show_chart(
            fig,
            "**How to read this chart:** the height of each bar is the number of "
            "flowers in that species. This dataset is balanced: 50 flowers per species.",
        )

    # Chart 2: histogram of one selected feature.
    with tab_hist:
        st.subheader("Chart 2: Histogram")
        st.markdown(
            "A histogram groups numbers into small ranges and shows how many "
            "flowers fall into each range."
        )
        histogram_feature = st.selectbox(
            "Select a feature for the histogram",
            FEATURE_COLUMNS,
            index=2,
            key="viz_hist_feature",
        )

        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.histplot(
            data=data,
            x=histogram_feature,
            bins=20,
            kde=True,
            color="#4C78A8",
            ax=ax,
        )
        mean_value = data[histogram_feature].mean()
        ax.axvline(
            mean_value,
            color="#D62728",
            linestyle="--",
            linewidth=1.5,
            label=f"Mean = {mean_value:.2f} cm",
        )
        feature_label = FEATURE_LABELS[histogram_feature]
        ax.set_title(f"Distribution of {feature_label}")
        ax.set_xlabel(f"{feature_label} (cm)")
        ax.set_ylabel("Number of flowers")
        ax.legend()
        show_chart(
            fig,
            "**How to read this chart:** each bar counts flowers in a small "
            "measurement range. The smooth curve shows the overall shape. The "
            "dashed line marks the mean.",
        )

    # Chart 3: scatter plot of two selected features.
    with tab_scatter:
        st.subheader("Chart 3: Scatter Plot")
        st.markdown(
            "A scatter plot puts one feature on the x-axis and another feature on "
            "the y-axis. Each dot is one flower. Colours show the species."
        )

        scatter_columns = st.columns(2)
        with scatter_columns[0]:
            x_feature = st.selectbox(
                "Select the X-axis feature",
                FEATURE_COLUMNS,
                index=2,
                key="viz_scatter_x",
            )
        with scatter_columns[1]:
            y_feature = st.selectbox(
                "Select the Y-axis feature",
                FEATURE_COLUMNS,
                index=3,
                key="viz_scatter_y",
            )

        if x_feature == y_feature:
            st.info(
                "The X-axis and Y-axis use the same feature. Choose two different "
                "features to see how they relate."
            )
        else:
            fig, ax = plt.subplots(figsize=(8, 4.8))
            sns.scatterplot(
                data=data,
                x=x_feature,
                y=y_feature,
                hue=TARGET_COLUMN,
                hue_order=species_order,
                palette=SPECIES_COLORS,
                s=70,
                alpha=0.85,
                ax=ax,
            )
            ax.set_title(
                f"{FEATURE_LABELS[x_feature]} vs {FEATURE_LABELS[y_feature]}"
            )
            ax.set_xlabel(f"{FEATURE_LABELS[x_feature]} (cm)")
            ax.set_ylabel(f"{FEATURE_LABELS[y_feature]} (cm)")
            ax.legend(title="Species", bbox_to_anchor=(1.02, 1), loc="upper left")
            show_chart(
                fig,
                "**How to read this chart:** each colour is a different species. "
                "If the colour groups form separate clusters, the two features "
                "are useful for telling the species apart.",
            )

    # Chart 4: box plot of one feature by species.
    with tab_box:
        st.subheader("Chart 4: Box Plot")
        st.markdown(
            "A box plot compares the distribution of one numerical feature across "
            "the three species."
        )
        box_feature = st.selectbox(
            "Select a feature for the box plot",
            FEATURE_COLUMNS,
            index=2,
            key="viz_box_feature",
        )

        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.boxplot(
            data=data,
            x=TARGET_COLUMN,
            y=box_feature,
            hue=TARGET_COLUMN,
            order=species_order,
            hue_order=species_order,
            palette=SPECIES_COLORS,
            legend=False,
            ax=ax,
        )
        box_label = FEATURE_LABELS[box_feature]
        ax.set_title(f"Box Plot of {box_label} by Species")
        ax.set_xlabel("Species")
        ax.set_ylabel(f"{box_label} (cm)")
        show_chart(
            fig,
            "**How to read a box plot:** the box holds the middle half of the "
            "values. The line inside the box is the median. The whiskers show the "
            "usual range, and dots outside them are unusually high or low values.",
        )

    # Chart 5: optional pair plot of all four features.
    with tab_pair:
        st.subheader("Chart 5: Pair Plot")
        st.markdown(
            "A pair plot shows scatter plots for every pair of features in one "
            "grid. It is a quick way to look at many relationships at the same time."
        )
        show_pair_plot = st.checkbox(
            "Generate the pair plot (it may take a few seconds)",
            value=False,
            key="viz_show_pair_plot",
        )

        if show_pair_plot:
            # Rename the feature columns so the chart labels are easy to read.
            readable_names = {
                column: FEATURE_LABELS[column] for column in FEATURE_COLUMNS
            }
            pair_data = data[FEATURE_COLUMNS + [TARGET_COLUMN]].rename(
                columns=readable_names
            )

            pair_grid = sns.pairplot(
                pair_data,
                hue=TARGET_COLUMN,
                hue_order=species_order,
                palette=SPECIES_COLORS,
                corner=True,
                diag_kind="hist",
                height=1.8,
                plot_kws={"s": 25, "alpha": 0.8},
            )
            pair_grid.figure.suptitle("Pair Plot of All Four Features", y=1.02)
            st.pyplot(pair_grid.figure)
            st.markdown(
                "**How to read this chart:** each dot is one flower. Each small "
                "scatter plot compares two features. Colours show the species. The "
                "diagonal plots show the distribution of each single feature."
            )
            plt.close(pair_grid.figure)
        else:
            st.info(
                "Tick the box above to create the pair plot. It is optional because "
                "it creates 16 small plots, so it takes a little longer than the "
                "other charts."
            )

    # Chart 6: correlation heatmap.
    with tab_heatmap:
        st.subheader("Chart 6: Correlation Heatmap")
        st.markdown(
            "A correlation heatmap shows how strongly each pair of numerical "
            "features is related. The value is always between -1 and +1."
        )
        correlation = data[FEATURE_COLUMNS].corr()

        fig, ax = plt.subplots(figsize=(8, 5.5))
        sns.heatmap(
            correlation,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            square=True,
            linewidths=0.5,
            cbar_kws={"label": "Correlation"},
            ax=ax,
        )
        ax.set_title("Correlation Heatmap of Iris Measurements")
        ax.set_xlabel("Feature")
        ax.set_ylabel("Feature")
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
        show_chart(
            fig,
            "**How to read this heatmap:** warm colours show a positive "
            "relationship, and cool colours show a negative relationship. For "
            "example, a strong positive value means that two measurements tend to "
            "grow together.",
        )


# ---------------------------------------------------------------------------
# 9. Section 5: Machine Learning
# ---------------------------------------------------------------------------


def show_machine_learning(bundle):
    """Explain the Machine Learning steps and show the model results."""
    st.title("Machine Learning")
    st.markdown(
        "**Machine Learning** gives a computer many examples and lets it learn "
        "patterns from those examples. After learning, the computer can make "
        "predictions about new examples."
    )

    st.subheader("Key Ideas in Simple Words")
    st.markdown(
        "- **Supervised learning:** we train the computer with examples that "
        "include the correct answer. The Iris dataset is a supervised learning "
        "dataset because every flower has a known species.\n"
        "- **Classification:** a supervised learning task where the answer is a "
        "category. Here, the answer is one of three flower species.\n"
        "- **Features:** the input values used to make a prediction. Here, the "
        "features are the four flower measurements.\n"
        "- **Target variable:** the value we want to predict. Here, the target is "
        "the species of the flower.\n"
        "- **Training data:** the examples used to teach the model.\n"
        "- **Testing data:** examples kept separate from training. We use them to "
        "check how well the model works on flowers it has not seen before.\n"
        "- **Machine learning model:** a set of rules or numbers learned from the "
        "training data. We give it four measurements and it returns a prediction."
    )

    st.divider()

    # Step 1: separate features and target.
    st.header("Step 1: Prepare the Dataset")
    st.markdown(
        "First, we separate the data into **X** (features) and **y** (target). "
        "X contains the four flower measurements. y contains the correct species. "
        "We keep them separate because the model must learn to predict the species "
        "from the measurements. The species must not be one of the inputs."
    )

    X = bundle["X"]
    y = bundle["y"]

    shape_columns = st.columns(2)
    shape_columns[0].metric("Shape of X (features)", str(X.shape))
    shape_columns[1].metric("Shape of y (target)", str(y.shape))

    x_column, y_column = st.columns([1.4, 1])
    with x_column:
        st.markdown("**First five rows of X (features)**")
        st.dataframe(X.head(), hide_index=True, width="stretch")
    with y_column:
        st.markdown("**First five values of y (target)**")
        st.dataframe(y.head().to_frame(), hide_index=True, width="stretch")

    st.caption(
        "There are four features, so X has four columns. y has one column: the species."
    )

    st.divider()

    # Step 2: train-test split.
    st.header("Step 2: Split the Data into Training and Testing Parts")

    with st.expander("What is train_test_split()?", expanded=True):
        st.markdown(
            "This function divides our dataset into two parts:\n"
            "- **Training data:** used to teach the model.\n"
            "- **Testing data:** used to evaluate the model on data it has not "
            "seen before.\n\n"
            "We use 20% of the flowers for testing and 80% for training. "
            "`random_state=42` makes the split the same every time the app runs. "
            "`stratify=y` keeps the same species proportions in both parts."
        )

    st.code(
        "X_train, X_test, y_train, y_test = train_test_split(\n"
        "    X, y, test_size=0.2, random_state=42, stratify=y\n"
        ")",
        language="python",
    )

    split_columns = st.columns(3)
    split_columns[0].metric("Training Records", len(bundle["X_train"]))
    split_columns[1].metric("Testing Records", len(bundle["X_test"]))
    split_columns[2].metric("Test Size", "20%")
    st.markdown(
        f"In this split, **{len(bundle['X_train'])} flowers** are used for training "
        f"and **{len(bundle['X_test'])} flowers** are used for testing. "
        "The test flowers are never used to teach the models."
    )

    st.divider()

    # Step 3: train the three models.
    st.header("Step 3: Train Three Machine Learning Models")
    st.markdown(
        "We train three simple classification models. All three use the same "
        "training data and are tested on the same test data."
    )

    model_columns = st.columns(3)

    with model_columns[0]:
        st.subheader("Decision Tree")
        st.markdown(
            "A **decision tree** asks a series of yes/no questions about the "
            "measurements. For example: *Is the petal length less than 2.5 cm?* "
            "We follow the branches until we reach a species at a leaf.\n\n"
            "It is easy to understand, but it can sometimes memorise the training "
            "data too closely."
        )
        st.markdown("**Model code:** `DecisionTreeClassifier(random_state=42)`")

    with model_columns[1]:
        st.subheader("K-Nearest Neighbors (KNN)")
        st.markdown(
            "**KNN** stores the training examples. To classify a new flower, it "
            "finds the **5 nearest** training flowers and lets them vote. The "
            "species with the most votes wins.\n\n"
            "It is simple and needs no complex formula, but it must keep the "
            "training data to make predictions."
        )
        st.markdown("**Model code:** `KNeighborsClassifier(n_neighbors=5)`")

    with model_columns[2]:
        st.subheader("Logistic Regression")
        st.markdown(
            "**Logistic Regression** calculates a score for each species from the "
            "four measurements. It turns the scores into probabilities and chooses "
            "the species with the highest probability.\n\n"
            "The name includes the word *regression*, but here it is used for "
            "**classification** (predicting a category)."
        )
        st.markdown("**Model code:** `LogisticRegression(max_iter=200)`")

    with st.expander("How do we create, train, and test one model?"):
        st.code(
            "model = DecisionTreeClassifier(random_state=42)\n"
            "model.fit(X_train, y_train)\n"
            "predictions = model.predict(X_test)\n"
            "accuracy = accuracy_score(y_test, predictions)",
            language="python",
        )
        st.markdown(
            "`fit()` teaches the model with the training data. `predict()` makes "
            "predictions for the test flowers. `accuracy_score()` compares those "
            "predictions with the real species and returns the fraction that are correct."
        )

    # Build a small results table with one row for each model.
    accuracy_rows = []
    for model_name in MODEL_NAMES:
        result = bundle["results"][model_name]
        accuracy_rows.append(
            {
                "Model": model_name,
                "Training Records": len(bundle["X_train"]),
                "Testing Records": len(bundle["X_test"]),
                "Accuracy (%)": round(result["accuracy"] * 100, 2),
            }
        )
    accuracy_table = pd.DataFrame(accuracy_rows)

    st.subheader("Training Results")
    st.markdown(
        "For each model we create the model, call `fit()` to train it, call "
        "`predict()` on the test flowers, and call `accuracy_score()` to calculate "
        "the percentage of correct predictions."
    )
    st.dataframe(accuracy_table, hide_index=True, width="stretch")

    accuracy_metrics = st.columns(3)
    for index, model_name in enumerate(MODEL_NAMES):
        accuracy = bundle["results"][model_name]["accuracy"]
        accuracy_metrics[index].metric(
            f"{model_name} Accuracy",
            f"{accuracy * 100:.1f}%",
        )

    st.divider()

    # Step 4: inspect performance.
    st.header("Step 4: Check Model Performance")
    st.markdown(
        "Accuracy is useful, but it does not tell us *which* mistakes a model "
        "makes. A **classification report** and a **confusion matrix** show more detail."
    )

    selected_model = st.selectbox(
        "Choose a model to inspect",
        MODEL_NAMES,
        key="ml_inspect_model",
    )
    result = bundle["results"][selected_model]

    st.metric(
        f"{selected_model} Accuracy on the Test Data",
        f"{result['accuracy'] * 100:.2f}%",
    )

    report_column, matrix_column = st.columns([1.3, 1])

    with report_column:
        st.subheader("Classification Report")
        st.dataframe(
            format_classification_report(result["report"]),
            width="stretch",
        )
        st.caption(
            "The first rows show each species. The last rows show averages over "
            "the whole test set."
        )

    with matrix_column:
        st.subheader("Confusion Matrix")
        fig = make_confusion_matrix_figure(
            result["confusion_matrix"],
            result["labels"],
            f"Confusion Matrix: {selected_model}",
        )
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Rows show the real species. Columns show the predicted species.")

    with st.expander("What do accuracy, precision, recall, F1-score, and the confusion matrix mean?", expanded=True):
        st.markdown(
            "- **Accuracy:** the percentage of all test predictions that are correct.\n"
            "- **Precision:** when the model predicts a species, how often that "
            "prediction is correct.\n"
            "- **Recall:** of all the real flowers of a species, how many the model "
            "correctly finds.\n"
            "- **F1-score:** one number that balances precision and recall. It is "
            "useful when you want one quick summary for a species.\n"
            "- **Support:** the number of real test flowers in that species.\n"
            "- **Confusion matrix:** a table of actual species (rows) against "
            "predicted species (columns). Correct predictions are on the diagonal "
            "from top left to bottom right. Other cells are mistakes."
        )


# ---------------------------------------------------------------------------
# 10. Section 6: Model Comparison
# ---------------------------------------------------------------------------


def show_model_comparison(bundle):
    """Compare the three models on the same test data."""
    st.title("Model Comparison")
    st.markdown(
        "In this section, we put the three models side by side. Each model is "
        "trained on the same training rows and tested on the same test rows, so "
        "the comparison is fair."
    )

    # Build the comparison table with a loop to keep the code easy to read.
    comparison_rows = []
    for model_name in MODEL_NAMES:
        accuracy = bundle["results"][model_name]["accuracy"]
        comparison_rows.append(
            {
                "Model": model_name,
                "Accuracy": round(accuracy * 100, 2),
            }
        )
    comparison = pd.DataFrame(comparison_rows)

    st.subheader("Model Accuracy Table")
    st.dataframe(comparison, hide_index=True, width="stretch")
    st.caption("Accuracy values are percentages of correctly classified test flowers.")

    # Bar chart comparing the accuracies.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(
        comparison["Model"],
        comparison["Accuracy"],
        color=MODEL_COLORS,
        width=0.55,
    )
    ax.set_title("Accuracy of the Three Models on the Same Test Data")
    ax.set_xlabel("Machine Learning Model")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    for bar, value in zip(bars, comparison["Accuracy"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1.5,
            f"{value:.2f}%",
            ha="center",
        )
    show_chart(
        fig,
        "**How to read this chart:** each bar is the percentage of test flowers "
        "that a model classified correctly. A taller bar means higher accuracy on "
        "this test set.",
    )

    # Find the highest accuracy and the model or models that reached it.
    highest_accuracy = float(comparison["Accuracy"].max())
    best_models = []
    for _, row in comparison.iterrows():
        if row["Accuracy"] == highest_accuracy:
            best_models.append(row["Model"])

    best_columns = st.columns(2)
    best_columns[0].metric("Highest Accuracy", f"{highest_accuracy:.2f}%")
    best_columns[1].metric("Best Model", ", ".join(best_models))
    if len(best_models) > 1:
        st.caption("These models have the same highest accuracy on this test set.")

    st.info(
        "The results may change if you change the train-test split or the model "
        "settings. For example, changing random_state, test_size, or n_neighbors "
        "can change the accuracy. In this app, all three models use the same test "
        "data, so the comparison is fair."
    )

    st.divider()

    # Inspect one model in detail.
    st.header("Inspect One Model")
    selected_model = st.selectbox(
        "Select a model to inspect",
        MODEL_NAMES,
        key="comparison_model",
    )
    result = bundle["results"][selected_model]

    st.metric(f"{selected_model} Accuracy", f"{result['accuracy'] * 100:.2f}%")

    report_column, matrix_column = st.columns([1.3, 1])

    with report_column:
        st.subheader("Classification Report")
        st.dataframe(
            format_classification_report(result["report"]),
            width="stretch",
        )

    with matrix_column:
        st.subheader("Confusion Matrix")
        fig = make_confusion_matrix_figure(
            result["confusion_matrix"],
            result["labels"],
            f"Confusion Matrix: {selected_model}",
        )
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Correct predictions lie on the diagonal of the heatmap.")


# ---------------------------------------------------------------------------
# 11. Section 7: Make Predictions
# ---------------------------------------------------------------------------


def show_predictions(bundle, data):
    """Let the user enter flower measurements and get a prediction."""
    st.title("Make Your Own Prediction")
    st.header("Predict Iris Flower Species")
    st.markdown(
        "Move the four sliders to describe a flower. Then choose a model and "
        "click the button. The application gives the flower's measurements to a "
        "trained machine learning model, and the model predicts the species."
    )
    st.info(
        "The prediction is generated by a trained machine learning model. The "
        "models were already trained on the Machine Learning page. The app does "
        "not train a model again when you click the button; it reuses the same "
        "trained models."
    )

    st.subheader("Enter Four Measurements")
    st.caption(
        "The slider limits come from the smallest and largest values in the "
        "dataset. The starting values are the median measurements."
    )

    # Get sensible limits and starting values from the dataset.
    sepal_length_min, sepal_length_max, sepal_length_default = get_slider_settings(
        data["SepalLengthCm"]
    )
    sepal_width_min, sepal_width_max, sepal_width_default = get_slider_settings(
        data["SepalWidthCm"]
    )
    petal_length_min, petal_length_max, petal_length_default = get_slider_settings(
        data["PetalLengthCm"]
    )
    petal_width_min, petal_width_max, petal_width_default = get_slider_settings(
        data["PetalWidthCm"]
    )

    input_columns = st.columns(2)

    with input_columns[0]:
        sepal_length = st.slider(
            "Sepal Length (cm)",
            min_value=sepal_length_min,
            max_value=sepal_length_max,
            value=sepal_length_default,
            step=0.1,
            key="pred_sepal_length",
        )
        petal_length = st.slider(
            "Petal Length (cm)",
            min_value=petal_length_min,
            max_value=petal_length_max,
            value=petal_length_default,
            step=0.1,
            key="pred_petal_length",
        )

    with input_columns[1]:
        sepal_width = st.slider(
            "Sepal Width (cm)",
            min_value=sepal_width_min,
            max_value=sepal_width_max,
            value=sepal_width_default,
            step=0.1,
            key="pred_sepal_width",
        )
        petal_width = st.slider(
            "Petal Width (cm)",
            min_value=petal_width_min,
            max_value=petal_width_max,
            value=petal_width_default,
            step=0.1,
            key="pred_petal_width",
        )

    st.subheader("Choose a Model")
    selected_model = st.selectbox(
        "Select a trained model",
        MODEL_NAMES,
        key="prediction_model",
    )
    st.caption(
        "Each model learns in a different way, so two models may give different "
        "answers for the same measurements."
    )

    if st.button("Predict Flower Species", type="primary", key="predict_button"):
        # Put the four numbers in one row. The column names and their order
        # must match the feature columns used during training.
        input_row = pd.DataFrame(
            [[sepal_length, sepal_width, petal_length, petal_width]],
            columns=FEATURE_COLUMNS,
        )

        try:
            # Use the already trained model. No training happens here.
            model = bundle["models"][selected_model]
            prediction = model.predict(input_row)
            predicted_species = prediction[0]

            st.success(f"Predicted species: {predicted_species}")
            st.markdown(f"**Model used:** {selected_model}")
            st.caption(
                "This is a prediction from a trained model. A different model or "
                "different measurements may give a different result."
            )

            st.subheader("Input Row Sent to the Model")
            st.dataframe(input_row, hide_index=True, width="stretch")
            st.caption(
                "The input has the same column names and order as the training data."
            )

            # All three models support predict_proba(). The check below also
            # keeps the app safe if a model without probabilities is added later.
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_row)[0]
                probability_table = pd.DataFrame(
                    {
                        "Species": model.classes_,
                        "Probability (%)": np.round(probabilities * 100, 2),
                    }
                )
                st.subheader("Class Probabilities")
                st.markdown(
                    "A probability shows how confident the model is about each "
                    "species. The probabilities add up to 100%. The predicted "
                    "species has the highest probability."
                )
                st.dataframe(probability_table, hide_index=True, width="stretch")
            else:
                st.info("This model cannot show class probabilities.")

        except Exception as error:
            # Show a friendly message instead of crashing the application.
            st.error(
                "The prediction could not be made. Please check the input values "
                "and try again."
            )
            st.caption(f"Technical detail: {error}")


# ---------------------------------------------------------------------------
# 12. Section 8: About / Learning Guide
# ---------------------------------------------------------------------------


def show_about(dataset_source):
    """Show the technologies, learning outcomes, and glossary."""
    st.title("About and Learning Guide")
    st.markdown(
        "This application is a small classroom demonstration for an Introduction "
        "to Data Science course. It shows how several Python tools work together "
        "to make a complete, interactive Data Science application."
    )

    st.header("Technologies Used")
    technologies = pd.DataFrame(
        [
            {
                "Technology": "Python",
                "What it does in this app": "The programming language used to write the whole application.",
            },
            {
                "Technology": "Streamlit",
                "What it does in this app": "Builds the interactive web pages, widgets, tables, and messages.",
            },
            {
                "Technology": "pandas",
                "What it does in this app": "Loads the CSV file and works with tables of data.",
            },
            {
                "Technology": "NumPy",
                "What it does in this app": "Performs numerical operations on arrays of numbers.",
            },
            {
                "Technology": "Matplotlib",
                "What it does in this app": "Creates basic charts such as bar charts and scatter plots.",
            },
            {
                "Technology": "Seaborn",
                "What it does in this app": "Creates statistical charts such as heatmaps, box plots, and pair plots.",
            },
            {
                "Technology": "Scikit-learn",
                "What it does in this app": "Splits the data, trains the models, and calculates evaluation metrics.",
            },
        ]
    )
    st.dataframe(technologies, hide_index=True, width="stretch")

    st.divider()

    st.header("What Have You Learned?")
    st.markdown(
        "1. **Loading datasets:** reading a CSV file into a pandas DataFrame and checking the data source.\n"
        "2. **Exploring data:** viewing rows, shape, columns, data types, and summary statistics.\n"
        "3. **Understanding features and targets:** separating the four measurements (X) from the species (y).\n"
        "4. **Performing basic EDA:** checking means, medians, species counts, missing values, and correlations.\n"
        "5. **Creating visualizations:** making bar charts, histograms, scatter plots, box plots, pair plots, and heatmaps.\n"
        "6. **Splitting data into training and testing sets:** using `train_test_split()` so the model is tested on unseen data.\n"
        "7. **Training machine learning models:** using `fit()` to teach a Decision Tree, KNN, and Logistic Regression model.\n"
        "8. **Evaluating model accuracy:** using `accuracy_score()`, a classification report, and a confusion matrix.\n"
        "9. **Comparing machine learning algorithms:** checking all three models on the same test data.\n"
        "10. **Making predictions using trained models:** giving new measurements to a trained model and reading its answer.\n"
        "11. **Building interactive dashboards:** using Streamlit widgets, columns, tabs, metrics, and messages to make the work easy to explore."
    )

    st.header("Glossary")
    glossary = pd.DataFrame(
        [
            {"Term": "Dataset", "Simple meaning": "A collection of data, usually arranged in rows and columns."},
            {"Term": "Feature", "Simple meaning": "An input value used to make a prediction, such as petal length."},
            {"Term": "Target", "Simple meaning": "The value we want to predict, such as the flower species."},
            {"Term": "Training", "Simple meaning": "Teaching a model by showing it examples with known answers."},
            {"Term": "Testing", "Simple meaning": "Checking a trained model on examples it did not see during training."},
            {"Term": "Classification", "Simple meaning": "A task where the model predicts a category, not a number."},
            {"Term": "Accuracy", "Simple meaning": "The share of predictions that are correct."},
            {"Term": "Prediction", "Simple meaning": "The answer a trained model gives for new input values."},
            {"Term": "Model", "Simple meaning": "The pattern or rule that a machine learning algorithm learned from the training data."},
        ]
    )
    with st.expander("Open the glossary", expanded=True):
        st.dataframe(glossary, hide_index=True, width="stretch")

    st.divider()
    show_dataset_source(dataset_source)
    st.info(
        "Try this next: open **Make Predictions**, choose a different model, and "
        "move the sliders. Then open **Model Comparison** and check each model's "
        "confusion matrix. Can you find a flower that a model classified incorrectly?"
    )


# ---------------------------------------------------------------------------
# 13. Sidebar navigation and main program
# ---------------------------------------------------------------------------


def main():
    """Load the data, build the sidebar, and show the selected page."""
    # Load the data and train the models. Both functions are cached, so the
    # work is done once and then reused when the user interacts with the app.
    iris_data, dataset_source = load_data()
    data = prepare_data(iris_data)

    if data.empty or data[TARGET_COLUMN].nunique() < 2:
        st.error(
            "The dataset does not contain enough complete rows with at least two "
            "species to train the models."
        )
        st.stop()

    bundle = train_and_evaluate_models()

    # Sidebar navigation.
    st.sidebar.title("Learning Dashboard")
    st.sidebar.write(
        "Explore the Iris dataset and learn basic Data Science and Machine Learning."
    )
    st.sidebar.divider()
    page = st.sidebar.selectbox("Choose a section", PAGE_NAMES, key="page_navigation")
    st.sidebar.divider()
    st.sidebar.caption("Dataset source: " + dataset_source)
    st.sidebar.caption("Made for an Introduction to Data Science course.")

    # Show the page that the user selected.
    if page == "Home / Dashboard":
        show_home(iris_data, data, dataset_source)
    elif page == "Dataset Explorer":
        show_dataset_explorer(iris_data)
    elif page == "Exploratory Data Analysis":
        show_eda(iris_data, data)
    elif page == "Data Visualization":
        show_visualization(data)
    elif page == "Machine Learning":
        show_machine_learning(bundle)
    elif page == "Model Comparison":
        show_model_comparison(bundle)
    elif page == "Make Predictions":
        show_predictions(bundle, data)
    elif page == "About / Learning Guide":
        show_about(dataset_source)


# Run the application.
main()
