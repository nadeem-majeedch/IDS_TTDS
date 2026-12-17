"""Runnable Streamlit examples for the Streamlit Cheat Sheet.

Run the whole collection as one app:

    streamlit run Streamlit_Examples.py

Use the sidebar menu to switch examples. Each example matches a section or
pattern in Streamlit_Cheat_Sheet.md. The data examples read Iris.csv from this
folder. If Iris.csv is missing, they fall back to the built-in copy of the
dataset in Scikit-learn.
"""

from __future__ import annotations

import io
import wave
from datetime import date, time
from importlib.util import find_spec
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import streamlit as st
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(
    page_title="Streamlit Cheat Sheet Examples",
    page_icon="📊",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
FEATURES = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]


# ---------------------------------------------------------------------------
# Shared cached helpers
# ---------------------------------------------------------------------------
@st.cache_data
def load_iris_data() -> pd.DataFrame:
    """Load Iris.csv, or build the same table from Scikit-learn."""
    csv_path = ROOT / "Iris.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        if "Id" in df.columns:
            df = df.drop(columns=["Id"])
        return df[FEATURES + ["Species"]].copy()

    from sklearn.datasets import load_iris

    data = load_iris(as_frame=True)
    df = data.data.copy()
    df.columns = FEATURES
    df["Species"] = [f"Iris-{data.target_names[i]}" for i in data.target]
    return df


@st.cache_resource
def train_model() -> DecisionTreeClassifier:
    """Train one small model and reuse it on later reruns."""
    df = load_iris_data()
    model = DecisionTreeClassifier(random_state=42)
    model.fit(df[FEATURES], df["Species"])
    return model


# ---------------------------------------------------------------------------
# Example 1: Text and display (Section 3)
# ---------------------------------------------------------------------------
def example_text() -> None:
    st.title("Data Science Lab")
    st.caption("Demo of the text and display functions in Section 3.")
    st.header("Weekly Report")
    st.subheader("Key Numbers")
    st.write("Welcome, **students**! `st.write()` also shows numbers:", 42)
    st.text("This line is plain text.")
    st.markdown("- First item\n- **Second item**\n- [Streamlit docs](https://docs.streamlit.io)")
    st.caption("Source: Iris.csv")
    st.code("mean = df['PetalLengthCm'].mean()", language="python")
    st.latex(r"\bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i")
    st.divider()
    st.write("A divider is above this line.")


# ---------------------------------------------------------------------------
# Example 2: Images and media (Section 4)
# ---------------------------------------------------------------------------
def make_demo_image() -> Image.Image:
    """Draw a simple flower image in memory so the example needs no files."""
    image = Image.new("RGB", (640, 260), "#F0F9FF")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((304, 140, 336, 248), radius=14, fill="#15803D")
    for box, color in [
        ((278, 46, 362, 130), "#E5484D"),
        ((236, 88, 320, 172), "#F97316"),
        ((320, 88, 404, 172), "#E5484D"),
        ((262, 122, 346, 206), "#F97316"),
        ((294, 122, 378, 206), "#E5484D"),
        ((292, 92, 348, 148), "#F59E0B"),
    ]:
        draw.ellipse(box, fill=color)
    try:
        font = ImageFont.truetype("segoeuib.ttf", 24)
    except OSError:
        font = ImageFont.load_default()
    draw.text((28, 20), "Streamlit media demo", fill="#0B1F3A", font=font)
    return image


def make_tone_wav() -> bytes:
    """Generate a short 440 Hz tone with NumPy and pack it as WAV bytes."""
    sample_rate = 22050
    t = np.linspace(0, 0.4, int(sample_rate * 0.4), endpoint=False)
    samples = (0.25 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(samples.tobytes())
    return buffer.getvalue()


def example_media() -> None:
    st.title("Images and media")
    st.caption("Demo of st.image(), st.audio(), and st.video() from Section 4.")
    left, right = st.columns(2)
    with left:
        st.subheader("st.image()")
        st.image(
            make_demo_image(),
            caption="An image generated in memory with Pillow.",
            width="stretch",
        )
    with right:
        st.subheader("st.audio()")
        st.audio(make_tone_wav(), format="audio/wav")
        st.caption("A short 440 Hz tone generated with NumPy.")
        st.subheader("st.video()")
        st.code('st.video("demo.mp4", start_time=5)', language="python")
        st.caption("Add a local MP4 file next to this script to run the video example.")


# ---------------------------------------------------------------------------
# Example 3: User input widgets (Section 5)
# ---------------------------------------------------------------------------
def example_widgets() -> None:
    st.title("User input widgets")
    st.write("Change any control. The returned value appears directly below it.")

    with st.expander("Buttons, text, and numbers", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            clicked = st.button("Click me", key="w_button")
            st.write("st.button() returns:", clicked)
            name = st.text_input("Name", placeholder="e.g. Sara", key="w_name")
            st.write("st.text_input() returns:", repr(name))
            bio = st.text_area(
                "Short bio", height=80, max_chars=200, key="w_bio"
            )
            st.write("st.text_area() returns:", repr(bio))
        with col2:
            age = st.number_input(
                "Age", min_value=1, max_value=120, value=20, step=1, key="w_age"
            )
            st.write("st.number_input() returns:", age)
            species = st.selectbox(
                "Species",
                ["setosa", "versicolor", "virginica"],
                key="w_species",
            )
            st.write("st.selectbox() returns:", species)
            cols = st.multiselect(
                "Columns",
                ["sepal", "petal", "species"],
                default=["sepal"],
                key="w_cols",
            )
            st.write("st.multiselect() returns:", cols)

    with st.expander("Choices, date, time, file, and color", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            level = st.radio(
                "Level",
                ["Beginner", "Advanced"],
                horizontal=True,
                key="w_level",
            )
            st.write("st.radio() returns:", level)
            agree = st.checkbox("I agree to the rules", key="w_agree")
            st.write("st.checkbox() returns:", agree)
            rows = st.slider(
                "Rows", min_value=5, max_value=150, value=20, step=5, key="w_rows"
            )
            st.write("st.slider() returns:", rows)
            sepal_range = st.slider(
                "Sepal length range (cm)",
                4.0,
                8.0,
                (5.0, 7.0),
                0.1,
                key="w_range",
            )
            st.write("st.slider() range returns:", sepal_range)
        with col2:
            start = st.date_input(
                "Start date", value=date(2026, 1, 1), key="w_date"
            )
            st.write("st.date_input() returns:", start)
            slot = st.time_input(
                "Lesson time", value=time(9, 0), key="w_time"
            )
            st.write("st.time_input() returns:", slot)
            uploaded = st.file_uploader(
                "Upload a CSV", type=["csv"], key="w_file"
            )
            st.write(
                "st.file_uploader() returns:",
                uploaded.name if uploaded is not None else None,
            )
            color = st.color_picker("Pick a color", "#0E7490", key="w_color")
            st.write("st.color_picker() returns:", color)


# ---------------------------------------------------------------------------
# Example 4: Layout components (Section 6)
# ---------------------------------------------------------------------------
def example_layout() -> None:
    st.title("Layout components")
    st.write(
        "The sidebar on the left is built with st.sidebar. This page also uses "
        "columns, tabs, an expander, a bordered container, a placeholder, and a popover."
    )
    st.sidebar.caption("st.sidebar content appears in the side panel.")
    left, right = st.columns([2, 1])
    with left:
        with st.container(border=True):
            st.subheader("st.container(border=True)")
            st.write("This block groups related content inside a card.")
            st.caption("The example menu is also in st.sidebar.")
    with right:
        with st.expander("st.expander()", expanded=True):
            st.write("Details are hidden until the expander is opened.")
    tab1, tab2 = st.tabs(["Table", "Chart"])
    with tab1:
        st.write("Content of the first tab.")
        st.dataframe(
            pd.DataFrame({"Value": [4, 7, 5]}, index=["A", "B", "C"]),
            hide_index=False,
        )
    with tab2:
        st.write("Content of the second tab.")
        st.bar_chart(pd.DataFrame({"Value": [4, 7, 5]}, index=["A", "B", "C"]))
    slot = st.empty()
    slot.info("This message is written into a st.empty() placeholder.")
    with st.popover("Open filters"):
        st.checkbox("Only show setosa", key="layout_pop_check")
        st.caption("Popovers hold secondary controls.")
    st.divider()
    st.write("Layout examples end here.")


# ---------------------------------------------------------------------------
# Example 5: Displaying data (Section 7)
# ---------------------------------------------------------------------------
def example_data_display() -> None:
    st.title("Displaying data")
    st.caption("Demo of st.dataframe(), st.table(), st.metric(), and st.json().")
    df = load_iris_data()

    st.subheader("st.dataframe() — interactive preview")
    st.dataframe(df.head(10), hide_index=True, height=300)

    left, right = st.columns([1, 1.4])
    with left:
        st.subheader("st.table() — static summary")
        st.table(df["Species"].value_counts().rename("Count"))
    with right:
        st.subheader("st.metric() — key numbers")
        m1, m2, m3 = st.columns(3)
        m1.metric("Rows", len(df), border=True)
        m2.metric("Columns", df.shape[1], border=True)
        m3.metric("Accuracy", "93.3%", delta="+1.2%", border=True)
        st.caption("Accuracy is an example value, not a result computed on this page.")

    st.subheader("st.json() — structured details")
    st.json(
        {
            "rows": len(df),
            "columns": df.shape[1],
            "species": sorted(df["Species"].unique().tolist()),
        }
    )


# ---------------------------------------------------------------------------
# Example 6: Messages and status (Section 8)
# ---------------------------------------------------------------------------
def example_messages() -> None:
    st.title("Messages and status")
    st.write("Move the score slider to see different messages.")
    score = st.slider("Score (0-100)", 0, 100, 80, key="msg_score")
    if score >= 80:
        st.success("Great work!")
    elif score >= 50:
        st.info("You passed. Review the missed topics.")
    else:
        st.warning("Score is below 50. Please try again.")
        st.error("The score must be at least 50 to pass.")

    st.divider()
    st.write("`st.exception()` shows a Python traceback. Use it for debugging.")
    with st.expander("Show the st.exception() example"):
        st.code(
            "try:\n"
            "    result = 10 / 0\n"
            "except ZeroDivisionError as exc:\n"
            "    st.exception(exc)",
            language="python",
        )
        trigger = st.checkbox(
            "Trigger the demo error and show st.exception()",
            key="msg_trigger",
        )
        if trigger:
            try:
                result = 10 / 0
            except ZeroDivisionError as exc:
                st.exception(exc)


# ---------------------------------------------------------------------------
# Example 7: Data visualization (Section 9)
# ---------------------------------------------------------------------------
def example_charts() -> None:
    st.title("Data visualization")
    st.caption(
        "Built-in charts need no extra package. st.pyplot() uses Matplotlib. "
        "st.plotly_chart() is optional."
    )
    df = load_iris_data()
    means = df.groupby("Species", as_index=False)["PetalLengthCm"].mean()

    st.subheader("st.bar_chart() and st.scatter_chart()")
    left, right = st.columns(2)
    with left:
        st.bar_chart(means, x="Species", y="PetalLengthCm")
    with right:
        st.scatter_chart(
            df, x="SepalLengthCm", y="PetalLengthCm", color="Species"
        )

    st.subheader("st.line_chart() and st.area_chart()")
    days = np.arange(1, 8)
    trend = pd.DataFrame(
        {
            "Day": days,
            "Mean petal length (cm)": means["PetalLengthCm"].mean()
            * (0.94 + 0.02 * days),
        }
    )
    left, right = st.columns(2)
    with left:
        st.line_chart(trend, x="Day", y="Mean petal length (cm)")
    with right:
        st.area_chart(trend, x="Day", y="Mean petal length (cm)")

    st.subheader("st.pyplot() with Matplotlib")
    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.hist(df["PetalLengthCm"], bins=15, color="#0E7490")
    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Count")
    st.pyplot(fig)

    st.subheader("st.plotly_chart() — optional dependency")
    if find_spec("plotly") is None:
        st.info(
            "Plotly is not installed. Run `pip install plotly` to see this chart."
        )
    else:
        import plotly.express as px

        plotly_fig = px.scatter(
            df, x="SepalLengthCm", y="PetalLengthCm", color="Species"
        )
        st.plotly_chart(plotly_fig, width="stretch")


# ---------------------------------------------------------------------------
# Example 8: Session state (Section 10)
# ---------------------------------------------------------------------------
def example_counter() -> None:
    st.title("Session state counter")
    st.write("The count survives reruns. Each browser tab has its own counter.")
    if "count" not in st.session_state:
        st.session_state.count = 0

    def add_one() -> None:
        st.session_state.count += 1

    def reset() -> None:
        st.session_state.count = 0

    st.metric("Counter", st.session_state.count, border=True)
    left, right = st.columns(2)
    left.button("Add 1", on_click=add_one, type="primary", key="counter_add")
    right.button("Reset", on_click=reset, key="counter_reset")


# ---------------------------------------------------------------------------
# Example 9: Student registration form (Section 11)
# ---------------------------------------------------------------------------
def example_registration() -> None:
    st.title("Student registration form")
    st.write("Widgets inside a form send their values together on submit.")
    with st.form("registration_form"):
        st.subheader("Student Registration")
        name = st.text_input("Full name")
        student_id = st.text_input("Student ID")
        program = st.selectbox(
            "Program",
            ["BS Data Science", "BS Computer Science"],
        )
        semester = st.radio("Semester", [1, 2, 3, 4], horizontal=True)
        agree = st.checkbox("I confirm the information is correct")
        submitted = st.form_submit_button("Register", type="primary")

    if submitted:
        if not name or not student_id or not agree:
            st.error("Fill in every field and confirm the information.")
        else:
            st.success(
                f"Registered {name} ({student_id}) in {program}, "
                f"semester {semester}."
            )
    else:
        st.caption("Complete the form and click Register.")


# ---------------------------------------------------------------------------
# Example 10: Marks calculator (Pattern 15.2)
# ---------------------------------------------------------------------------
def example_marks() -> None:
    st.title("Marks calculator")
    st.write("Enter the three marks. The total and grade update immediately.")
    col1, col2, col3 = st.columns(3)
    quiz = col1.number_input(
        "Quiz (out of 10)", 0.0, 10.0, 7.0, key="marks_quiz"
    )
    midterm = col2.number_input(
        "Midterm (out of 30)", 0.0, 30.0, 22.0, key="marks_mid"
    )
    final = col3.number_input(
        "Final (out of 60)", 0.0, 60.0, 48.0, key="marks_final"
    )
    total = quiz + midterm + final
    if total >= 85:
        grade = "A"
    elif total >= 75:
        grade = "B"
    elif total >= 60:
        grade = "C"
    else:
        grade = "F"
    m1, m2 = st.columns(2)
    m1.metric("Total marks", f"{total:.1f} / 100", border=True)
    m2.metric("Grade", grade, border=True)


# ---------------------------------------------------------------------------
# Example 11: Caching (Section 12)
# ---------------------------------------------------------------------------
def example_caching() -> None:
    st.title("Caching")
    st.write(
        "`@st.cache_data` stores data and `@st.cache_resource` stores shared "
        "objects such as models. Both functions run once and are reused."
    )
    df = load_iris_data()
    model = train_model()
    st.success(f"Loaded {len(df)} rows and trained a {type(model).__name__}.")
    st.caption("Later reruns reuse the cached data and the cached model.")
    left, right = st.columns(2)
    if left.button("Clear data cache", key="cache_clear_data"):
        load_iris_data.clear()
        st.info("Data cache cleared. The data reloads on the next rerun.")
    if right.button("Clear model cache", key="cache_clear_model"):
        train_model.clear()
        st.info("Model cache cleared. The model trains again on the next rerun.")


# ---------------------------------------------------------------------------
# Example 12: CSV upload, viewer, and download (Section 13, Pattern 15.3)
# ---------------------------------------------------------------------------
def example_csv() -> None:
    st.title("CSV upload, viewer, and download")
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"], key="csv_upload")
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
        except Exception as exc:  # noqa: BLE001 - show a friendly message
            st.error(f"Could not read the CSV file: {exc}")
            return
        source = uploaded.name
    else:
        df = pd.DataFrame(
            {
                "Species": ["Iris-setosa", "Iris-versicolor", "Iris-virginica"],
                "Count": [50, 50, 50],
                "MeanPetalLengthCm": [1.46, 4.26, 5.55],
            }
        )
        source = "sample data (upload a CSV to replace it)"

    st.caption(f"Source: {source}")
    st.dataframe(df.head(10), hide_index=True)
    st.download_button(
        "Download CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="cleaned_data.csv",
        mime="text/csv",
        key="csv_download",
    )


# ---------------------------------------------------------------------------
# Example 13: Dashboard metrics and bar chart (Patterns 15.4 and 15.5)
# ---------------------------------------------------------------------------
def example_dashboard() -> None:
    st.title("Iris Dashboard")
    st.caption("Simple dashboard metrics and a bar chart.")
    df = load_iris_data()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", len(df), border=True)
    c2.metric("Species", df["Species"].nunique(), border=True)
    c3.metric(
        "Mean petal length", f"{df['PetalLengthCm'].mean():.2f} cm", border=True
    )
    c4.metric(
        "Max petal width", f"{df['PetalWidthCm'].max():.1f} cm", border=True
    )
    means = df.groupby("Species", as_index=False)["PetalLengthCm"].mean()
    st.subheader("Mean petal length by species")
    st.bar_chart(means, x="Species", y="PetalLengthCm")


# ---------------------------------------------------------------------------
# Example 14: Interactive filters (Pattern 15.6)
# ---------------------------------------------------------------------------
def example_filters() -> None:
    st.title("Interactive filters")
    st.write("Use the sidebar filters to change the table.")
    df = load_iris_data()
    all_species = sorted(df["Species"].unique().tolist())
    species = st.sidebar.multiselect(
        "Filter: species", all_species, default=all_species, key="filter_species"
    )
    min_petal = st.sidebar.slider(
        "Filter: minimum petal length (cm)",
        1.0,
        7.0,
        1.0,
        0.1,
        key="filter_petal",
    )
    filtered = df[
        df["Species"].isin(species) & (df["PetalLengthCm"] >= min_petal)
    ]
    c1, c2 = st.columns(2)
    c1.metric("Rows shown", len(filtered), border=True)
    c2.metric(
        "Mean petal length",
        f"{filtered['PetalLengthCm'].mean():.2f} cm" if len(filtered) else "—",
        border=True,
    )
    st.dataframe(filtered, hide_index=True)


# ---------------------------------------------------------------------------
# Example 15: Basic data visualization (Pattern 15.7)
# ---------------------------------------------------------------------------
def example_visualization() -> None:
    st.title("Basic data visualization")
    df = load_iris_data()
    st.subheader("st.scatter_chart()")
    st.scatter_chart(
        df, x="SepalLengthCm", y="PetalLengthCm", color="Species"
    )

    st.subheader("st.pyplot() with a Matplotlib box plot")
    order = sorted(df["Species"].unique().tolist())
    values = [df.loc[df["Species"] == name, "PetalLengthCm"] for name in order]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.boxplot(
        values,
        patch_artist=True,
        boxprops={"facecolor": "#BAE6FD", "edgecolor": "#0E7490"},
        medianprops={"color": "#E5484D", "linewidth": 2},
    )
    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels(order, rotation=8, ha="right")
    ax.set_title("Petal length by species")
    ax.set_xlabel("Species")
    ax.set_ylabel("Petal length (cm)")
    fig.tight_layout()
    st.pyplot(fig)


# ---------------------------------------------------------------------------
# Example 16: Machine Learning prediction (Pattern 15.8)
# ---------------------------------------------------------------------------
def example_prediction() -> None:
    st.title("Machine Learning prediction interface")
    st.write(
        "Adjust the four measurements, then click **Predict**. The Decision Tree "
        "is trained once and cached."
    )
    model = train_model()
    col1, col2 = st.columns(2)
    sepal_length = col1.slider(
        "Sepal length (cm)", 4.0, 8.0, 5.8, 0.1, key="pred_sl"
    )
    sepal_width = col2.slider(
        "Sepal width (cm)", 2.0, 4.5, 3.0, 0.1, key="pred_sw"
    )
    petal_length = col1.slider(
        "Petal length (cm)", 1.0, 7.0, 3.8, 0.1, key="pred_pl"
    )
    petal_width = col2.slider(
        "Petal width (cm)", 0.1, 2.5, 1.2, 0.1, key="pred_pw"
    )
    if st.button("Predict", type="primary", key="pred_button"):
        X_new = pd.DataFrame(
            [[sepal_length, sepal_width, petal_length, petal_width]],
            columns=FEATURES,
        )
        species = model.predict(X_new)[0]
        probabilities = model.predict_proba(X_new)[0]
        st.success(f"Predicted species: {species}")
        st.write("Class probabilities:")
        st.bar_chart(
            pd.DataFrame(
                {"Species": model.classes_, "Probability": probabilities}
            ),
            x="Species",
            y="Probability",
        )


# ---------------------------------------------------------------------------
# Example 17: Navigation (Section 14)
# ---------------------------------------------------------------------------
NAVIGATION_CODE = '''# app.py — entry point. Run this file: streamlit run app.py
import streamlit as st

home = st.Page("pages/home.py", title="Home",
               icon=":material/home:", default=True)
data = st.Page("pages/data.py", title="Explore Data",
               icon=":material/table:")
model = st.Page("pages/model.py", title="Model",
                icon=":material/analytics:")

pg = st.navigation([home, data, model])
pg.run()
'''


def example_navigation() -> None:
    st.title("Navigation")
    st.write(
        "This single file uses a sidebar selectbox to switch examples. "
        "The same idea works for a small app with a few sections."
    )
    section = st.radio(
        "Section",
        ["Home", "Explore Data", "Model"],
        horizontal=True,
        key="nav_demo_section",
    )
    if section == "Home":
        st.header("Home")
        st.write("Welcome to my app.")
    elif section == "Explore Data":
        st.header("Explore Data")
        st.write("Filters and charts go here.")
    else:
        st.header("Model")
        st.write("Model results go here.")

    st.divider()
    st.subheader("Multipage navigation with st.navigation() and st.Page()")
    st.write(
        "A multipage app uses one entry file and one `.py` file per page. "
        "Run the entry file with `streamlit run app.py`."
    )
    st.code(NAVIGATION_CODE, language="python")
    st.caption(
        "This version needs separate page files, so it is shown as code here. "
        "See Section 14 of the cheat sheet for the page file layout."
    )


# ---------------------------------------------------------------------------
# Sidebar menu
# ---------------------------------------------------------------------------
EXAMPLES = [
    ("1 · Text and display", example_text),
    ("2 · Images and media", example_media),
    ("3 · Widget gallery", example_widgets),
    ("4 · Layout components", example_layout),
    ("5 · Displaying data", example_data_display),
    ("6 · Messages and status", example_messages),
    ("7 · Data visualization", example_charts),
    ("8 · Session state counter", example_counter),
    ("9 · Student registration form", example_registration),
    ("10 · Marks calculator", example_marks),
    ("11 · Caching", example_caching),
    ("12 · CSV upload and download", example_csv),
    ("13 · Dashboard metrics and bar chart", example_dashboard),
    ("14 · Interactive filters", example_filters),
    ("15 · Basic data visualization", example_visualization),
    ("16 · ML prediction interface", example_prediction),
    ("17 · Navigation", example_navigation),
]


def main() -> None:
    st.sidebar.title("Streamlit Examples")
    st.sidebar.caption("Runnable examples for Streamlit_Cheat_Sheet.md")
    labels = [label for label, _ in EXAMPLES]
    choice = st.sidebar.selectbox(
        "Choose an example", labels, key="example_menu"
    )
    st.sidebar.divider()
    st.sidebar.caption("Run with: `streamlit run Streamlit_Examples.py`")
    selected = dict(EXAMPLES)[choice]
    selected()


if __name__ == "__main__":
    main()
