<div class="cover" markdown="1">

# Streamlit Cheat Sheet

**A quick reference for Data Science students**

From your first `st.write()` to a complete dashboard with charts, caching, and machine learning.

<span class="badge">Python</span> <span class="badge">pandas</span> <span class="badge">NumPy</span> <span class="badge">Matplotlib</span> <span class="badge">Scikit-learn</span>

<span class="cover-meta">Streamlit 1.x · API checked against docs.streamlit.io · December 2026</span>

</div>

<div class="toc" markdown="1">

**Contents**

1. Installation and Execution
2. Basic Application Structure
3. Text and Display Functions
4. Images and Media
5. User Input Widgets
6. Layout Components
7. Displaying Data
8. Messages and Status
9. Data Visualization
10. Session State
11. Forms and User Interaction
12. Caching
13. File Handling
14. Navigation
15. Common Streamlit Patterns
16. Common Errors and Troubleshooting
17. Quick Reference

</div>

<div class="tip" markdown="1">
**How to use this sheet.** Code snippets assume `import streamlit as st`. Save code in `app.py`, run `streamlit run app.py`, and keep the terminal open. Runnable versions of these examples are in `Streamlit_Examples.py`.
</div>

## 1. Installation and Execution

```bash
pip install streamlit
streamlit --version
streamlit run app.py
```

| Command | What it does |
|---|---|
| `pip install streamlit` | Downloads and installs Streamlit and its dependencies into the active Python environment. Run it once. |
| `streamlit --version` | Prints the installed Streamlit version. Use it to check that the install worked. |
| `streamlit run app.py` | Starts the app in `app.py` and opens a local browser tab (default `http://localhost:8501`). Press `Ctrl+C` in the terminal to stop it. |

Install all packages used in this course with one command:

```bash
pip install streamlit pandas numpy matplotlib seaborn scikit-learn
```

<div class="tip" markdown="1">
**Extra package for Plotly charts.** `st.plotly_chart()` needs Plotly: run `pip install plotly`. Streamlit's built-in charts, pandas, Matplotlib, and Scikit-learn need no extra packages after the course install command above.
</div>

## 2. Basic Application Structure

```python
import streamlit as st

st.set_page_config(
    page_title="My Application",
    page_icon="📊",
    layout="wide"
)

st.title("My First Streamlit Application")
st.write("Welcome to Streamlit!")
```

| Statement | What it does |
|---|---|
| `import streamlit as st` | Imports the Streamlit library. The short name `st` is the standard alias. |
| `st.set_page_config(...)` | Sets the browser tab title, the tab icon, and the page layout. Use `layout="wide"` for dashboards; the default is `"centered"`. It must be the first Streamlit command. |
| `st.title(...)` | Displays the main title of the page as a large heading. |
| `st.write(...)` | Displays text, Markdown, numbers, DataFrames, lists, dictionaries, and charts. |

<div class="tip" markdown="1">
**How an app runs.** Streamlit runs your script from top to bottom. Every button click, slider move, or text change reruns the whole script. The page always shows the result of the latest run.
</div>

## 3. Text and Display Functions

| Function | Purpose | Syntax | Example |
|---|---|---|---|
| `st.title()` | Main application title | `st.title(body, anchor=None)` | `st.title("Sales Dashboard")` |
| `st.header()` | Section heading | `st.header(body, anchor=None)` | `st.header("Data Overview")` |
| `st.subheader()` | Subheading | `st.subheader(body, anchor=None)` | `st.subheader("Monthly Sales")` |
| `st.write()` | Display text and Python objects | `st.write(*args, unsafe_allow_html=False)` | `st.write("Rows:", len(df))` |
| `st.text()` | Display plain text | `st.text(body, help=None)` | `st.text("Plain text only")` |
| `st.markdown()` | Display Markdown | `st.markdown(body, unsafe_allow_html=False)` | `st.markdown("**Bold** text")` |
| `st.caption()` | Small caption | `st.caption(body, unsafe_allow_html=False)` | `st.caption("Source: Iris.csv")` |
| `st.code()` | Display code | `st.code(body, language="python")` | `st.code("x = 1", language="python")` |
| `st.latex()` | Display math | `st.latex(body, help=None)` | `st.latex(r"E = mc^2")` |
| `st.divider()` | Horizontal line | `st.divider()` | `st.divider()` |

```python
import streamlit as st

st.title("Data Science Lab")
st.header("Weekly Report")
st.subheader("Key Numbers")
st.write("Welcome, **students**!")
st.text("This line is plain text.")
st.markdown("- First item\n- **Second item**")
st.caption("Source: Iris.csv")
st.code("mean = df['PetalLengthCm'].mean()", language="python")
st.latex(r"\bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i")
st.divider()
```

<div class="tip" markdown="1">
`st.write()` is the flexible choice for quick output. Use `st.text()` for exact plain text, `st.markdown()` for formatted text, and `st.code()` for code with a copy button. `st.latex()` renders mathematical expressions.
</div>

## 4. Images and Media

<div class="grid3" markdown="1">
<div class="card" markdown="1">

**`st.image()`** — pictures

```python
st.image(
    "iris.jpg",
    caption="Iris flower",
    width=320,
)
```

Accepts a file path, URL, PIL image, or NumPy array. `width` can be a number of pixels, `"content"`, or `"stretch"`. Add `link=` to make the image clickable.

</div>
<div class="card" markdown="1">

**`st.audio()`** — sound

```python
st.audio("song.mp3")
# uploaded file:
# st.audio(file, format="audio/mp3")
```

Accepts a file path, URL, bytes, or NumPy array. Set `format="audio/wav"` or `"audio/mp3"`. Use `start_time` and `end_time` for a clip.

</div>
<div class="card" markdown="1">

**`st.video()`** — video

```python
st.video("demo.mp4", start_time=5)
# or a public URL:
# st.video("https://example.com/demo.mp4")
```

Accepts a file path, URL, bytes, or uploaded file. Use a browser-friendly format such as MP4 or WebM. Keep `autoplay` off for classroom apps.

</div>
</div>

<div class="tip" markdown="1">
**File paths.** A relative path such as `"iris.jpg"` is resolved from the folder where you start Streamlit. Put media files next to `app.py` and start Streamlit from that folder.
</div>

## 5. User Input Widgets

A widget displays a control and **returns a value**. Assign that value to a variable and use it in your code. Every interaction reruns the script from top to bottom. Each widget below shows its syntax, a short example, and the value it returns.

<div class="grid2" markdown="1">
<div class="card" markdown="1">

**`st.button()`** — action button

```python
clicked = st.button("Save", type="primary")
if clicked:
    st.write("Saved!")
```

Returns `True` only on the rerun caused by the click; otherwise `False`. Use `on_click=` for callbacks.

</div>
<div class="card" markdown="1">

**`st.text_input()`** — single-line text

```python
name = st.text_input(
    "Your name", placeholder="e.g. Sara")
```

Returns a `str`. An empty field returns `""`. Use `type="password"` to hide typed characters.

</div>
<div class="card" markdown="1">

**`st.text_area()`** — multiline text

```python
bio = st.text_area(
    "Short bio", height=120, max_chars=300)
```

Returns a `str` with line breaks kept. `height` sets the visible height; `max_chars` sets a limit.

</div>
<div class="card" markdown="1">

**`st.number_input()`** — number

```python
age = st.number_input(
    "Age", min_value=1, max_value=120,
    value=20, step=1)
```

Returns an `int` when all values are integers, or a `float` when any value is a float. Input is clamped to the range.

</div>
<div class="card" markdown="1">

**`st.selectbox()`** — one option

```python
species = st.selectbox(
    "Species",
    ["setosa", "versicolor", "virginica"],
)
```

Returns the selected option (here a `str`). The first option is selected by default; use `index=` to change it.

</div>
<div class="card" markdown="1">

**`st.multiselect()`** — many options

```python
cols = st.multiselect(
    "Columns",
    ["sepal", "petal", "species"],
    default=["sepal"],
)
```

Returns a `list` of selected options. It returns an empty list `[]` when nothing is selected.

</div>
<div class="card" markdown="1">

**`st.radio()`** — one of a few options

```python
level = st.radio(
    "Level", ["Beginner", "Advanced"],
    horizontal=True)
```

Returns the selected option (here a `str`). Only one option can be active. `horizontal=True` puts the options in one row.

</div>
<div class="card" markdown="1">

**`st.checkbox()`** — on or off

```python
agree = st.checkbox("I agree to the rules")
if not agree:
    st.warning("Please agree first.")
```

Returns a `bool`: `True` when checked, `False` otherwise. Use `value=True` to start checked.

</div>
<div class="card" markdown="1">

**`st.slider()`** — number or range

```python
n = st.slider(
    "Rows", min_value=5, max_value=150,
    value=20, step=5)
```

Returns the selected number. When `value` is a 2-tuple, it returns a tuple `(start, end)` for a range.

</div>
<div class="card" markdown="1">

**`st.date_input()`** — date

```python
from datetime import date
start = st.date_input(
    "Start date", value=date(2026, 1, 1))
```

Returns a `datetime.date` object. When `value` is a 2-tuple, it returns a tuple of two dates (a date range).

</div>
<div class="card" markdown="1">

**`st.time_input()`** — time

```python
from datetime import time
slot = st.time_input(
    "Lesson time", value=time(9, 0))
```

Returns a `datetime.time` object. `step` sets the time interval; the default is 15 minutes.

</div>
<div class="card" markdown="1">

**`st.file_uploader()`** — upload files

```python
file = st.file_uploader(
    "Upload a CSV", type=["csv"])
if file is not None:
    df = pd.read_csv(file)
```

Returns an `UploadedFile` object (file-like) or `None`. With `accept_multiple_files=True`, it returns a `list` of files.

</div>
<div class="card" markdown="1">

**`st.color_picker()`** — color

```python
color = st.color_picker(
    "Pick a color", "#0E7490")
st.write("Selected:", color)
```

Returns the chosen color as a hex string, for example `"#0E7490"`. Use it in charts, CSS, or labels.

</div>
<div class="card" markdown="1">

**Common parameters for all widgets**

- `key="unique_name"`: a stable widget ID. Read the value later with `st.session_state["unique_name"]`. Keys must be unique in the app.
- `help="tooltip text"`: adds a small help icon.
- `disabled=True`: shows the widget but blocks changes.
- `label_visibility="collapsed"`: hides the label but keeps it for screen readers.
- `on_change=callback`: runs a function when the value changes.

</div>
</div>

<div class="tip" markdown="1">
**Remember the rerun.** A widget value is available immediately after the widget line on the same run. A normal variable is recreated on the next rerun. Use `st.session_state` (Section 10) to keep a value between reruns.
</div>

## 6. Layout Components

<div class="grid2" markdown="1">
<div class="card" markdown="1">

**`st.sidebar`** — side panel

```python
with st.sidebar:
    st.title("Menu")
    page = st.radio(
        "Go to", ["Home", "Data"])
```

Places elements in a collapsible side panel. Use `with st.sidebar:` or the `st.sidebar.radio(...)` form. Good for navigation and filters.

</div>
<div class="card" markdown="1">

**`st.columns()`** — side-by-side columns

```python
left, right = st.columns([2, 1])
with left:
    st.write("Main area")
with right:
    st.write("Side area")
```

Returns a list of column containers. Widths come from the numbers (or equal widths for an integer). Use `gap=` and `border=True` for spacing and frames.

</div>
<div class="card" markdown="1">

**`st.tabs()`** — tabbed sections

```python
tab1, tab2 = st.tabs(["Table", "Chart"])
with tab1:
    st.write("Table content")
with tab2:
    st.write("Chart content")
```

Returns container objects. Only the selected tab is visible, but the code in every tab block still runs on each rerun. Do not put slow code in a hidden tab.

</div>
<div class="card" markdown="1">

**`st.expander()`** — show or hide details

```python
with st.expander("Show details", expanded=False):
    st.write("Hidden until opened.")
```

Returns a container that opens on click. `expanded=True` starts it open. Use it for optional explanations, data notes, or settings. Do not nest expanders.

</div>
<div class="card" markdown="1">

**`st.container()`** — group elements

```python
with st.container(border=True):
    st.subheader("Card title")
    st.write("Grouped content.")
```

Returns a container. `border=True` draws a frame; `key=` gives it an ID for custom CSS. Good for cards, groups, and layout blocks.

</div>
<div class="card" markdown="1">

**`st.empty()`** — replaceable placeholder

```python
slot = st.empty()
slot.info("Loading...")
slot.success("Done!")
```

Returns a single-element placeholder. Calling `slot.write(...)`, `slot.info(...)`, and so on replaces its content on a later rerun. Good for status messages and progress.

</div>
<div class="card" markdown="1">

**`st.popover()`** — floating panel

```python
with st.popover("Filters"):
    only_setosa = st.checkbox("Only setosa")
```

Returns a container that opens as a floating panel on click and closes when you click outside. Good for secondary controls that would clutter the page.

</div>
<div class="card" markdown="1">

**The `with` pattern**

```python
with st.container(border=True):
    st.write("This goes inside")
st.write("This goes outside")
```

Containers from `st.sidebar`, `st.columns()`, `st.tabs()`, `st.expander()`, `st.container()`, and `st.popover()` work with `with`. Every element inside the block is placed in that container.

</div>
</div>

## 7. Displaying Data

<div class="grid2" markdown="1">
<div class="card" markdown="1">

**`st.dataframe()`** — interactive table

```python
st.dataframe(
    df.head(10),
    hide_index=True,
    height=300,
)
```

Returns a container. Users can sort and resize columns. Use it for full datasets. `column_config=` formats columns. With `on_select="rerun"` it returns a selection state object.

</div>
<div class="card" markdown="1">

**`st.table()`** — static table

```python
st.table(df["Species"].value_counts())
```

Returns a container. Shows a small, fixed table with no sorting or scrolling. Use it for short summaries only; use `st.dataframe()` for larger data.

</div>
<div class="card" markdown="1">

**`st.metric()`** — key number

```python
st.metric(
    "Accuracy", "93.3%", delta="+1.2%",
    border=True)
```

Returns a container. Shows a label, a value, and an optional change. A positive `delta` is green and a negative one is red; `delta_color="inverse"` flips this. `border=True` draws a card.

</div>
<div class="card" markdown="1">

**`st.json()`** — formatted JSON

```python
report = {"model": "Decision Tree", "accuracy": 0.93}
st.json(report, expanded=2)
```

Returns a container. Shows a dictionary or list as formatted JSON. `expanded` sets how many levels are open. Good for model details and API responses.

</div>
</div>

```python
import pandas as pd
import streamlit as st

df = pd.read_csv("Iris.csv")
st.subheader("Dataset preview")
st.dataframe(df.head(10), hide_index=True)
st.table(df["Species"].value_counts().rename("Count"))

c1, c2, c3 = st.columns(3)
c1.metric("Rows", len(df))
c2.metric("Columns", df.shape[1])
c3.metric("Accuracy", "93.3%", delta="+1.2%", border=True)
st.json({"rows": len(df), "species": 3})
```

## 8. Messages and Status

| Function | Use it for | Example |
|---|---|---|
| `st.success()` | Confirming that an action worked | `st.success("File uploaded.")` |
| `st.info()` | Neutral notes, tips, and context | `st.info("Choose at least one column.")` |
| `st.warning()` | A caution or a non-fatal problem | `st.warning("3 rows have missing values.")` |
| `st.error()` | A validation failure or blocking problem | `st.error("Age must be 18 or older.")` |
| `st.exception()` | Showing a Python traceback while debugging | `st.exception(e)` inside `except` |

```python
score = st.number_input("Score (0-100)", 0, 100, 80)
if score >= 80:
    st.success("Great work!")
elif score >= 50:
    st.info("You passed. Review the missed topics.")
else:
    st.warning("Score is below 50. Please try again.")

try:
    result = 10 / 0
except ZeroDivisionError as e:
    st.exception(e)
```

<div class="tip" markdown="1">
Messages stay on the page until the next rerun. Show them inside an `if` or `else` block so they appear only when the condition is true. Use `st.exception(e)` for debugging; in a finished app, show `st.error("Something went wrong.")` to users instead.
</div>

## 9. Data Visualization

| Function | Needs | Best for | Minimal example |
|---|---|---|---|
| `st.bar_chart()` | Built in | Comparing categories | `st.bar_chart(df, x="species", y="count")` |
| `st.line_chart()` | Built in | Trends over time or order | `st.line_chart(df, x="date", y="sales")` |
| `st.area_chart()` | Built in | Trends with volume | `st.area_chart(df, x="date", y="sales")` |
| `st.scatter_chart()` | Built in | Relationships between numbers | `st.scatter_chart(df, x="x", y="y", color="group")` |
| `st.pyplot()` | Matplotlib | Full control; histograms, box plots, Seaborn | `st.pyplot(fig)` |
| `st.plotly_chart()` | `pip install plotly` | Zoom, hover details, 3-D, scientific charts | `st.plotly_chart(fig, width="stretch")` |

```python
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

df = pd.read_csv("Iris.csv")
means = df.groupby("Species", as_index=False)["PetalLengthCm"].mean()

st.bar_chart(means, x="Species", y="PetalLengthCm")
st.scatter_chart(df, x="SepalLengthCm", y="PetalLengthCm", color="Species")

fig, ax = plt.subplots(figsize=(6, 3))
ax.hist(df["PetalLengthCm"], bins=15, color="#0E7490")
ax.set_xlabel("Petal length (cm)")
ax.set_ylabel("Count")
st.pyplot(fig)
```

```python
# pip install plotly
import pandas as pd
import plotly.express as px
import streamlit as st

df = pd.read_csv("Iris.csv")
fig = px.scatter(df, x="SepalLengthCm", y="PetalLengthCm", color="Species")
st.plotly_chart(fig, width="stretch")
```

<div class="tip" markdown="1">
Built-in charts are interactive and need no extra package. Pass a DataFrame and use `x=` and `y=` with column names; pass a list to `y=` for more than one series. Use `st.pyplot(fig)` for Matplotlib or Seaborn figures. Plotly is optional. For new simple 2-D charts, prefer the built-in charts, and use Plotly for 3-D charts, scientific chart types, or a Plotly figure you already have.
</div>

## 10. Session State

<div class="grid2" markdown="1">
<div class="card" markdown="1">

**What session state means**

`st.session_state` is a dictionary-like store for one user session. A session is one open browser tab. Each user has separate session state. Values in session state survive reruns.

</div>
<div class="card" markdown="1">

**Why Streamlit reruns the app**

Every widget change or button click reruns your script from top to bottom. Ordinary local variables are created again, so their changes are lost. Session state keeps the values you want to remember.

</div>
<div class="card" markdown="1">

**Initialize and read**

```python
if "count" not in st.session_state:
    st.session_state.count = 0

st.write(st.session_state.count)
```

Check `in` before the first read. You can also use the key form: `st.session_state["count"]`.

</div>
<div class="card" markdown="1">

**Update**

```python
st.session_state.count += 1
st.session_state.count = 0
```

Assign a new value to update. Button callbacks such as `on_click=` run before the script reruns, so the page shows the new value on that rerun.

</div>
</div>

```python
import streamlit as st

if "count" not in st.session_state:
    st.session_state.count = 0

def add_one():
    st.session_state.count += 1

def reset():
    st.session_state.count = 0

st.metric("Counter", st.session_state.count)
st.button("Add 1", on_click=add_one)
st.button("Reset", on_click=reset)
```

<div class="tip" markdown="1">
**Widget values and keys.** When you give a widget a `key="student_name"`, Streamlit stores its current value in `st.session_state.student_name`. Read that value in later code or inside a callback. Do not create a new widget with the same key in two places.
</div>

## 11. Forms and User Interaction

A form groups several inputs. Widgets inside a form **do not rerun the app** when they change. Their values are sent together when the user clicks the submit button.

| Pattern | When the script reruns | Typical use |
|---|---|---|
| `st.button()` | Immediately when the button is clicked | One action, such as "Predict" |
| `st.form()` + `st.form_submit_button()` | Only when the submit button is clicked | Several inputs that belong together |

**Rules for forms:** every form needs a unique `key`; every form must contain `st.form_submit_button()`; you cannot put `st.button()` or `st.download_button()` inside a form; forms cannot be nested. Use `clear_on_submit=True` to reset fields after submit.

```python
import streamlit as st

with st.form("registration_form"):
    st.subheader("Student Registration")
    name = st.text_input("Full name")
    student_id = st.text_input("Student ID")
    program = st.selectbox(
        "Program",
        ["BS Data Science", "BS Computer Science"],
    )
    semester = st.radio(
        "Semester", [1, 2, 3, 4], horizontal=True)
    agree = st.checkbox("I confirm the information is correct")
    submitted = st.form_submit_button(
        "Register", type="primary")

if submitted:
    if not name or not student_id or not agree:
        st.error("Fill in every field and confirm the information.")
    else:
        st.success(
            f"Registered {name} ({student_id}) in {program}, "
            f"semester {semester}."
        )
```

<div class="tip" markdown="1">
**Basic button interaction.** Outside a form, use `if st.button("Greet"): st.write(f"Hello, {name}!")`. The click reruns the script, and the `if` block runs only on that rerun. Inside a form, put the action after the `with` block and test `if submitted:`.
</div>

## 12. Caching

Caching stores the result of an expensive function call. On later reruns, Streamlit returns the stored result when the function and its arguments are the same. Use it for slow CSV loads, data preparation, API calls, and model training.

| | `@st.cache_data` | `@st.cache_resource` |
|---|---|---|
| Use for | Data and values you can serialize | Shared resources that are expensive to create |
| Returns | A new **copy** of the cached data each call | The **same shared object** each call |
| Safe to change the result? | Yes; each caller gets its own copy | No; changes affect all users and reruns |
| Typical examples | DataFrames, lists, dicts, query results, predictions | Trained ML models, database connections, API clients |
| Start here? | Yes; this is the default choice for most functions | Use only when you need a shared resource |

```python
import pandas as pd
import streamlit as st

@st.cache_data
def load_data(path):
    return pd.read_csv(path)

df = load_data("Iris.csv")
```

```python
from sklearn.tree import DecisionTreeClassifier

@st.cache_resource
def train_model(X_train, y_train):
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)
    return model

# X_train and y_train come from train_test_split()
model = train_model(X_train, y_train)
```

<div class="tip" markdown="1">
**Cache keys and clearing.** Streamlit builds the cache key from the function code and the arguments. Different arguments create separate cache entries. Clear one function with `load_data.clear()` or `train_model.clear()`. Clear all data caches with `st.cache_data.clear()`. Add `ttl=600` to expire an entry after 600 seconds.
</div>

## 13. File Handling

**Upload a CSV file, read it with pandas, show it, and offer a download.**

```python
import pandas as pd
import streamlit as st

uploaded = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded is not None:
    df = pd.read_csv(uploaded)
    st.caption(f"{df.shape[0]} rows × {df.shape[1]} columns")
    st.dataframe(df.head(10), hide_index=True)

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download CSV",
        data=csv_bytes,
        file_name="cleaned_data.csv",
        mime="text/csv",
    )
else:
    st.info("Upload a CSV file to start.")
```

<div class="tip" markdown="1">
**Upload notes.** `st.file_uploader()` returns `None` until the user picks a file. Then it returns an `UploadedFile` object, which works directly with `pd.read_csv()`. Use `type=["csv"]` or `type="csv"` to filter the file dialog. Set `accept_multiple_files=True` to get a list of files.
</div>

<div class="tip" markdown="1">
**Download notes.** `st.download_button()` sends `data` (text, bytes, or a file-like object) to the user's browser. For CSV, convert with `df.to_csv(index=False).encode("utf-8")`, set `file_name`, and use `mime="text/csv"`. For Excel, use `mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"`. Add unique `key=` values when you show more than one download button.
</div>

## 14. Navigation

| Approach | Files | Best for |
|---|---|---|
| Sidebar `st.sidebar.selectbox()` or `st.sidebar.radio()` + `if` / `elif` | One file | Small apps, lab exercises, a few sections |
| `st.navigation()` + `st.Page()` | One entry file + one Python file per page | Real multipage apps with separate URLs and larger projects |

**Single-file navigation with a sidebar selectbox.** The simplest option: every section lives in `app.py`, and one variable decides what to show.

```python
import streamlit as st

st.sidebar.title("My App")
page = st.sidebar.selectbox(
    "Go to", ["Home", "Explore Data", "Model"])

if page == "Home":
    st.title("Home")
    st.write("Welcome to my app.")
elif page == "Explore Data":
    st.title("Explore Data")
    st.write("Filters and charts go here.")
else:
    st.title("Model")
    st.write("Model results go here.")
```

Use `st.sidebar.radio("Go to", [...])` instead of `selectbox` when you want all page names visible at once. This is still one file and one script rerun per change. There is no separate URL for each page.

**Multipage navigation with `st.navigation()` and `st.Page()`.** Each page is its own `.py` file with ordinary Streamlit code. The entry file registers pages, builds the sidebar menu, and runs the selected page.

```python
# app.py — the entry point. Run this file: streamlit run app.py
import streamlit as st

home = st.Page("pages/home.py", title="Home",
               icon=":material/home:", default=True)
data = st.Page("pages/data.py", title="Explore Data",
               icon=":material/table:")
model = st.Page("pages/model.py", title="Model",
                icon=":material/analytics:")

pg = st.navigation([home, data, model])
pg.run()
```

```python
# pages/home.py — an ordinary page file
import streamlit as st

st.title("Home")
st.write("Welcome to the multipage app.")
```

<div class="tip" markdown="1">
**Multipage rules.** `st.Page("pages/home.py", ...)` registers a page file. `st.navigation([...])` returns the selected page object and shows the navigation menu in the sidebar when there is more than one page. Call `pg.run()` once to execute it. Put shared setup such as `st.set_page_config()` in the entry file, not in each page file. Group pages with a dictionary: `st.navigation({"Explore": [home, data], "Model": [model]})`.
</div>

## 15. Common Streamlit Patterns

Ready-to-use snippets. Patterns 4–8 read `Iris.csv` from the folder that contains `app.py`.

### 15.1 Student information form

```python
import streamlit as st

with st.form("student_info"):
    name = st.text_input("Full name")
    program = st.selectbox(
        "Program", ["BS Data Science", "BS Computer Science"])
    semester = st.radio(
        "Semester", [1, 2, 3, 4], horizontal=True)
    submitted = st.form_submit_button("Show info")

if submitted:
    st.success(f"{name} — {program}, semester {semester}")
```

### 15.2 Marks calculator

```python
import streamlit as st

quiz = st.number_input("Quiz (out of 10)", 0.0, 10.0, 7.0)
mid = st.number_input("Midterm (out of 30)", 0.0, 30.0, 22.0)
final = st.number_input("Final (out of 60)", 0.0, 60.0, 48.0)

total = quiz + mid + final
st.metric("Total marks", f"{total:.1f} / 100")
if total >= 85:
    grade = "A"
elif total >= 75:
    grade = "B"
elif total >= 60:
    grade = "C"
else:
    grade = "F"
st.metric("Grade", grade)
```

### 15.3 CSV file viewer

```python
import pandas as pd
import streamlit as st

uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
if uploaded is not None:
    df = pd.read_csv(uploaded)
    st.caption(f"{df.shape[0]} rows × {df.shape[1]} columns")
    st.dataframe(df.head(20), hide_index=True)
    with st.expander("Summary statistics"):
        st.write(df.describe())
else:
    st.info("Upload a CSV file to preview it.")
```

### 15.4 Simple dashboard metrics

```python
import pandas as pd
import streamlit as st

df = pd.read_csv("Iris.csv")
st.title("Iris Dashboard")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", len(df))
c2.metric("Species", df["Species"].nunique())
c3.metric("Mean petal length", f"{df['PetalLengthCm'].mean():.2f} cm")
c4.metric("Max petal width", f"{df['PetalWidthCm'].max():.1f} cm")
```

### 15.5 Bar chart

```python
import pandas as pd
import streamlit as st

df = pd.read_csv("Iris.csv")
means = df.groupby("Species", as_index=False)["PetalLengthCm"].mean()
st.subheader("Mean petal length by species")
st.bar_chart(means, x="Species", y="PetalLengthCm")
```

### 15.6 Interactive filters

```python
import pandas as pd
import streamlit as st

df = pd.read_csv("Iris.csv")
species = st.sidebar.multiselect(
    "Species", sorted(df["Species"].unique()),
    default=sorted(df["Species"].unique()))
min_petal = st.sidebar.slider(
    "Minimum petal length (cm)", 1.0, 7.0, 1.0)
filtered = df[df["Species"].isin(species) &
              (df["PetalLengthCm"] >= min_petal)]
st.metric("Rows shown", len(filtered))
st.dataframe(filtered, hide_index=True)
```

### 15.7 Basic data visualization

```python
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

df = pd.read_csv("Iris.csv")
st.scatter_chart(df, x="SepalLengthCm", y="PetalLengthCm",
                 color="Species")

fig, ax = plt.subplots(figsize=(6, 3))
df.boxplot(column="PetalLengthCm", by="Species", ax=ax)
ax.set_title("Petal length by species")
ax.set_xlabel("Species")
ax.set_ylabel("Petal length (cm)")
plt.suptitle("")
st.pyplot(fig)
```

### 15.8 Machine Learning prediction interface

```python
import pandas as pd
import streamlit as st
from sklearn.tree import DecisionTreeClassifier

FEATURES = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]

@st.cache_resource
def train_model():
    df = pd.read_csv("Iris.csv")
    return DecisionTreeClassifier(random_state=42).fit(
        df[FEATURES], df["Species"])

model = train_model()
st.subheader("Predict the Iris species")
sepal_length = st.slider("Sepal length (cm)", 4.0, 8.0, 5.8, 0.1)
sepal_width = st.slider("Sepal width (cm)", 2.0, 4.5, 3.0, 0.1)
petal_length = st.slider("Petal length (cm)", 1.0, 7.0, 3.8, 0.1)
petal_width = st.slider("Petal width (cm)", 0.1, 2.5, 1.2, 0.1)

if st.button("Predict", type="primary"):
    X_new = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=FEATURES)
    species = model.predict(X_new)[0]
    proba = model.predict_proba(X_new)[0]
    st.success(f"Predicted species: {species}")
    st.bar_chart(pd.DataFrame({"Probability": proba}, index=model.classes_))
```

The model is trained once and reused on later clicks. `predict()` returns the class label; `predict_proba()` returns one probability per class in the order of `model.classes_`.

<div class="trouble" markdown="1">

## 16. Common Errors and Troubleshooting

| Problem | Likely cause | Solution |
|---|---|---|
| `streamlit` is not recognized | The Python Scripts folder is not on PATH, or Streamlit is in another environment | Activate the same environment and run `python -m streamlit run app.py`. If needed, reinstall with `python -m pip install streamlit`. |
| `ModuleNotFoundError: No module named ...` | The package is not installed in the active Python environment | Install all course packages: `pip install streamlit pandas numpy matplotlib seaborn scikit-learn`. Install `plotly` only for `st.plotly_chart()`. |
| Incorrect file path / `FileNotFoundError` | The working folder is not the folder of `app.py`, or the file name is wrong | Keep data files next to `app.py`. Build the path from the script: `Path(__file__).parent / "Iris.csv"` with `from pathlib import Path`. |
| Incorrect indentation / `IndentationError` | Missing colon, mixed tabs and spaces, or wrong indent level | Use 4 spaces per level. Add `:` after `if`, `for`, `def`, and `with`. Use spaces only, never tabs. |
| Widget values reset | Every rerun recreates normal variables | Store values in `st.session_state` (Section 10), or submit inputs together with `st.form()` (Section 11). Give widgets stable `key=` names. |
| CSV file not found | Relative path, wrong name, or trying to open an uploaded file by its name | For uploads, pass the uploaded object directly: `pd.read_csv(uploaded)`. For local files, use `Path(__file__).parent / "Iris.csv"`. If the file has special characters, try `encoding="latin-1"`. |
| Port already in use | Port `8501` is used by another app | Choose another port: `streamlit run app.py --server.port 8502`. Or close the other Streamlit process. |
| Application not updating as expected | File not saved, stale cache, or inputs waiting for form submit | Save `app.py`, refresh the browser, and clear the cache with `st.cache_data.clear()`. Check that inputs are not inside a form that was not submitted. |
| Duplicate widget key error | Two widgets share the same generated key or `key=` | Give each widget a unique `key="..."`. Do not copy a widget and leave the same key. |
| `set_page_config` error | `st.set_page_config()` is not the first Streamlit command, or it appears more than once | Put one `st.set_page_config()` at the top, right after the imports, and only in the entry file of a multipage app. |

<div class="tip" markdown="1">
**Debug checklist.** Read the last line of the traceback first; it names the error. Run the app with `python -m streamlit run app.py` to rule out PATH problems. Test data loading in plain Python before you add Streamlit. Watch the terminal for red error messages, and call `st.write(df.head())` to check what your data really contains.
</div>

</div>

<!-- pagebreak -->

## 17. Quick Reference

<div class="qr" markdown="1">
<div class="qcard" markdown="1">

**Run and configure**
- `pip install streamlit`
- `streamlit --version`
- `streamlit run app.py`
- `streamlit run app.py --server.port 8502`
- `python -m streamlit run app.py`
- `st.set_page_config(page_title="App", page_icon="📊", layout="wide")`
- `st.stop()` stops the script; `st.rerun()` reruns it now

</div>
<div class="qcard" markdown="1">

**Text and display**
- `st.title("Title")`
- `st.header("Heading")`
- `st.subheader("Subheading")`
- `st.write("Text or object")`
- `st.text("Plain text")`
- `st.markdown("**Bold** text")`
- `st.caption("Small note")`
- `st.code("x = 1", language="python")`
- `st.latex(r"E = mc^2")`
- `st.divider()`

</div>
<div class="qcard" markdown="1">

**Media**
- `st.image("photo.jpg", caption="Flower", width=320)`
- `st.audio("song.mp3")`
- `st.video("demo.mp4", start_time=5)`

**Data display**
- `st.dataframe(df, hide_index=True)` interactive
- `st.table(df.head())` static
- `st.metric("Accuracy", "93.3%", delta="+1.2%")`
- `st.json({"rows": 150, "species": 3})`

</div>
<div class="qcard" markdown="1">

**Widgets and returned values**
- `clicked = st.button("Save")` → `bool`
- `name = st.text_input("Name")` → `str`
- `bio = st.text_area("Bio")` → `str`
- `age = st.number_input("Age", 1, 120, 20)` → `int`
- `x = st.selectbox("Pick", ["A", "B"])` → option
- `xs = st.multiselect("Pick", ["A", "B"])` → `list`
- `x = st.radio("Pick", ["A", "B"])` → option
- `ok = st.checkbox("Agree")` → `bool`
- `n = st.slider("Rows", 5, 150, 20)` → number
- `d = st.date_input("Date")` → `date`
- `t = st.time_input("Time")` → `time`
- `f = st.file_uploader("CSV", type=["csv"])` → `UploadedFile` or `None`
- `c = st.color_picker("Color")` → hex `str`

</div>
<div class="qcard" markdown="1">

**Layout**
- `with st.sidebar:`
- `a, b = st.columns([2, 1])`
- `t1, t2 = st.tabs(["Table", "Chart"])`
- `with st.expander("Details"):`
- `with st.container(border=True):`
- `slot = st.empty()` then `slot.write(...)`
- `with st.popover("Filters"):`

**Messages**
- `st.success("Saved.")`
- `st.info("Choose a column.")`
- `st.warning("3 values are missing.")`
- `st.error("Name is required.")`
- `st.exception(e)`

</div>
<div class="qcard" markdown="1">

**Charts**
- `st.bar_chart(df, x="Species", y="Count")`
- `st.line_chart(df, x="Date", y="Sales")`
- `st.area_chart(df, x="Date", y="Sales")`
- `st.scatter_chart(df, x="x", y="y", color="group")`
- `st.pyplot(fig)` for Matplotlib / Seaborn
- `st.plotly_chart(fig)` needs `pip install plotly`

**State, forms, cache**
- `if "count" not in st.session_state: st.session_state.count = 0`
- `st.session_state.count += 1`
- `with st.form("my_form"):` + `submitted = st.form_submit_button("Submit")`
- `@st.cache_data` for data and results
- `@st.cache_resource` for models and connections
- `load_data.clear()`; `st.cache_data.clear()`

</div>
<div class="qcard" markdown="1">

**Files**
- `f = st.file_uploader("CSV", type=["csv"])`
- `df = pd.read_csv(f)`
- `st.download_button("Download", data=csv_bytes, file_name="data.csv", mime="text/csv")`

**Navigation**
- Single file: `page = st.sidebar.selectbox("Go to", ["Home", "Data"])`, then `if page == "Home": ...`
- Multipage, in `app.py`:
  `pg = st.navigation([st.Page("pages/home.py", title="Home", default=True), st.Page("pages/data.py", title="Data")])`
  `pg.run()`

</div>
<div class="qcard" markdown="1">

**Fix it fast**
- `streamlit` not found → `python -m streamlit run app.py`
- Missing package → `pip install ...` in the active environment
- File not found → `Path(__file__).parent / "file.csv"`; uploads: `pd.read_csv(uploaded)`
- Values reset → use `st.session_state` or `st.form()`
- Port busy → `--server.port 8502`
- Not updating → save, refresh, clear cache, submit the form
- Indentation error → 4 spaces, add `:`

</div>
</div>
