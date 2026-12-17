# Streamlit Practical Exercises

**Course:** Introduction to Data Science / BS Data Science
**Related lectures:** Lecture 1 (Introduction to Streamlit) and Lecture 2 (Data Science and ML Dashboard)
**Example project:** `app.py` with `Iris.csv`

## How to use this sheet

- Do the exercises after the matching lecture. Exercises 1 and 2 follow Lecture 1; Exercises 3–5 follow Lecture 2.
- Each exercise gives a goal, the tasks, hints, and the expected outcome. **Complete solutions are not included on purpose**: the goal is to write and debug the code yourself.
- Save each app in its own file, for example `exercise_1.py`. Run every app from the folder that contains its data file with:

```
streamlit run exercise_1.py
```

- If something fails, read the error in the terminal first. It usually names the file and the line.
- Check your own work against the **Expected outcome** list before you ask for help.

**Rule for all exercises:** type the code yourself. Copying a full app from the internet will not help you explain it in the lab or the exam.

---

## Exercise 1 — Personal Info App (Lecture 1)

**Goal:** practise the main widgets and the values they return.

### Tasks

1. Create `exercise_1.py` that starts with `import streamlit as st`.
2. Add a page title and a short introduction with `st.write` or `st.markdown`.
3. Ask for the user's name with `st.text_input`.
4. Let the user pick a city from at least four cities with `st.selectbox`.
5. Let the user pick a favourite number from 0 to 100 with `st.slider` or `st.number_input`.
6. Let the user pick a study time (Morning, Afternoon, Evening) with `st.radio`.
7. Add a checkbox with the label "I agree to join the study group".
8. Add a button "Show summary". When the user clicks it, show all answers on the page with `st.write`, and show the chosen study time with `st.metric`.
9. If the user ticked the checkbox, also show a short friendly message.

### Hints

- Every widget returns a value. Store it in a variable, for example `name = st.text_input(...)`, then use the variable later.
- `st.button(...)` returns `True` only in the run caused by the click. Put the summary inside `if st.button("Show summary"):`.
- Inside that `if`, another `if agree:` works fine for the checkbox message.
- `st.metric` takes a label and a value: `st.metric("Study time", study_time)`.
- Start every app with the import line. Check the spelling of each function name and the quotation marks.

### Expected outcome

- The page shows the title, the introduction and all six widgets in a sensible order.
- Before the button is clicked, no summary is shown.
- After the click, the page shows the name, city, favourite number, study time, the agreement status and the study-time metric.
- Changing any widget after the click updates the page on the next rerun.
- If the checkbox is ticked, the friendly message appears in the summary; if it is not ticked, the message does not appear.

### Extension (optional)

Show the summary in two columns with `st.columns`: answers on the left, the metric and message on the right.

---

## Exercise 2 — Marks Calculator (Lecture 1)

**Goal:** combine numeric widgets, calculations, conditions and messages.

### Tasks

1. Create `exercise_2.py` with `import streamlit as st`.
2. Ask for a student name with `st.text_input`.
3. Take three marks with two sliders and one `st.number_input`:
   - Quiz out of 20
   - Assignment out of 30
   - Final exam out of 50
4. Give every widget a sensible default value.
5. Calculate the total out of 100.
6. Show the total with `st.metric`, and show a sentence like "Sara scored 79 out of 100" with `st.write`.
7. Show `st.success("Result: PASS")` when the total is 50 or more, and `st.error("Result: FAIL")` otherwise.
8. Show the grade with a small `if/elif/else` chain, for example:
   - 85 or more: A
   - 70 to 84: B
   - 50 to 69: C
   - below 50: F
9. If the name field is empty, the sentence should still make sense (for example use the word "Student" instead of an empty name).

### Hints

- Sum the three variables into a new variable such as `total = quiz + assignment + exam`.
- Use an f-string to round to one decimal place, for example `f"{total:.1f}"`.
- `st.metric("Total", total)` shows the number in large type. You can also add a `delta` value if you want.
- `name or "Student"` returns the name if it is not empty, and the word "Student" if it is empty.
- Check the order of your `if/elif/else` branches: start from the highest grade.

### Expected outcome

- The page shows the name field, three mark widgets and a total metric.
- Moving a slider or changing a number updates the total, the sentence, the PASS/FAIL message and the grade at once.
- A total of exactly 50 shows PASS and grade C.
- A total of 84 shows B; 85 shows A.
- An empty name still gives a readable sentence such as "Student scored 79 out of 100".

### Extension (optional)

Add a checkbox "Show breakdown". When it is ticked, show a small table with the three marks and their maximum values using `st.table` or `st.dataframe`.

---

## Exercise 3 — CSV Visualization Dashboard (Lecture 1, Part 4 · Lecture 2, Part 2)

**Goal:** load a CSV file and turn it into a small exploratory dashboard.

### Tasks

1. Choose a small CSV file with at least four columns and at least 30 rows. Use your own data, or a subset of `Iris.csv`, or any public CSV that is safe to open. Put it in the same folder as your app.
2. Create `exercise_3.py`. Load the file with `pd.read_csv` inside a function decorated with `@st.cache_data`.
3. Add a `st.sidebar` with the title of your dashboard.
4. In the main page, show:
   - `st.dataframe(df.head())`
   - the shape of the data (`df.shape`)
   - the column names (`list(df.columns)`)
   - a missing-value check (`df.isnull().sum()`)
5. Add a `st.selectbox` that lets the user choose one column from the columns that are numbers. Store the list of numeric columns with `df.select_dtypes(include="number").columns`.
6. Show three `st.metric` cards for the chosen column: mean, minimum and maximum. Round them with `round(value, 2)` or an f-string.
7. Show a histogram of the chosen column. You may use a Matplotlib/seaborn figure with `st.pyplot`, or another chart function you know.
8. Add a second chart that uses a categorical (text) column: count the rows per category with `value_counts()` and show the result as a bar chart.
9. Put the charts inside `st.tabs(["Histogram", "Categories"])`, or use `st.columns(2)` to place them side by side.
10. Put a short "How to read this" caption under each chart with `st.caption` or `st.markdown`.

### Hints

- Import pandas, streamlit, matplotlib and seaborn at the top. Use `matplotlib.pyplot` and `seaborn` as in the lecture.
- If your CSV uses a different separator, `pd.read_csv("file.csv", sep=";")` may help. Open the file in a text editor to check.
- `df[column].mean()`, `.min()`, `.max()` compute the three metrics.
- `df[column].value_counts()` returns a Series with the category names as its index.
- To avoid a seaborn palette warning, pass the same column to `hue` and add `legend=False` for a box plot.
- If `st.pyplot(fig)` is called twice, create two separate figures with `plt.subplots()`.

### Expected outcome

- The sidebar shows the dashboard title.
- The first table shows five rows of your CSV; the shape matches the real number of rows and columns.
- The missing-value check lists every column. If you used `Iris.csv`, all values are 0.
- Changing the selectbox updates the three metrics and the histogram without any page reload button.
- The second chart shows one bar per category.
- Both charts have titles and axis labels that a new reader can understand, and a short reading guide under each one.
- The app still works after a browser refresh (no error messages in the terminal).

### What to write in your notebook

In three sentences: which column has the largest spread, how you know, and which chart shows it best.

---

## Exercise 4 — Interactive Iris Prediction (Lecture 2, Parts 3–4)

**Goal:** train a classifier on the Iris data and let the user make a prediction with sliders.

### Tasks

1. Create `exercise_4.py`. It must load `Iris.csv` from the same folder.
2. Load the data with `pd.read_csv` and remove the `Id` column. Keep the four measurement columns and the `Species` column.
3. Build `X` (the four measurements) and `y` (the species). Show their shapes with `st.write`.
4. Split the data with:

   `train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)`

5. Train **one** classifier of your choice from this list: `DecisionTreeClassifier(random_state=42)`, `KNeighborsClassifier(n_neighbors=5)` or `LogisticRegression(max_iter=200)`.
6. Show the accuracy on the test set with `st.metric`. Calculate it with `accuracy_score(y_test, predictions)` and multiply by 100.
7. Add a section "Try a prediction" with four `st.slider` widgets, one for each measurement. Use sensible minimum and maximum values based on the dataset, and a default value near the middle.
8. When the user clicks a button "Predict species":
   - build a one-row DataFrame from the four slider values, with the same column names as `X` (a good way is `columns=X.columns`)
   - call `model.predict(new_flower)[0]`
   - show the result with `st.success`
9. Show the probabilities for the three classes with `model.predict_proba(new_flower)[0]`. Display each class name and its percentage (for example `f"{p:.1%}"`). The class names are in `model.classes_`.
10. Add a short note explaining that the slider limits come from the dataset.

### Hints

- `train_test_split` returns four values in this order: `X_train, X_test, y_train, y_test`.
- `model.fit(X_train, y_train)` is the learning step. `predict` and `predict_proba` expect the same feature order as `X`, so use `columns=X.columns` when you build the one-row DataFrame.
- Wrap the model training in `@st.cache_resource` (or train it once in a cached function) so it is not trained again on every slider move. Ask yourself what happens if you train inside the button's `if` block.
- To display probabilities, loop over `zip(model.classes_, probabilities)`. `st.write` or `st.metric` can show each line.
- If you see a convergence warning for Logistic Regression, keep `max_iter=200`.
- Keep the `if st.button(...)` block small: build the input row and the prediction only after the click, or show a message before the click that asks the user to press the button.

### Expected outcome

- The page shows the shapes of X and y: `(150, 4)` and `(150,)`.
- An accuracy metric appears. Values close to the lecture example are expected (Decision Tree about 93%, KNN about 100%, Logistic Regression about 97% for this split). Exact values depend on the classifier you choose.
- Before a click, the page does not show a prediction (or clearly says "Press the button").
- After a click, the page shows the predicted species and three probabilities that add up to about 100%.
- A flower with small petals (for example petal length 1.5 cm and petal width 0.2 cm) is predicted as `Iris-setosa`.
- A flower with large petals (for example petal length 5.5 cm and petal width 2.0 cm) is predicted as `Iris-virginica` (or shows a high virginica probability).
- Changing a slider and clicking again updates the prediction. No error appears when the button is clicked twice.

### Extension (optional)

Add a `st.selectbox` to choose between the three models, train all three once, and use the chosen one for the prediction.

---

## Exercise 5 — Improve the Dashboard (Lecture 2, Part 4)

**Goal:** extend the provided `app.py` in a way that makes it more useful for a real user. Work on a copy (for example `app_improved.py`) so the original stays intact for the lecture.

Choose **one** of the three improvements below (or propose your own idea to the instructor).

### Option A — Add a new chart section

- Show a chart that is not already in the Visualization section. Ideas: a **violin plot** of petal width by species, a **pie or donut chart** of species counts, a **scatter plot with a selected feature on the x-axis and another on the y-axis**.
- Add it as a new tab or a new expander in the Data Visualization section.
- Add a "How to read this chart" caption that explains it in plain words, in the same style as the existing charts.
- Add a `st.selectbox` so the user can choose at least one feature for the chart.

### Option B — Add a new model

- Add a fourth classifier to the comparison, for example `GaussianNB()` or `SVC()`. Import it from the correct Scikit-learn module.
- Train it on the same training rows and test it on the same test rows as the other three models.
- Add it to the comparison table and the bar chart, and to the Make Predictions selectbox if you want to use it for predictions.
- Update the "best model" logic so it still shows the correct answer.

### Option C — Improve the user experience and layout

- Add `st.sidebar` controls that actually filter what is shown, for example a minimum petal length slider that filters the Visual Summary and the Dataset Explorer table.
- Add a short "Welcome" expander on the Home page that explains the order in which a new user should open the sections.
- Improve the loading state: wrap model training so the user sees a consistent page and does not wait more than necessary.
- Make sure every input widget has a clear label, a sensible default value and a `key`.

### Hints

- Read the existing code first. Find the function for the section you want to change, then add your code inside that function.
- Reuse the existing helpers and style: the same `st.tabs` pattern, the same figure size, the same `st.pyplot(fig)` call and the same kind of caption.
- For a new model, check the Scikit-learn documentation for the import path and constructor arguments. If a model needs scaled features, say so in a caption.
- Always test the full app after your change: switch between all eight sections in the sidebar and try the prediction page.
- If your change breaks another section, read the terminal error and check variable names you may have reused.

### Expected outcome

- The original sections still work exactly as before.
- The new feature is visible in the app and can be reached from the sidebar without errors.
- The new content has a title, a short explanation in plain words and, where relevant, a label on each axis.
- The app runs from a clean start (`streamlit run app_improved.py`) without warnings or errors in the terminal.
- You can explain in two or three sentences what you changed, why it helps the user, and what you tested.

---

## Self-check before submitting any exercise

- [ ] The app starts with `streamlit run <file>.py` and opens at `http://localhost:8501`.
- [ ] All data and image files are in the same folder as the app.
- [ ] The terminal shows no error messages after interacting with every widget once.
- [ ] Every widget has a clear label, and every chart has a title and axis labels.
- [ ] Variable names are descriptive and the code is indented consistently.
- [ ] I can explain what each widget returns and why the page updates when I change an input.
