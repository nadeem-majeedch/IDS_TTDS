# ==========================================
# CLASSROOM DEMONSTRATION: MY FIRST STREAMLIT APP
# ==========================================
#
# How to run this file:
#   streamlit run class_demo_app.py
#
# Important Streamlit idea:
# Streamlit reruns this whole Python file from top to bottom
# every time the user clicks a button or changes a widget.
# That is why the page updates when you interact with it.
# We do not need session state or callbacks for this demo.


# ==========================================
# STEP 1: IMPORT STREAMLIT
# ==========================================

# "import" loads a library so we can use its commands in this file.
# Streamlit is a Python library that turns Python code into a web app.
# We write "as st" to give Streamlit a short name, so we type st.title
# instead of streamlit.title. This is only a shortcut.
import streamlit as st

# We also import pandas, a library for working with tables of data.
# We use the short name pd, so we can write pd.DataFrame later.
import pandas as pd


# ==========================================
# STEP 2: CONFIGURE THE APPLICATION
# ==========================================

# st.set_page_config sets up the browser page.
# page_title  -> the text shown on the browser tab.
# page_icon   -> the small picture shown on the browser tab.
# layout      -> "wide" uses more of the screen width.
st.set_page_config(
    page_title="My First Streamlit App",
    page_icon="📚",
    layout="wide"
)


# ==========================================
# STEP 3: DISPLAY TITLE AND TEXT
# ==========================================

# st.title shows the largest heading on the page.
# Use it once at the top for the main page title.
st.title("My First Streamlit Application")

# st.header shows a large section heading.
# Use it to separate major parts of the page.
st.header("Introduction to Streamlit")

# st.subheader shows a smaller heading below st.header.
st.subheader("Learning Streamlit with Python")

# st.write shows text and many other Python values on the page.
st.write("Streamlit allows us to build web applications using Python.")

# st.text shows plain text. It does not read Markdown symbols.
st.text("This is a simple text example.")

# st.markdown shows text that can use simple formatting.
# Two stars ** around text make the text bold.
st.markdown("**Welcome to Streamlit!**")


# ==========================================
# STEP 4: DISPLAY A DIVIDER AND CAPTION
# ==========================================

# st.divider draws a horizontal line to separate page sections.
st.divider()

# st.caption shows small, light text, usually under a title or image.
st.caption("This is a beginner-level classroom demonstration.")


# ==========================================
# STEP 5: DISPLAY A MESSAGE
# ==========================================

# Streamlit has four message boxes with different colours and meanings.
# st.info    -> a blue box for general information.
# st.success -> a green box for a good result.
# st.warning -> a yellow box for a warning.
# st.error   -> a red box for an error.

# Show an information message.
st.info("This is an information message.")

# Show a success message.
st.success("Your application is running successfully!")

# Show a warning message.
st.warning("This is a warning message.")

# Show an error message.
st.error("This is an error message.")


# ==========================================
# STEP 6: DISPLAY AN IMAGE
# ==========================================

# st.image shows a picture on the page.
# The first part is the image location. Here it is a web link.
# caption adds a small text below the image.
st.image("https://placehold.co/600x300", caption="My First Image")


# ==========================================
# STEP 7: DISPLAY A BUTTON
# ==========================================

# st.button creates a clickable button.
# It returns True on the click, and False at other times.
# "if" runs the indented code only when the value is True.
# So the message appears only after the user clicks the button.
if st.button("Click Me"):
    st.write("You clicked the button!")


# ==========================================
# STEP 8: TEXT INPUT
# ==========================================

# st.text_input shows a box where the user can type text.
# Streamlit stores the typed text in the Python variable "name".
# The page reruns when the user types, so "name" always has the new text.
name = st.text_input("Enter Your Name")

# Show the current value of the variable "name" on the page.
st.write("Your Name:", name)


# ==========================================
# STEP 9: NUMBER INPUT
# ==========================================

# st.number_input shows a box for numbers only.
# min_value -> the smallest number the user can enter.
# max_value -> the largest number the user can enter.
# Streamlit stores the chosen number in the variable "age".
age = st.number_input("Enter Your Age", min_value=1, max_value=100)

# Show the current value of the variable "age" on the page.
st.write("Your Age:", age)


# ==========================================
# STEP 10: SELECTBOX
# ==========================================

# st.selectbox shows a dropdown list.
# The second part is a Python list of choices.
# The user can pick only one choice from the list.
# Streamlit stores the chosen text in the variable "department".
department = st.selectbox(
    "Select Your Department",
    ["Computer Science", "Data Science", "Software Engineering"]
)

# Show the department the user selected.
st.write("Selected Department:", department)


# ==========================================
# STEP 11: RADIO BUTTONS
# ==========================================

# st.radio shows a list of choices with round buttons.
# The user can pick only one choice.
# Streamlit stores the chosen text in the variable "gender".
gender = st.radio(
    "Select Your Semester",
    ["1st Semester", "2nd Semester", "3rd Semester", "4th Semester"]
)

# Show the semester the user selected.
st.write("Selected Semester:", gender)


# ==========================================
# STEP 12: CHECKBOX
# ==========================================

# st.checkbox shows a small box the user can tick or untick.
# It returns True when the box is ticked, and False when it is empty.
# We store that True or False value in the variable "agree".
agree = st.checkbox("I understand the basic Streamlit concepts")

# "if agree" means "if agree is True".
# So the message appears only when the box is ticked.
if agree:
    st.success("Thank you!")


# ==========================================
# STEP 13: SLIDER
# ==========================================

# st.slider shows a bar the user can drag.
# 0    -> the minimum value.
# 100  -> the maximum value.
# 50   -> the starting value before the user moves the slider.
# Streamlit stores the chosen number in the variable "marks".
marks = st.slider("Select Your Marks", 0, 100, 50)

# Show the marks the user selected.
st.write("Your Marks:", marks)


# ==========================================
# STEP 14: DISPLAY A SIMPLE TABLE
# ==========================================

# A dictionary stores data as key: value pairs.
# Here each key is a column name, and each value is a list of column data.
data = {
    "Student": ["Ali", "Sara", "Ahmed", "Ayesha"],
    "Marks": [85, 92, 78, 88]
}

# pd.DataFrame turns the dictionary into a table with rows and columns.
df = pd.DataFrame(data)

# Show a section heading for the table.
st.subheader("Student Marks")

# st.dataframe shows the table on the page as an interactive grid.
st.dataframe(df)


# ==========================================
# STEP 15: DISPLAY A METRIC
# ==========================================

# st.metric shows one important number in a large style.
# The first part is the label, and the second part is the value.
# Metrics are common in dashboards to show key results quickly.
# The average of 85, 92, 78, and 88 is 85.75.
st.metric("Average Marks", "85.75")


# ==========================================
# STEP 16: DISPLAY A SIMPLE CHART
# ==========================================

# Show a section heading for the chart.
st.subheader("Student Marks Chart")

# st.bar_chart draws a bar chart directly from a pandas DataFrame.
# set_index("Student") makes the student names the labels on the chart.
st.bar_chart(df.set_index("Student"))


# ==========================================
# STEP 17: SIDEBAR
# ==========================================

# The sidebar is a separate area on the left side of the page.
# We use st.sidebar before a command to place it in the sidebar.
# The sidebar is useful for menus, filters, and extra information.
st.sidebar.title("My Sidebar")

# Write a short message in the sidebar.
st.sidebar.write("This content appears in the sidebar.")


# ==========================================
# STEP 18: COLUMNS
# ==========================================

# st.columns(2) divides the page into two side-by-side sections.
# The two sections are stored in the variables col1 and col2.
col1, col2 = st.columns(2)

# The "with" keyword puts the next commands inside a chosen column.
with col1:
    st.write("First Column")

with col2:
    st.write("Second Column")


# ==========================================
# STEP 19: FINAL STUDENT INFORMATION EXAMPLE
# ==========================================

# This small example uses widgets and ideas from the steps above.
# Show a heading for the example.
st.subheader("Student Information Example")

# Ask the student to type a name and store it in "student_name".
student_name = st.text_input("Student Name")

# Ask the student to pick a department and store it in "student_department".
student_department = st.selectbox(
    "Student Department",
    ["Computer Science", "Data Science", "Software Engineering"]
)

# Ask the student to enter marks and store the number in "student_marks".
# The default value is 75, and the allowed range is 0 to 100.
student_marks = st.number_input(
    "Student Marks", min_value=0, max_value=100, value=75
)

# Show the greeting and result only when the student typed a name.
# "!= \"\"" means "is not empty".
if student_name != "":
    st.success("Hello, " + student_name + "! Welcome to Streamlit.")

    # Show the information the student entered.
    st.write("Name:", student_name)
    st.write("Department:", student_department)
    st.write("Marks:", student_marks)

    # Use a simple if condition to show pass or fail.
    # The pass mark is 40.
    if student_marks >= 40:
        st.info("Result: Pass")
    else:
        st.error("Result: Fail")
else:
    # This message appears when the name box is empty.
    st.write("Please enter your name to see your information.")
