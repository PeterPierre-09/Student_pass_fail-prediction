🎓 Student Pass/Fail Prediction
A beginner-friendly Machine Learning classification project that analyzes student academic data and predicts whether a student is likely to Pass or Fail using Logistic Regression.
This project demonstrates a complete basic machine learning workflow, from data cleaning and exploratory data analysis (EDA) to feature engineering, model training, evaluation, and prediction on new student data.

📌 Project Overview
The goal of this project is to understand which student-related factors are associated with academic success and build a machine learning model that can predict a student's pass/fail outcome.
The project covers:
- Data loading and inspection
- Data quality checking
- Missing-value handling
- Duplicate detection and removal
- Invalid-value detection and correction
- Outlier analysis
- Exploratory Data Analysis (EDA)
- Correlation analysis
- Feature engineering
- Train/test splitting
- Feature scaling
- Logistic Regression
- Model evaluation
- Prediction on new data
- Model saving and loading

📂 Dataset
The dataset used in this project is:
"01_student_pass_fail.csv"

Features
Feature| Description
"study_hours"| Number of hours a student spends studying
"attendance"| Student attendance percentage
"assignments_completed"| Number of assignments completed
"previous_score"| Student's previous academic score
"pass"| Target variable: 0 = Fail, 1 = Pass

🔎 Dataset Inspection
The original dataset contained:
- 1,020 rows
- 5 columns

During data inspection, the following issues were identified:
- 20 duplicate rows
- Missing values in numerical columns
- Negative study hours
- Attendance values above 100
- Negative assignment values
- Previous scores above 100
These issues were addressed during the data-cleaning stage.
🧹 Data Cleaning
The following cleaning steps were performed:
1. Remove duplicates
Duplicate records were removed using:
clean_df = df.drop_duplicates().copy()
This reduced the dataset from 1,020 rows to 1,000 rows.

2. Handle invalid values
Invalid values were converted to missing values ("NaN").
Examples:
clean_df.loc[clean_df["study_hours"] < 0, "study_hours"] = np.nan
clean_df.loc[
    (clean_df["attendance"] < 0) |
    (clean_df["attendance"] > 100),
    "attendance"
] = np.nan

clean_df.loc[
    clean_df["assignments_completed"] < 0,
    "assignments_completed"
] = np.nan

clean_df.loc[
    (clean_df["previous_score"] < 0) |
    (clean_df["previous_score"] > 100),
    "previous_score"
] = np.nan

3. Handle missing values
Missing numerical values were replaced with the median:
for column in numeric_columns:
    clean_df[column] = clean_df[column].fillna(
        clean_df[column].median()
    )

📊 Exploratory Data Analysis
Several visualizations were created to understand the dataset.
Study Hours Distribution
A histogram was used to understand how study hours were distributed among students.

Pass vs Fail
A count plot was used to visualize the number of students who passed and failed.

The dataset contained:
- 813 Pass
- 207 Fail

Study Hours vs Pass/Fail
Students who passed had a higher average number of study hours:
Outcome| Average Study Hours
Fail| 2.63
Pass| 6.16
This suggests that study hours are strongly associated with student performance.

Attendance vs Pass/Fail
Average attendance was also higher among students who passed:
Outcome| Average Attendance
Fail| 67.07%
Pass| 76.05%

🔗 Correlation Analysis
A correlation matrix and heatmap were used to examine relationships between the numerical variables.
"study_hours" showed the strongest simple correlation with the "pass" target, at approximately 0.54.
This indicates a positive relationship between study time and the likelihood of passing.
«Note: Correlation indicates association and does not necessarily mean that one variable causes another.

⚙️ Feature Engineering
Two additional features were created.
Study Attendance Score
This feature combines study time and attendance:
clean_df["study_attendance_score"] = (
    clean_df["study_hours"] *
    clean_df["attendance"] / 100
)

Assignment Efficiency
This feature represents assignments completed relative to study hours:
clean_df["assignment_efficiency"] = (
    clean_df["assignments_completed"] /
    (clean_df["study_hours"] + 1)
)
The "+1" prevents division by zero.

🤖 Machine Learning Model
Logistic Regression
Logistic Regression was selected because this is a binary classification problem.

The model predicts:
0 → Fail
1 → Pass

The data was split into:
- 80% training data
- 20% testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
📏 Feature Scaling
Because the features have different numerical ranges, "StandardScaler" was used.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
The scaler was fitted only on the training data and then reused for the testing and future prediction data.

🧪 Model Training
The Logistic Regression model was trained using:
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

Predictions were generated using:
y_pred = model.predict(X_test_scaled)

📈 Model Evaluation
The model can be evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix


Example:
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))

💾 Saving the Model

The trained model, scaler, and feature order can be saved using "joblib".

import joblib

joblib.dump(model, "student_pass_model.pkl")
joblib.dump(scaler, "student_scaler.pkl")
joblib.dump(list(X.columns), "student_features.pkl")

The saved files are:
student_pass_model.pkl
student_scaler.pkl
student_features.pkl

These files allow the model to be reused without retraining it.


📥 Loading the Saved Model
The saved model can later be loaded using:
import joblib
model = joblib.load("student_pass_model.pkl")
scaler = joblib.load("student_scaler.pkl")
feature_names = joblib.load("student_features.pkl")
The same preprocessing steps must be applied to new data before making predictions.

🛠️ Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook



📁 Project Structure
A recommended GitHub repository structure is:
student-pass-fail-prediction/
│
├── data/
│   └── 01_student_pass_fail.csv
│
├── notebooks/
│   └── student_pass_fail_prediction.ipynb
│
├── models/
│   ├── student_pass_model.pkl
│   ├── student_scaler.pkl
│   └── student_features.pkl
│
├── src/
│   └── train_model.py
│
├── README.md
├── requirements.txt
└── .gitignore




📦 Installation
Clone the repository:
git clone https://github.com/your-username/student-pass-fail-prediction.git

Navigate into the project:
cd student-pass-fail-prediction

Install the required libraries:
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter

Or install from "requirements.txt":
pip install -r requirements.txt

▶️ How to Run
Start Jupyter Notebook:
jupyter notebook

Open:
notebooks/student_pass_fail_prediction.ipynb
Run the notebook cells from top to bottom.

The workflow will:
1. Load the dataset
2. Inspect the data
3. Identify data-quality issues
4. Clean the dataset
5. Perform exploratory analysis
6. Create new features
7. Split the data
8. Scale the features
9. Train the Logistic Regression model
10. Evaluate the model
11. Predict new student outcomes
12. Save the trained model

📌 Key Findings
The analysis produced several useful observations:
- Students who passed generally studied more hours.
- Students who passed generally had higher attendance.
- Study hours had the strongest simple correlation with passing.
- Data cleaning was important because the original dataset contained duplicates, missing values, and invalid observations.
- Feature engineering provided additional variables for the machine learning model.
- Logistic Regression can be used to classify students into Pass or Fail categories.

🚀 Future Improvements
This project can be extended by:
- Comparing Logistic Regression with Decision Tree, Random Forest, and other classifiers
- Performing cross-validation
- Hyperparameter tuning
- Handling class imbalance if it becomes significant
- Adding more student-related features
- Building a simple web application using Streamlit
- Creating an API for predictions
- Deploying the model to a cloud platform
- Tracking model performance on new data

🎯 Learning Outcomes
Through this project, I learned how to:
- Inspect a messy numerical dataset
- Identify data-quality problems
- Handle missing values
- Remove duplicate records
- Detect invalid values
- Visualize numerical data
- Analyze relationships between variables
- Create new features
- Prepare data for machine learning
- Build a Logistic Regression classifier
- Evaluate a classification model
- Make predictions using new data
- Save and reload a trained machine learning model

🙏 Acknowledgement
Special thanks to Learn Depth for providing the opportunity to learn, practice, and apply Data Science and Machine Learning concepts through hands-on projects.

This project is part of my continued learning journey in Data Science, Machine Learning, Python, and Artificial Intelligence.

📄 License
This project is intended for educational and learning purposes.

👤 Author
Odongo Peter
If you found this project useful or have suggestions for improvement, feel free to connect with me on LinkedIn or explore my other GitHub projects.
