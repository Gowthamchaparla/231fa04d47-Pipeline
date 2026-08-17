# Skill Gap Analysis using Machine Learning

## 📌 Project Overview

This project analyzes the gap between **industry skill demand** and
**curriculum coverage**.

The project follows a pipeline-based approach:

``` text
Industry Job Advertisements
            +
Curriculum Evidence
            ↓
      Skill Extraction
            ↓
   Skill Standardization
            ↓
      Data Cleaning
            ↓
   Industry Demand Analysis
            ↓
  Curriculum Coverage Analysis
            ↓
       Feature Creation
            ↓
   Skill-Gap Classification
```

The main objective is to identify skills that are highly demanded by
industry but are not sufficiently covered by the curriculum.

------------------------------------------------------------------------

## 🎯 Objectives

-   Collect and organize industry job advertisement data.
-   Identify skills required by industry.
-   Standardize different names for the same skill.
-   Remove duplicate or inconsistent records.
-   Measure industry demand for each skill.
-   Measure curriculum coverage for each skill.
-   Create features for machine learning.
-   Classify skills into skill-gap categories.
-   Build a reusable machine learning pipeline.

------------------------------------------------------------------------

## 📂 Project Structure

``` text
Skill-Gap-Analysis/
│
├── data/
│   ├── Job_Advertisements.csv
│   ├── Curriculum_Evidence.csv
│   ├── Skill_Standardization.csv
│   └── Skill_Gap_Model_Dataset.csv
│
├── notebooks/
│   └── skill_gap_analysis.ipynb
│
├── src/
│   └── pipeline.py
│
├── models/
│   └── skill_gap_pipeline.pkl
│
├── README.md
└── requirements.txt
```

------------------------------------------------------------------------

## 📊 Dataset

The project uses two main sources of evidence:

### 1. Industry Job Advertisements

The job advertisement dataset contains information such as:

-   Job ID
-   Company
-   Job Title
-   Experience
-   Location
-   Skill
-   Required Level
-   Source

### 2. Curriculum Evidence

The curriculum dataset contains:

-   Skill
-   Course
-   Coverage Score
-   Coverage Percentage
-   Teaching Level
-   Evidence Type

### 3. Skill Standardization

This dataset maps different raw terms to a standard skill name.

For example:

``` text
Git
GitHub
Version Control
Source Code Management
        ↓
   Standard Skill
```

Standardization helps ensure that the same underlying skill is not
counted as several unrelated skills.

------------------------------------------------------------------------

## 🔄 Data Pipeline

The broader data pipeline is:

``` text
Collect Documents
       ↓
Validate Sources
       ↓
Extract Skills
       ↓
Standardize Skill Names
       ↓
Remove Duplicates
       ↓
Aggregate Industry Demand
       ↓
Calculate Curriculum Coverage
       ↓
Create Features
       ↓
Store Features
       ↓
Train Skill-Gap Model
```

------------------------------------------------------------------------

## 🤖 Machine Learning Pipeline

The machine learning pipeline performs preprocessing and classification:

``` text
Input Features
      ↓
Missing Value Handling
      ↓
Feature Scaling
      ↓
Logistic Regression
      ↓
Skill-Gap Prediction
```

The current implementation uses:

-   `SimpleImputer`
-   `StandardScaler`
-   `ColumnTransformer`
-   `Pipeline`
-   `LogisticRegression`

------------------------------------------------------------------------

## 🧠 Skill-Gap Classification

The model classifies skills into:

``` text
High Gap
Moderate Gap
Low/No Gap
```

The project compares industry demand with curriculum coverage to
identify areas where additional curriculum attention may be useful.

------------------------------------------------------------------------

## 🛠️ Technologies Used

-   Python
-   Pandas
-   NumPy
-   Scikit-learn
-   Joblib
-   Jupyter Notebook / Google Colab

------------------------------------------------------------------------

## ⚙️ Installation

Clone the repository:

``` bash
git clone https://github.com/YOUR-USERNAME/skill-gap-analysis.git
cd skill-gap-analysis
```

Install the required libraries:

``` bash
pip install -r requirements.txt
```

------------------------------------------------------------------------

## 📦 Requirements

Create a `requirements.txt` file containing:

``` text
pandas
numpy
scikit-learn
openpyxl
joblib
jupyter
```

------------------------------------------------------------------------

## ▶️ How to Run

### Step 1: Load the Dataset

``` python
import pandas as pd

df = pd.read_csv("data/Skill_Gap_Model_Dataset.csv")

print(df.head())
print(df.info())
```

### Step 2: Select Features

``` python
X = df[
    [
        "Coverage_Score",
        "Industry_Demand_Count",
        "Total_Job_Ads",
        "Demand_Rate",
        "Demand_Score",
        "Skill_Gap_Score"
    ]
]

y = df["Skill_Gap"]
```

### Step 3: Split the Dataset

``` python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
```

### Step 4: Create the Preprocessing Pipeline

``` python
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

numerical_pipeline = Pipeline(
    steps=[
        ("missing_values", SimpleImputer(strategy="median")),
        ("scaling", StandardScaler())
    ]
)
```

### Step 5: Create the Complete ML Pipeline

``` python
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression

features = [
    "Coverage_Score",
    "Industry_Demand_Count",
    "Total_Job_Ads",
    "Demand_Rate",
    "Demand_Score",
    "Skill_Gap_Score"
]

preprocessor = ColumnTransformer(
    transformers=[
        ("numerical", numerical_pipeline, features)
    ]
)

model_pipeline = Pipeline(
    steps=[
        ("preprocessing", preprocessor),
        ("model", LogisticRegression(max_iter=1000))
    ]
)
```

### Step 6: Train

``` python
model_pipeline.fit(X_train, y_train)
```

### Step 7: Predict

``` python
predictions = model_pipeline.predict(X_test)

print(predictions[:10])
```

### Step 8: Evaluate

``` python
from sklearn.metrics import accuracy_score, classification_report

accuracy = accuracy_score(
    y_test,
    predictions
)

print("Accuracy:", accuracy)
print("Accuracy Percentage:", accuracy * 100)

print(
    classification_report(
        y_test,
        predictions
    )
)
```

### Step 9: Save the Pipeline

``` python
import joblib

joblib.dump(
    model_pipeline,
    "models/skill_gap_pipeline.pkl"
)
```

### Step 10: Load the Pipeline

``` python
loaded_pipeline = joblib.load(
    "models/skill_gap_pipeline.pkl"
)
```

The saved pipeline contains both the preprocessing steps and the machine
learning model.

------------------------------------------------------------------------

## 📈 Example Prediction

A new skill can be evaluated using the same pipeline:

``` python
new_skill = pd.DataFrame(
    {
        "Coverage_Score": [0.30],
        "Industry_Demand_Count": [40],
        "Total_Job_Ads": [100],
        "Demand_Rate": [0.40],
        "Demand_Score": [0.80],
        "Skill_Gap_Score": [0.50]
    }
)

prediction = loaded_pipeline.predict(new_skill)

print("Predicted Skill Gap:", prediction[0])
```

Possible output:

``` text
Predicted Skill Gap: High Gap
```

------------------------------------------------------------------------

## 🔍 Example Skill Standardization

Different terms can represent the same skill.

``` text
Raw Terms
   ↓
Git
GitHub
Version Control
Source Code Management
   ↓
Standardized Skills
```

Standardization makes industry demand calculations more consistent.

------------------------------------------------------------------------

## 🌟 Benefits of the Pipeline

The pipeline approach provides:

-   Repeatability
-   Consistency
-   Automation
-   Fewer manual errors
-   Easier debugging
-   Reproducibility
-   Consistent preprocessing during training and prediction
-   Easier deployment

------------------------------------------------------------------------

## 📌 Project Workflow

``` text
                    SKILL GAP ANALYSIS

        ┌─────────────────────────────┐
        │   Industry Job Advertisements│
        └──────────────┬──────────────┘
                       │
                       ↓
                Extract Skills
                       │
                       ↓
             Standardize Skills
                       │
                       ↓
                Clean Data
                       │
                       ↓
              Industry Demand
                       │
                       │
                       ├──────────────┐
                       │              │
                       ↓              ↓
              Demand Features   Curriculum
                                      Coverage
                                       │
                       ┌───────────────┘
                       ↓
                Feature Creation
                       ↓
                ML Preprocessing
                       ↓
              Logistic Regression
                       ↓
             Skill-Gap Prediction
                       ↓
        ┌──────────────┬──────────────┐
        ↓              ↓              ↓
    High Gap     Moderate Gap    Low/No Gap
```

------------------------------------------------------------------------

## ⚠️ Dataset Note

The included dataset is a **synthetic educational dataset** created for
demonstrating the pipeline and machine learning workflow. It should not
be interpreted as a statistically representative sample of the real job
market or as evidence of actual industry demand.

For a production or research-grade study, the same pipeline can be
applied to verified real-world job advertisements and documented
curriculum evidence.

------------------------------------------------------------------------

## 🚀 Future Improvements

Possible future extensions include:

-   Use larger real-world job advertisement datasets.
-   Apply NLP for automatic skill extraction.
-   Improve skill synonym standardization.
-   Compare multiple classification algorithms.
-   Add cross-validation and hyperparameter tuning.
-   Track industry demand over time.
-   Add visual dashboards.
-   Integrate MLflow for experiment tracking.
-   Deploy the trained model as an API.

------------------------------------------------------------------------

## 👨‍💻 Author

**Gowtham Chaparla**

### Project

**Skill Gap Analysis Using Industry Demand and Curriculum Coverage**

------------------------------------------------------------------------

## 📄 License

This project is intended for educational and academic purposes.
