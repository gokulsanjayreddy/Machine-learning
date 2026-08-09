# Scikit-Learn (sklearn) & Data Preprocessing Notes

---

## Table of Contents
1. [Introduction to Scikit-Learn](#1-introduction-to-scikit-learn)
2. [Input ($X$) and Output ($y$) Concept](#2-input-x-and-output-y-concept)
3. [Machine Learning Execution Workflow](#3-machine-learning-execution-workflow)
4. [Data Preprocessing Pipeline](#4-data-preprocessing-pipeline)
5. [Handling Missing Data](#5-handling-missing-data)
6. [Encoding Categorical Values](#6-encoding-categorical-values)
   - [Label Encoding](#1-label-encoding)
   - [One-Hot Encoding](#2-one-hot-encoding)
   - [Comparison: Label vs. One-Hot Encoding](#comparison-label-encoding-vs-one-hot-encoding)
7. [Feature Scaling](#7-feature-scaling)
8. [Train-Test Dataset Splitting](#8-train-test-dataset-splitting)
9. [Scikit-Learn Preprocessing Quick Reference](#9-scikit-learn-preprocessing-quick-reference)

---

## 1. Introduction to Scikit-Learn

**Scikit-Learn (`sklearn`)** is one of the most popular and robust open-source Python libraries for Machine Learning. It provides simple, efficient, and readymade tools for data mining, data preprocessing, machine learning algorithm implementations, and model evaluation.

### Key Features of Scikit-Learn:
* **Built-in ML Algorithms:** Provides readymade implementations for Regression, Classification, Clustering, Dimensionality Reduction, etc.
* **Consistency:** Unified interface across all estimators (`fit()`, `transform()`, `predict()`).
* **Interoperability:** Seamlessly integrates with Python scientific stacks like NumPy, Pandas, and SciPy.

---

## 2. Input ($X$) and Output ($y$) Concept

In supervised machine learning, datasets are divided into **Features** and **Target Labels**:

```
                  ┌──────────────────────────────────────────┐
                  │                 Dataset                  │
                  └────────────────────┬─────────────────────┘
                                       │
            ┌──────────────────────────┴──────────────────────────┐
            ▼                                                     ▼
  Input Features (X)                                     Target Output (y)
  - Independent variables                                - Dependent variable
  - Multi-column DataFrame/Matrix                        - Single-column Series/Vector
  - e.g., Age, Income, Experience                        - e.g., Purchased (Yes/No), Salary
```

* **Input ($X$):** 
  * Represents the feature matrix containing independent variables/columns used by the model to learn patterns.
  * Generally formatted as a 2D matrix or DataFrame containing multiple rows and columns ($m \times n$).
* **Output ($y$):** 
  * Represents the target variable (dependent variable) that the model attempts to predict.
  * Formatted as a 1D vector or Series ($m \times 1$).

> **Note:** The input matrix ($X$) is comparatively larger than the target output ($y$) in terms of dimensionality.

---

## 3. Machine Learning Execution Workflow

```mermaid
flowchart LR
    Data["Raw Data"] --> Preprocess["Data Preprocessing"]
    Preprocess --> Split["Train/Test Split"]
    Split --> Train["Model Training (X_train, y_train)"]
    Train --> Test["Model Testing & Evaluation (X_test)"]
    Test --> Output["Prediction & Results (y_pred)"]
```

1. **Raw Data Acquisition:** Loading initial dataset (CSV, database, API).
2. **Data Preprocessing:** Cleaning, encoding, and scaling data.
3. **Data Splitting:** Partitioning into training ($X_{train}, y_{train}$) and testing ($X_{test}, y_{test}$) sets.
4. **Model Training:** Training the algorithm on training data.
5. **Testing & Evaluation:** Evaluating predictions against testing data ($y_{test}$).

---

## 4. Data Preprocessing Pipeline

Data preprocessing is a crucial foundational step in machine learning to transform raw, messy data into a clean, structured format digestible by ML algorithms.

```mermaid
flowchart TD
    RawData["Raw Dataset"] --> Step1["1. Handling Missing Data"]
    Step1 --> Step2["2. Encoding Categorical Values"]
    Step2 --> Step3["3. Feature Scaling"]
    Step3 --> Step4["4. Splitting Data (Train/Test)"]
    Step4 --> CleanData["Prepared & Ready Dataset"]
```

### Summary of Preprocessing Steps:
1. **Handling Missing Data:** Clean or impute missing (`NaN`, `null`) values.
2. **Encoding Categorical Values:** Convert text/string categories into numeric format.
3. **Feature Scaling:** Scale numeric values into a standardized range (typically $0$ to $1$).
4. **Data Splitting:** Divide into training set (for learning) and test set (for evaluation).

---

## 5. Handling Missing Data

Real-world datasets often contain missing, `NaN`, or empty entries. Unhandled missing values cause computational errors in machine learning estimators.

### Major Functions for Handling Missing Data (Pandas / Sklearn):

| Function | Description | Example Usage |
| :--- | :--- | :--- |
| `df.isnull().sum()` | Returns the count of missing values per row or column | `df.isnull().sum()` |
| `df.dropna()` | Removes rows or columns containing missing values | `df.dropna(axis=0)` |
| `df.fillna()` | Fills missing values with a specified constant or metric | `df['Age'].fillna(df['Age'].mean())` |

### Best Practices for Missing Data:
* **Prefer Imputation over Dropping:** Dropping rows removes valuable data samples and reduces training sample size. Always try to fill (impute) missing values whenever possible.
* **Numerical Data:** Impute using **Mean** or **Median** (median is preferred if outliers exist).
* **Categorical Data:** Impute using **Mode** (most frequently occurring value).

---

## 6. Encoding Categorical Values

Machine learning models are mathematical algorithms that process **only numerical values**. Categorical text features (e.g., `"Gender"`, `"Color"`, `"Country"`) must be converted into numerical representations.

There are two primary methods for categorical encoding:

### 1. Label Encoding
Assigns a unique integer value from $0$ to $n-1$ (where $n$ is the number of unique categories) to each distinct text category.

* **Use Case:** Best suited for ordinal categorical data (where categories have an inherent order, e.g., Low < Medium < High) or binary categories (Male/Female).
* **Implementation (`sklearn.preprocessing.LabelEncoder`):**

```python
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Sample DataFrame
data = {
    'Name': ['Alice', 'Bob', 'Charlie', 'David'],
    'Gender': ['Female', 'Male', 'Female', 'Male']
}
df = pd.DataFrame(data)

# Copy DataFrame
df_label = df.copy()

# Initialize LabelEncoder
le = LabelEncoder()

# Fit and transform the categorical column
df_label['Gender'] = le.fit_transform(df_label['Gender'])

# Output the encoded DataFrame
# Note: Always pass double brackets [['Gender', 'Name']] to select columns as a DataFrame instead of a Series
print(df_label[['Gender', 'Name']])
```

**Output:**
```text
   Gender     Name
0       0    Alice
1       1      Bob
2       0  Charlie
3       1    David
```

---

### 2. One-Hot Encoding
Creates a separate binary column ($0$ or $1$) for each unique category present in the column. For a given row, the column corresponding to its category gets assigned $1$, while all other generated columns get assigned $0$.

* **Use Case:** Best suited for nominal categorical data (where categories have no inherent order, e.g., Colors, Cities).
* **Implementation (`pd.get_dummies()`):**

```python
import pandas as pd

# Create sample dummy dataset
data = {'Color': ['Red', 'Blue', 'Green', 'Blue']}
df = pd.DataFrame(data)

# Perform One-Hot Encoding
encoded_df = pd.get_dummies(df, columns=['Color'], dtype=int)

print("One-Hot Encoded Data:")
print(encoded_df)
```

**Output:**
```text
One-Hot Encoded Data:
   Color_Blue  Color_Green  Color_Red
0           0            0          1
1           1            0          0
2           0            1          0
3           1            0          0
```

---

### Comparison: Label Encoding vs. One-Hot Encoding

| Feature | Label Encoding | One-Hot Encoding |
| :--- | :--- | :--- |
| **Output Format** | Single column with integer values ($0, 1, 2, \dots$) | Multiple binary columns ($0$ or $1$) |
| **Category Type** | Ordinal data (ranked) or Binary | Nominal data (unranked categories) |
| **Dimensionality** | Keeps original number of columns | Increases dataset column count |
| **Risk** | Models might interpret integer hierarchy ($2 > 1 > 0$) where none exists | Dummy variable trap / Curse of dimensionality if categories are large |

---

## 7. Feature Scaling

Feature scaling ensures that numerical features are transformed to a uniform scale. Features with large dynamic ranges (e.g., Income: $50,000 to $150,000) can dominate features with smaller dynamic ranges (e.g., Age: 18 to 65).

### Common Feature Scaling Techniques in `sklearn`:

1. **Min-Max Normalization (`MinMaxScaler`):**
   * Scales data into a fixed range, typically **$[0, 1]$**.
   * Formula: $X_{scaled} = \frac{X - X_{min}}{X_{max} - X_{min}}$

2. **Standardization (`StandardScaler`):**
   * Rescales features so they have a mean of $0$ ($\mu = 0$) and standard deviation of $1$ ($\sigma = 1$).
   * Formula: $Z = \frac{X - \mu}{\sigma}$

```python
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import pandas as pd

data = {'Age': [25, 45, 35, 50], 'Salary': [50000, 90000, 62000, 110000]}
df = pd.DataFrame(data)

# Min-Max Scaling
scaler_minmax = MinMaxScaler()
df_scaled = pd.DataFrame(scaler_minmax.fit_transform(df), columns=df.columns)
print("Min-Max Scaled Data:")
print(df_scaled)
```

---

## 8. Train-Test Dataset Splitting

Before training a machine learning model, dataset rows are randomly partitioned into training and testing sets to evaluate how well the trained model generalizes to unseen data.

```python
from sklearn.model_selection import train_test_split

# X: Feature matrix, y: Target vector
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

* **`train_size` / `test_size`:** Ratio of dataset split (commonly $80\%$ train, $20\%$ test).
* **`random_state`:** Sets a seed for repeatable and deterministic random splits across runs.

---

## 9. Scikit-Learn Preprocessing Quick Reference

```python
# 1. Label Encoder
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# 2. Imputer for missing values
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy='mean')
X_imputed = imputer.fit_transform(X)

# 3. Scaler
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Train-Test Split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

---
