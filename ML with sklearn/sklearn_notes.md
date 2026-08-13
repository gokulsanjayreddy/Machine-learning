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
10. [Supervised Machine Learning Overview](#10-supervised-machine-learning-overview)
11. [Model Training Paradigm (`fit()` and `predict()`)](#11-model-training-paradigm-fit-and-predict)
12. [Linear Regression](#12-linear-regression)
13. [Classification Algorithms](#13-classification-algorithms)
    - [Logistic Regression](#1-logistic-regression)
    - [K-Nearest Neighbors (KNN)](#2-k-nearest-neighbors-knn)
    - [Decision Tree Classifier](#3-decision-tree-classifier)
14. [Model Evaluation Metrics](#14-model-evaluation-metrics)
    - [Classification Metrics](#1-classification-metrics)
    - [Confusion Matrix](#2-confusion-matrix)
    - [Regression Metrics](#3-regression-metrics)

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

## 10. Supervised Machine Learning Overview

In **Supervised Machine Learning**, models are trained on datasets containing both input features ($X$) and target labels ($y$) to learn the mapping function $f(X) = y$.

```mermaid
flowchart LR
    Data["1. Collect Labeled Data (X, y)"] --> Train["2. Train Model (.fit)"]
    Train --> Predict["3. Make Predictions (.predict)"]
    Predict --> Eval["4. Evaluate Performance"]
    Eval --> Refine["5. Refine Model"]
```

### Main Supervised Tasks:

```mermaid
flowchart TD
    SML["Supervised Machine Learning"]
    SML --> Reg["Regression"]
    SML --> Class["Classification"]

    Reg --> RegDesc["Predicts Continuous Numerical Values\ne.g., House Prices, Stock Prices, Salary"]
    Class --> ClassDesc["Predicts Categorical Labels / Classes\ne.g., Spam vs Non-Spam, 0 vs 1"]

    Reg --> RegAlgo["Linear Regression"]
    Class --> ClassAlgo1["Logistic Regression (0 or 1)"]
    Class --> ClassAlgo2["KNN (K-Nearest Neighbors)"]
    Class --> ClassAlgo3["Decision Tree Classifier (Flowchart / If-Else)"]
```

1. **Regression:** Algorithms learn to predict **continuous numerical outputs**.
   * *Example:* Predicting salary based on years of experience, estimating house prices.
   * *Key Algorithm:* **Linear Regression**
2. **Classification:** Algorithms learn to assign data into **discrete categories or labels**.
   * *Example:* Email classification (Spam / Not Spam), medical diagnosis (Positive / Negative).
   * *Key Algorithms:* **Logistic Regression**, **K-Nearest Neighbors (KNN)**, **Decision Tree Classifier**.

---

## 11. Model Training Paradigm (`fit()` and `predict()`)

Scikit-Learn follows a unified, consistent API architecture across all estimators:

```
                      ┌─────────────────────────────────┐
                      │    scikit-learn Estimator API   │
                      └────────────────┬────────────────┘
                                       │
            ┌──────────────────────────┴──────────────────────────┐
            ▼                                                     ▼
     model.fit(X, y)                                     model.predict(X_new)
     - Training Phase                                    - Inference / Testing Phase
     - Algorithm learns patterns & parameters            - Computes output predictions (y_pred)
     - Inputs: Training Features & Target Labels          - Inputs: Unseen Input Features Matrix
```

* **`.fit(X, y)`:**
  * **Purpose:** Trains the estimator model using the input feature matrix ($X$) and target labels ($y$).
  * **Mechanism:** The algorithm analyzes data patterns to learn internal parameters (coefficients, weights, boundaries).
* **`.predict(X_new)`:**
  * **Purpose:** Generates predictions for new, unseen input data using the parameters learned during `.fit()`.
  * **Mechanism:** Applies the learned mathematical model $f(X)$ to compute output predictions.

---

## 12. Linear Regression

**Linear Regression** is a fundamental regression algorithm that models the relationship between independent input features ($X$) and a continuous numerical output ($y$) by fitting a straight line (or hyperplane) through data points to minimize output errors.

### Mathematical Formula:
$$y = w X + b$$
Where:
* $y$ = Target numerical value to predict
* $w$ = Slope / Weight (Coefficient)
* $X$ = Input Feature(s)
* $b$ = Intercept (Bias)

```mermaid
graph LR
    Input["Input Feature X"] --> Line["Best-Fit Line (y = wX + b)"] --> Output["Continuous Numerical Prediction y"]
```

### Key Insights & Best Practices:
* **"It's not just about drawing a line, it's about telling a story":** Incorporate domain context and real-world understanding alongside mathematical formulas.
* **Avoid training on huge uncleaned datasets upfront:** Start with representative, clean subsets to verify behavior.
* **Accuracy isn't the sole objective:** Do not blindly optimize for accuracy at the expense of model interpretability and overfitting.

### Scikit-Learn Implementation:

```python
import numpy as np
from sklearn.linear_model import LinearRegression

# Sample Feature Matrix (X) and Target Vector (y)
X = np.array([[1], [2], [3], [4], [5]])  # Input features (2D array)
y = np.array([10, 20, 30, 40, 50])        # Target values (1D array)

# Initialize Linear Regression model
model = LinearRegression()

# Train the model using fit()
model.fit(X, y)

# Predict output for a new input value using predict()
# Note: Always pass input as a 2D array [[value]]
predicted_value = model.predict([[6]])

print("Predicted value for X=6:", predicted_value[0])
```

**Output:**
```text
Predicted value for X=6: 60.0
```

---

## 13. Classification Algorithms

Classification is the task of predicting categorical labels or discrete output classes based on input features.

### 1. Logistic Regression
Despite containing "Regression" in its name, **Logistic Regression** is a fundamental **classification algorithm** used primarily for binary classification (predicting `0` vs `1`, `False` vs `True`).

#### How It Works:
* Maps linear outputs into probability values between $0$ and $1$ using the **Sigmoid function**:
  $$\sigma(z) = \frac{1}{1 + e^{-z}}$$
* Outputs class `1` if probability $\ge 0.5$, and class `0` otherwise.

#### Scikit-Learn Implementation:

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

# Sample dataset: Hours studied (X) vs Passed Exam (y: 0 = No, 1 = Yes)
X = np.array([[1], [2], [3], [5], [6], [7]])
y = np.array([0, 0, 0, 1, 1, 1])

# Initialize Logistic Regression model
model = LogisticRegression()

# Train the model
model.fit(X, y)

# Predict for a student who studied 4 hours
result = model.predict([[4]])[0]

print("Prediction (0 = Fail, 1 = Pass):", result)
```

---

### 2. K-Nearest Neighbors (KNN)
**K-Nearest Neighbors (KNN)** is an instance-based algorithm that predicts the target category of a new data point based on the majority label among its **$K$ nearest neighbor points** in feature space.

```mermaid
flowchart TD
    NewPoint["New Input Data Point"] --> Dist["1. Compute Distance to all Training Points (Euclidean Distance)"]
    Dist --> KPoints["2. Find 'K' Closest Neighbor Points"]
    KPoints --> Majority["3. Majority Voting among K Neighbors"]
    Majority --> FinalPred["Final Predicted Class / Label"]
```

#### Key Characteristics of KNN:
* **Distance Metric:** Calculates distance between points using Euclidean distance:
  $$d(p, q) = \sqrt{\sum_{i=1}^{n} (p_i - q_i)^2}$$
* **Choosing $K$:**
  * **Small $K$ (e.g., $K=1$):** Sensitive to noise and outliers (risk of overfitting).
  * **Large $K$:** Smoother boundaries, but may oversmoothen smaller classes.
* **Instance-Based:** Stores data points and computes nearest neighbors during prediction time.

#### Scikit-Learn Implementation (`KNeighborsClassifier`):

```python
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

# Sample Dataset (Features: Height, Weight; Target: 0 = Medium, 1 = Large)
X = np.array([
    [160, 55],
    [165, 60],
    [170, 65],
    [180, 80],
    [185, 85],
    [190, 90]
])
y = np.array([0, 0, 0, 1, 1, 1])

# Initialize KNN Classifier with K = 3
knn = KNeighborsClassifier(n_neighbors=3)

# Train model (stores reference dataset)
knn.fit(X, y)

# Predict category for a new sample [175 cm, 72 kg]
new_sample = [[175, 72]]
prediction = knn.predict(new_sample)[0]

print("Predicted Class (0 = Medium, 1 = Large):", prediction)
```

---

### 3. Decision Tree Classifier
A **Decision Tree Classifier** is a non-parametric supervised learning algorithm that works like a flowchart. It breaks down a dataset into smaller and smaller subsets by asking a sequence of conditional (if-else) questions about feature attributes, ultimately leading to a classification decision at the leaf nodes.

```mermaid
flowchart TD
    Root["Root Node: Is Feature X <= 5?"] -->|Yes| BranchA["Is Feature Y <= 10?"]
    Root -->|No| ClassB["Class B (Leaf Node)"]
    BranchA -->|Yes| ClassA["Class A (Leaf Node)"]
    BranchA -->|No| ClassB2["Class B (Leaf Node)"]
```

#### Key Characteristics & Best Practices:
* **Flowchart Architecture:** Easy to interpret and visualize decision boundaries.
* **Distinct Instruction/Classes:** Performs best when feature attributes have clear, logical separation between target classes.
* **Avoid Overfitting:** Deep trees with many branches can memorize noise in training data (overfitting). Techniques like limiting `max_depth` or minimum samples per split help preserve generalizability.

#### Scikit-Learn Implementation (`DecisionTreeClassifier`):

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier

# Sample dataset (Features: [Age, Income_Tier]; Target: 0 = No Buy, 1 = Buy)
X = np.array([
    [22, 1],
    [25, 1],
    [47, 2],
    [52, 3],
    [46, 3],
    [56, 2]
])
y = np.array([0, 0, 1, 1, 1, 1])

# Initialize Decision Tree Classifier
model = DecisionTreeClassifier(random_state=42)

# Train the model
model.fit(X, y)

# Predict for a new customer (Age=30, Income_Tier=2)
prediction = model.predict([[30, 2]])[0]

print("Prediction (0 = No Buy, 1 = Buy):", prediction)
```

---

## 14. Model Evaluation Metrics

Evaluating model performance is essential to understand how well a trained estimator generalizes to unseen test data. Scikit-Learn provides a comprehensive suite of metrics in the `sklearn.metrics` module for classification and regression tasks.

```mermaid
flowchart TD
    Metrics["Scikit-Learn Evaluation Metrics (sklearn.metrics)"]
    Metrics --> ClassMetrics["Classification Metrics"]
    Metrics --> RegMetrics["Regression Metrics"]

    ClassMetrics --> Accuracy["Accuracy Score"]
    ClassMetrics --> Precision["Precision Score"]
    ClassMetrics --> Recall["Recall Score"]
    ClassMetrics --> F1["F1 Score"]
    ClassMetrics --> CM["Confusion Matrix"]

    RegMetrics --> MAE["Mean Absolute Error (MAE)"]
    RegMetrics --> MSE["Mean Squared Error (MSE)"]
    RegMetrics --> RMSE["Root Mean Squared Error (RMSE)"]
```

---

### 1. Classification Metrics

Classification metrics measure how accurately a model categorizes data samples into discrete class labels.

#### Key Metrics & Mathematical Definitions:

1. **Accuracy:** Measures the fraction of total predictions that the model got correct.
   $$\text{Accuracy} = \frac{\text{Number of Correct Predictions}}{\text{Total Predictions}} = \frac{TP + TN}{TP + TN + FP + FN}$$

2. **Precision:** Measures the proportion of positive predictions that were actually correct. Answers the question: *When the model predicts positive, how often is it right?*
   $$\text{Precision} = \frac{TP}{TP + FP}$$

3. **Recall (Sensitivity):** Measures the proportion of actual positive samples that were correctly identified by the model. Answers the question: *Out of all real positive instances, how many did the model capture?*
   $$\text{Recall} = \frac{TP}{TP + FN}$$

4. **F1-Score:** The harmonic mean of Precision and Recall. It balances both metrics and provides a single score, especially useful when dealing with imbalanced class distributions.
   $$\text{F1-Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2 \cdot TP}{2 \cdot TP + FP + FN}$$

#### Scikit-Learn Implementation:

```python
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# True target labels (y_test) vs Model predictions (y_pred)
y_test = [0, 1, 0, 1, 1, 1, 0]
y_pred = [1, 0, 0, 1, 0, 1, 0]

# Calculate classification evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1 Score :", f1)
```

**Output:**
```text
Accuracy : 0.5714285714285714
Precision: 0.6666666666666666
Recall   : 0.5
F1 Score : 0.5714285714285715
```

---

### 2. Confusion Matrix

A **Confusion Matrix** is a structured tabular summary that visualizes the performance of a classification model by comparing actual ground-truth labels against predicted labels.

#### Components of a 2x2 Confusion Matrix:

```
                        Predicted Class
                      Negative (0)    Positive (1)
         ┌───────────────────────────┬───────────────────────────┐
Actual   │ True Negative  (TN)       │ False Positive (FP)       │
Negative │ - Actually False (0)      │ - Actually False (0)      │
 (0)     │ - Predicted False (0)     │ - Machine predicted (1)   │
         ├───────────────────────────┼───────────────────────────┤
Actual   │ False Negative (FN)       │ True Positive  (TP)       │
Positive │ - Actually True (1)       │ - Actually True (1)       │
 (1)     │ - Machine predicted (0)   │ - Predicted True (1)      │
         └───────────────────────────┴───────────────────────────┘
```

* **True Positive (TP):** Ground truth is positive ($1$), and model predicted positive ($1$).
* **True Negative (TN):** Ground truth is negative ($0$), and model predicted negative ($0$).
* **False Positive (FP - Type I Error):** Ground truth is negative ($0$), but model incorrectly predicted positive ($1$).
* **False Negative (FN - Type II Error):** Ground truth is positive ($1$), but model incorrectly predicted negative ($0$).

> **Real-World Impact:** False Positives and False Negatives carry different domain costs. For instance, in medical diagnosis, a **False Negative** (failing to detect a disease) can be far more critical than a False Positive (requesting a re-test).

#### Scikit-Learn Implementation:

```python
from sklearn.metrics import confusion_matrix

# Ground truth vs Predictions
y_test = [0, 1, 0, 1, 1, 1, 0]
y_pred = [1, 0, 0, 1, 0, 1, 0]

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")
print(cm)
```

**Output Matrix Interpretation:**
```text
[[2 1]
 [2 2]]
```
* **Row 0, Column 0 (TN):** `2` — True Negatives
* **Row 0, Column 1 (FP):** `1` — False Positives
* **Row 1, Column 0 (FN):** `2` — False Negatives
* **Row 1, Column 1 (TP):** `2` — True Positives

---

### 3. Regression Metrics

Regression metrics quantify the difference (error) between continuous predicted numerical values ($\hat{y}$) and actual continuous values ($y$).

#### Key Regression Metrics:

1. **Mean Absolute Error (MAE):** The average of absolute differences between actual values and predicted values. Measures error magnitude without considering direction.
   $$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$

2. **Mean Squared Error (MSE):** The average of squared differences between actual values and predicted values. By squaring errors, it heavily penalizes larger outliers/errors.
   $$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

3. **Root Mean Squared Error (RMSE):** The square root of MSE. Converts error metric units back to the original target variable scale for intuitive interpretation.
   $$\text{RMSE} = \sqrt{\text{MSE}} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$

#### Scikit-Learn Implementation:

```python
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Actual continuous values vs Model predicted values
real_scores = [1, 2, 3, 4, 5]
predicted_scores = [1, 3, 5, 7, 9]

# Evaluate Mean Absolute Error (MAE)
mae = mean_absolute_error(real_scores, predicted_scores)
print("MAE :", mae)

# Evaluate Mean Squared Error (MSE)
mse = mean_squared_error(real_scores, predicted_scores)
print("MSE :", mse)

# Evaluate Root Mean Squared Error (RMSE)
rmse = mse ** 0.5
print("RMSE:", rmse)
```

**Output:**
```text
MAE : 2.0
MSE : 6.0
RMSE: 2.449489742783178
```

---


