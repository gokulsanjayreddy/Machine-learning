# Scikit-Learn (sklearn) & Data Preprocessing Notes

---

## Table of Contents
1. [Introduction to Scikit-Learn](#1-introduction-to-scikit-learn)
2. [Input (X) and Output (y) Concept](#2-input-x-and-output-y-concept)
3. [Machine Learning Execution Workflow](#3-machine-learning-execution-workflow)
4. [Data Preprocessing Pipeline](#4-data-preprocessing-pipeline)
5. [Handling Missing Data](#5-handling-missing-data)
6. [Encoding Categorical Values](#6-encoding-categorical-values)
   - [Label Encoding & Ordinal Encoding](#1-label-encoding--ordinal-encoding)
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
15. [Unsupervised Machine Learning & Clustering Overview](#15-unsupervised-machine-learning--clustering-overview)
    - [Unsupervised ML Overview](#unsupervised-ml-overview)
    - [Supervised vs. Unsupervised Machine Learning](#supervised-vs-unsupervised-machine-learning)
    - [Clustering & Clusters](#clustering--clusters)
16. [Mathematical Foundations for Data Analysis & Clustering](#16-mathematical-foundations-for-data-analysis--clustering)
    - [Central Tendency Measures (Mean & Centroid)](#1-central-tendency-measures-mean--centroid)
    - [Measures of Data Point Separation (Distance Metrics)](#2-measures-of-data-point-separation-distance-metrics)
    - [Variance & Spread of Data](#3-variance--spread-of-data)
    - [Foundations of Data Manipulation (Linear Algebra Basics)](#4-foundations-of-data-manipulation-linear-algebra-basics)
17. [K-Means Clustering Algorithm](#17-k-means-clustering-algorithm)
    - [Algorithm Workflow](#algorithm-workflow)
    - [Determining Optimal K (Elbow Method & Inertia)](#determining-optimal-k-elbow-method--inertia)
    - [Scikit-Learn Implementation (`KMeans`)](#scikit-learn-implementation-kmeans)

---

## 1. Introduction to Scikit-Learn

**Scikit-Learn (`sklearn`)** is one of the most popular and robust open-source Python libraries for Machine Learning. It provides simple, efficient, and readymade tools for data mining, data preprocessing, machine learning algorithm implementations, and model evaluation.

### Key Features of Scikit-Learn:
* **Built-in ML Algorithms:** Readymade implementations for Regression, Classification, Clustering, Dimensionality Reduction, etc.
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

* **Input ($X$):** Feature matrix containing independent variables ($m \times n$) used by the model to learn patterns.
* **Output ($y$):** Target variable vector ($m \times 1$) that the model attempts to predict.

> **Note:** The feature matrix ($X$) is higher-dimensional compared to the target output vector ($y$).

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
2. **Data Preprocessing:** Cleaning missing data, encoding categories, and scaling features.
3. **Data Splitting:** Partitioning into training ($X_{train}, y_{train}$) and testing ($X_{test}, y_{test}$) sets.
4. **Model Training:** Fitting the algorithm on training data.
5. **Testing & Evaluation:** Evaluating predictions ($y_{pred}$) against testing ground-truth ($y_{test}$).

---

## 4. Data Preprocessing Pipeline

Data preprocessing transforms raw, messy data into a clean, structured format digestible by ML estimators.

```mermaid
flowchart TD
    RawData["Raw Dataset"] --> Step1["1. Handling Missing Data"]
    Step1 --> Step2["2. Encoding Categorical Values"]
    Step2 --> Step3["3. Feature Scaling"]
    Step3 --> Step4["4. Splitting Data (Train/Test)"]
    Step4 --> CleanData["Prepared & Ready Dataset"]
```

---

## 5. Handling Missing Data

Real-world datasets often contain missing (`NaN` / `null`) entries which cause computational errors in machine learning estimators.

### Major Pandas / Sklearn Functions for Missing Data:

| Function | Description | Example Usage |
| :--- | :--- | :--- |
| `df.isnull().sum()` | Returns count of missing values per column | `df.isnull().sum()` |
| `df.dropna()` | Removes rows or columns containing missing values | `df.dropna(axis=0)` |
| `df.fillna()` | Fills missing values with a specified constant or metric | `df['Age'].fillna(df['Age'].mean())` |
| `SimpleImputer` | Sklearn class for single-variate missing value imputation | `SimpleImputer(strategy='mean')` |

### Best Practices:
* **Prefer Imputation over Dropping:** Dropping rows discards valuable training samples. Impute missing values whenever possible.
* **Numerical Data:** Impute using **Mean** or **Median** (median is preferred if outliers are present).
* **Categorical Data:** Impute using **Mode** (most frequently occurring category).

---

## 6. Encoding Categorical Values

Machine learning estimators process **only numerical values**. Categorical text features (e.g., `"Gender"`, `"Color"`, `"Country"`) must be mapped to numbers.

### 1. Label Encoding & Ordinal Encoding
Assigns an integer value from $0$ to $n-1$ to each distinct category.

* **Use Case:** Best suited for ordinal categorical data (where categories have inherent order, e.g., Low < Medium < High) or binary targets.
* **`LabelEncoder` vs `OrdinalEncoder`:** 
  * `LabelEncoder` is intended for encoding 1D target vectors ($y$).
  * `OrdinalEncoder` is intended for encoding 2D feature matrices ($X$).

```python
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Sample DataFrame
df = pd.DataFrame({
    'Name': ['Alice', 'Bob', 'Charlie', 'David'],
    'Gender': ['Female', 'Male', 'Female', 'Male']
})

df_label = df.copy()
le = LabelEncoder()
df_label['Gender'] = le.fit_transform(df_label['Gender'])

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
Creates a separate binary column ($0$ or $1$) for each unique category.

* **Use Case:** Best suited for nominal data (unranked categories, e.g., Colors, Cities).
* **Implementation Options:** `pd.get_dummies()` or `sklearn.preprocessing.OneHotEncoder(sparse_output=False)`.

```python
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

df = pd.DataFrame({'Color': ['Red', 'Blue', 'Green', 'Blue']})

# Option 1: Pandas get_dummies
encoded_df = pd.get_dummies(df, columns=['Color'], dtype=int)
print("Pandas get_dummies:\n", encoded_df)

# Option 2: Sklearn OneHotEncoder (Recommended for ML pipelines)
ohe = OneHotEncoder(sparse_output=False)
ohe_data = ohe.fit_transform(df[['Color']])
ohe_df = pd.DataFrame(ohe_data, columns=ohe.get_feature_names_out(['Color']))
print("\nSklearn OneHotEncoder:\n", ohe_df)
```

---

### Comparison: Label Encoding vs. One-Hot Encoding

| Feature | Label Encoding | One-Hot Encoding |
| :--- | :--- | :--- |
| **Output Format** | Single column with integer values ($0, 1, 2, \dots$) | Multiple binary columns ($0$ or $1$) |
| **Category Type** | Ordinal data (ranked) or Binary target | Nominal data (unranked categories) |
| **Dimensionality** | Preserves original column count | Increases dataset column count |
| **Risk** | Models may assume artificial hierarchy ($2 > 1 > 0$) | Dummy variable trap / High dimensionality |

---

## 7. Feature Scaling

Feature scaling transforms numerical features to a uniform scale, preventing features with large dynamic ranges (e.g., Salary) from dominating smaller features (e.g., Age).

### Common Feature Scaling Techniques:

1. **Min-Max Normalization (`MinMaxScaler`):**
   * Scales data into a fixed range, typically **$[0, 1]$**.
   * Formula: $X_{scaled} = \frac{X - X_{min}}{X_{max} - X_{min}}$

2. **Standardization (`StandardScaler`):**
   * Rescales features to mean $\mu = 0$ and standard deviation $\sigma = 1$.
   * Formula: $Z = \frac{X - \mu}{\sigma}$

```python
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

df = pd.DataFrame({'Age': [25, 45, 35, 50], 'Salary': [50000, 90000, 62000, 110000]})

scaler_minmax = MinMaxScaler()
df_scaled = pd.DataFrame(scaler_minmax.fit_transform(df), columns=df.columns)
print("Min-Max Scaled Data:\n", df_scaled)
```

---

## 8. Train-Test Dataset Splitting

Dataset rows are randomly partitioned into training and testing sets to evaluate how well the trained model generalizes to unseen data.

```python
from sklearn.model_selection import train_test_split

# X: Feature matrix, y: Target vector
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

* **`test_size`:** Partition ratio (e.g., `0.2` = $20\%$ testing data, $80\%$ training data).
* **`random_state`:** Random seed for reproducible splits across execution runs.

---

## 9. Scikit-Learn Preprocessing Quick Reference

```python
# 1. Missing Value Imputation
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy='mean')
X_imputed = imputer.fit_transform(X)

# 2. Categorical Encoding
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
ohe = OneHotEncoder(sparse_output=False)
X_ohe = ohe.fit_transform(X_cat)

# 3. Feature Scaling
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_num)

# 4. Train-Test Split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
```

---

## 10. Supervised Machine Learning Overview

In **Supervised Machine Learning**, models are trained on labeled datasets containing both features ($X$) and targets ($y$) to learn a mapping function $f(X) = y$.

```mermaid
flowchart LR
    Data["1. Labeled Data (X, y)"] --> Train["2. Train Model (.fit)"]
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
    Class --> ClassAlgo1["Logistic Regression (Binary 0/1)"]
    Class --> ClassAlgo2["K-Nearest Neighbors (KNN)"]
    Class --> ClassAlgo3["Decision Tree Classifier"]
```

1. **Regression:** Predicts continuous numerical values (e.g., Linear Regression).
2. **Classification:** Predicts discrete class labels (e.g., Logistic Regression, KNN, Decision Trees).

---

## 11. Model Training Paradigm (`fit()` and `predict()`)

Scikit-Learn estimators follow a unified API architecture:

```
                      ┌─────────────────────────────────┐
                      │    scikit-learn Estimator API   │
                      └────────────────┬────────────────┘
                                       │
            ┌──────────────────────────┴──────────────────────────┐
            ▼                                                     ▼
     model.fit(X, y)                                     model.predict(X_new)
     - Training Phase                                    - Inference Phase
     - Learns parameters from data                       - Computes predictions (y_pred)
```

* **`.fit(X, y)`:** Fits the estimator using feature matrix $X$ and target labels $y$.
* **`.predict(X_new)`:** Computes output predictions for new feature data using learned parameters.

---

## 12. Linear Regression

**Linear Regression** models the relationship between feature matrix $X$ and continuous output target $y$ by fitting a line or hyperplane that minimizes prediction error.

### Mathematical Formula:
$$y = w X + b$$
Where $w$ represents slope/weights, $X$ input features, and $b$ intercept/bias.

```mermaid
graph LR
    Input["Input Feature X"] --> Line["Best-Fit Line (y = wX + b)"] --> Output["Continuous Numerical Prediction y"]
```

### Key Practices:
* **Domain Context:** Combine mathematical modeling with domain insight.
* **Data Verification:** Verify data cleaning on representative subsets before training on massive datasets.
* **Avoid Over-Optimization:** Balance accuracy with model simplicity and interpretability.

### Scikit-Learn Implementation:

```python
import numpy as np
from sklearn.linear_model import LinearRegression

X = np.array([[1], [2], [3], [4], [5]])
y = np.array([10, 20, 30, 40, 50])

model = LinearRegression()
model.fit(X, y)

predicted_value = model.predict([[6]])
print("Predicted value for X=6:", predicted_value[0]) # 60.0
```

---

## 13. Classification Algorithms

### 1. Logistic Regression
A **classification algorithm** used primarily for binary classification (`0` vs `1`).

#### Mechanism:
* Maps linear outputs into probabilities using the **Sigmoid function**:
  $$\sigma(z) = \frac{1}{1 + e^{-z}}$$
* Predicts class `1` if probability $\ge 0.5$, else class `0`.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

X = np.array([[1], [2], [3], [5], [6], [7]])
y = np.array([0, 0, 0, 1, 1, 1])

model = LogisticRegression()
model.fit(X, y)
print("Prediction (0 = Fail, 1 = Pass):", model.predict([[4]])[0])
```

---

### 2. K-Nearest Neighbors (KNN)
Predicts the category of a sample based on the majority label among its **$K$ nearest neighbors** in feature space.

```mermaid
flowchart TD
    NewPoint["New Input Sample"] --> Dist["1. Compute Distances to Training Points"]
    Dist --> KPoints["2. Find K Closest Neighbors"]
    KPoints --> Majority["3. Majority Voting"]
    Majority --> FinalPred["Final Predicted Class"]
```

* **Distance Calculation:** Computes distances using Euclidean distance (see [Distance Metrics](#2-measures-of-data-point-separation-distance-metrics)).
* **Choosing $K$:** Preferred odd values of $K$ prevent tie breaks. Small $K$ risks overfitting; large $K$ may oversmooth boundaries.

```python
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

X = np.array([[160, 55], [165, 60], [170, 65], [180, 80], [185, 85], [190, 90]])
y = np.array([0, 0, 0, 1, 1, 1])

knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X, y)
print("Predicted Class (0 = Medium, 1 = Large):", knn.predict([[175, 72]])[0])
```

---

### 3. Decision Tree Classifier
Breaks down datasets into smaller subsets by applying a tree of conditional (if-else) rules on feature attributes.

```mermaid
flowchart TD
    Root["Root Node: Feature X <= 5?"] -->|Yes| BranchA["Feature Y <= 10?"]
    Root -->|No| ClassB["Class B (Leaf)"]
    BranchA -->|Yes| ClassA["Class A (Leaf)"]
    BranchA -->|No| ClassB2["Class B (Leaf)"]
```

* **Best Practices:** Easily interpretable; use parameters like `max_depth` to prevent deep trees from overfitting noise.

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier

X = np.array([[22, 1], [25, 1], [47, 2], [52, 3], [46, 3], [56, 2]])
y = np.array([0, 0, 1, 1, 1, 1])

model = DecisionTreeClassifier(random_state=42)
model.fit(X, y)
print("Prediction (0 = No Buy, 1 = Buy):", model.predict([[30, 2]])[0])
```

---

## 14. Model Evaluation Metrics

Scikit-Learn provides evaluation functions in `sklearn.metrics` for assessing model generalizability.

---

### 1. Classification Metrics

* **Accuracy:** Fraction of correct predictions over total predictions.
  $$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

* **Precision:** Ratio of true positive predictions to total predicted positives.
  $$\text{Precision} = \frac{TP}{TP + FP}$$

* **Recall (Sensitivity):** Ratio of true positive predictions to actual positive samples.
  $$\text{Recall} = \frac{TP}{TP + FN}$$

* **F1-Score:** Harmonic mean of Precision and Recall.
  $$\text{F1-Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

```python
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

y_test = [0, 1, 0, 1, 1, 1, 0]
y_pred = [1, 0, 0, 1, 0, 1, 0]

print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1 Score :", f1_score(y_test, y_pred))
```

---

### 2. Confusion Matrix

Tabular summary comparing actual ground-truth labels against predicted labels:

```
                        Predicted Class
                      Negative (0)    Positive (1)
         ┌───────────────────────────┬───────────────────────────┐
Actual   │ True Negative  (TN)       │ False Positive (FP)       │
Negative │ - Ground truth 0          │ - Ground truth 0          │
 (0)     │ - Machine predicted 0     │ - Machine predicted 1     │
         ├───────────────────────────┼───────────────────────────┤
Actual   │ False Negative (FN)       │ True Positive  (TP)       │
Positive │ - Ground truth 1          │ - Ground truth 1          │
 (1)     │ - Machine predicted 0     │ - Machine predicted 1     │
         └───────────────────────────┴───────────────────────────┘
```

```python
from sklearn.metrics import confusion_matrix

y_test = [0, 1, 0, 1, 1, 1, 0]
y_pred = [1, 0, 0, 1, 0, 1, 0]

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)
```

---

### 3. Regression Metrics

* **Mean Absolute Error (MAE):** Average absolute difference between actual and predicted values.
  $$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$

* **Mean Squared Error (MSE):** Average squared difference, penalizing larger errors.
  $$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

* **Root Mean Squared Error (RMSE):** Square root of MSE, returning error to original units.
  $$\text{RMSE} = \sqrt{\text{MSE}} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$

```python
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

# In scikit-learn 1.4+, root_mean_squared_error is directly available
try:
    from sklearn.metrics import root_mean_squared_error
except ImportError:
    # Fallback for older scikit-learn versions
    def root_mean_squared_error(y_true, y_pred):
        return mean_squared_error(y_true, y_pred) ** 0.5

real_scores = [1, 2, 3, 4, 5]
predicted_scores = [1, 3, 5, 7, 9]

print("MAE :", mean_absolute_error(real_scores, predicted_scores))
print("MSE :", mean_squared_error(real_scores, predicted_scores))
print("RMSE:", root_mean_squared_error(real_scores, predicted_scores))
```

---

## 15. Unsupervised Machine Learning & Clustering Overview

### Unsupervised ML Overview

In **Unsupervised Machine Learning**, algorithms analyze unlabeled input data ($X$) without target outputs ($y$) to discover natural groupings, hidden structures, or patterns.

```
                      ┌──────────────────────────────────────────┐
                      │     Unlabeled Feature Matrix (X)         │
                      └────────────────────┬─────────────────────┘
                                           │
                                           ▼
                      ┌──────────────────────────────────────────┐
                      │    Unsupervised Model (Clustering)       │
                      └────────────────────┬─────────────────────┘
                                           │
                                           ▼
                      ┌──────────────────────────────────────────┐
                      │    Discovered Groups / Clusters          │
                      └──────────────────────────────────────────┘
```

---

### Supervised vs. Unsupervised Machine Learning

| Feature | Supervised Learning | Unsupervised Learning |
| :--- | :--- | :--- |
| **Input Data** | Feature Matrix ($X$) AND Target Vector ($y$) | Feature Matrix ($X$) ONLY (Unlabeled) |
| **Primary Goal** | Predict target outputs for unseen data | Discover inherent patterns and natural groupings |
| **Feedback Loop** | Evaluated against ground-truth labels $y$ | No target labels; self-organizing structure |
| **Primary Tasks** | Classification, Regression | Clustering, Dimensionality Reduction |
| **Key Algorithms** | Linear/Logistic Reg., KNN, Decision Trees | K-Means, DBSCAN, PCA, Hierarchical Clustering |

---

### Clustering & Clusters

* **Cluster:** A collection of data points sharing geometric proximity or feature similarity.
* **Clustering:** The process of partitioning data into distinct groups so points in the same cluster are closely related while points in different clusters are distinct.

> **Key Rule:** Clustering does **not** predict target scalar outputs; it categorizes unlabeled data into cluster groups based on feature distance.

---

## 16. Mathematical Foundations for Data Analysis & Clustering

Before examining clustering algorithms like K-Means, it is essential to understand foundational mathematical concepts from statistics and linear algebra.

```mermaid
flowchart TD
    Math["Mathematical Foundations of Data Analysis"]
    Math --> CT["1. Central Tendency\n(Mean, Centroid)"]
    Math --> Dist["2. Point Separation\n(Euclidean Distance)"]
    Math --> Var["3. Variance & Spread\n(Variance, Std Dev)"]
    Math --> LA["4. Linear Algebra\n(Vectors, Matrices)"]
```

---

### 1. Central Tendency Measures (Mean & Centroid)

Central tendency summarizes data using a single representative central coordinate.

#### Mean ($\mu$):
The arithmetic average of a 1D scalar dataset.
$$\mu = \frac{1}{N} \sum_{i=1}^{N} x_i$$

#### Centroid ($\mathbf{c}$):
The center of mass for a multi-dimensional cluster of points $C_k$. Computed as the mean of each feature dimension across all points assigned to that cluster:
$$\mathbf{c}_k = \left( \frac{1}{|C_k|} \sum_{\mathbf{x} \in C_k} x_1, \, \frac{1}{|C_k|} \sum_{\mathbf{x} \in C_k} x_2, \, \dots, \, \frac{1}{|C_k|} \sum_{\mathbf{x} \in C_k} x_d \right)$$

```python
import numpy as np

points = np.array([[1, 2], [3, 4], [5, 6]])
centroid = np.mean(points, axis=0)
print("Centroid:", centroid) # Output: [3. 4.]
```

---

### 2. Measures of Data Point Separation (Distance Metrics)

Distance metrics quantify the geometric separation between two data points in multi-dimensional space.

#### Euclidean Distance:
Straight-line distance between two points $\mathbf{p} = (p_1, \dots, p_n)$ and $\mathbf{q} = (q_1, \dots, q_n)$:
$$d(\mathbf{p}, \mathbf{q}) = \sqrt{\sum_{i=1}^{n} (p_i - q_i)^2}$$

#### Comparison of Common Distance Metrics:

| Metric | Formula | Primary Application |
| :--- | :--- | :--- |
| **Euclidean Distance** | $d(\mathbf{p}, \mathbf{q}) = \sqrt{\sum (p_i - q_i)^2}$ | Continuous numeric features, K-Means, KNN |
| **Manhattan Distance** | $d(\mathbf{p}, \mathbf{q}) = \sum |p_i - q_i|$ | Grid-based paths, high-dimensional spaces |
| **Minkowski Distance** | $d(\mathbf{p}, \mathbf{q}) = \left(\sum |p_i - q_i|^p\right)^{1/p}$ | Generalized metric ($p=2 \Rightarrow$ Euclidean, $p=1 \Rightarrow$ Manhattan) |

```python
import numpy as np

p, q = np.array([1, 2]), np.array([4, 6])
euclidean_dist = np.linalg.norm(p - q)
print("Euclidean Distance:", euclidean_dist) # Output: 5.0
```

---

### 3. Variance & Spread of Data

Data spread quantifies dispersion around central tendency.

#### Variance ($\sigma^2$):
Average squared deviation of data points from mean $\mu$:
$$\sigma^2 = \frac{1}{N} \sum_{i=1}^{N} (x_i - \mu)^2$$

#### Standard Deviation ($\sigma$):
Square root of variance, expressing spread in original measurement units:
$$\sigma = \sqrt{\sigma^2} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (x_i - \mu)^2}$$

---

### 4. Foundations of Data Manipulation (Linear Algebra Basics)

Linear algebra supplies the core mathematical data structures used throughout machine learning.

#### Key Data Structures:
1. **Scalar:** A single real number ($c \in \mathbb{R}$).
2. **Vector:** A 1D array of numbers ($\mathbf{v} \in \mathbb{R}^n$), representing a single sample or feature column.
3. **Matrix:** A 2D array ($X \in \mathbb{R}^{m \times n}$) with $m$ rows (samples) and $n$ columns (features).

#### Essential Operations:
* **Matrix Transpose ($X^T$):** Swaps matrix rows and columns ($m \times n \to n \times m$).
* **Dot Product ($\mathbf{a} \cdot \mathbf{b}$):** Sum of products of corresponding vector components:
  $$\mathbf{a} \cdot \mathbf{b} = \sum_{i=1}^{n} a_i b_i = a_1 b_1 + a_2 b_2 + \dots + a_n b_n$$

```python
import numpy as np

X = np.array([[1, 2], [3, 4], [5, 6]])
a, b = np.array([1, 2, 3]), np.array([4, 5, 6])

print("Transposed Shape:", X.T.shape) # (2, 3)
print("Dot Product:", np.dot(a, b))      # 32
```

---

## 17. K-Means Clustering Algorithm

**K-Means Clustering** partitions $N$ data points into $K$ distinct, non-overlapping clusters where each sample belongs to the cluster with the nearest **centroid**.

```mermaid
flowchart TD
    Start["Input Data & Choose K"] --> Init["1. Randomly Initialize K Centroids"]
    Init --> Assign["2. Assign Points to Nearest Centroid (Euclidean Distance)"]
    Assign --> Update["3. Re-calculate Centroids (Mean of Cluster Points)"]
    Update --> Check{"4. Have Centroids Converged?\n(No position change)"}
    Check -->|No| Assign
    Check -->|Yes| Final["Final Clusters & Centroids Formed"]
```

### Step-by-Step Algorithm Workflow:
1. **Choose $K$:** Select the number of target clusters $K$.
2. **Initialize Centroids:** Select $K$ initial points in feature space as centroids ($\mathbf{c}_1, \dots, \mathbf{c}_K$).
3. **Assign Points:** Assign each sample $\mathbf{x}_i$ to its nearest centroid based on minimum Euclidean distance.
4. **Update Centroids:** Re-calculate centroid coordinates $\mathbf{c}_k$ as the mean of all points assigned to cluster $k$:
   $$\mathbf{c}_k = \frac{1}{|C_k|} \sum_{\mathbf{x}_i \in C_k} \mathbf{x}_i$$
5. **Convergence:** Repeat steps 3 and 4 until centroid positions stabilize.

---

### Determining Optimal K (Elbow Method & Inertia)

#### Inertia / Within-Cluster Sum of Squares (WCSS):
Inertia measures cluster compactness by calculating total squared distance between samples and their cluster centroid:
$$\text{WCSS} = \sum_{k=1}^{K} \sum_{\mathbf{x} \in C_k} \|\mathbf{x} - \mathbf{c}_k\|^2$$

* **Elbow Method:** Plots WCSS against values of $K$. The "elbow" point on the curve indicates optimal balance between compactness and cluster count.

---

### Scikit-Learn Implementation (`KMeans`)

Scikit-Learn provides `KMeans` in `sklearn.cluster`. Modern versions use `n_init='auto'` for optimal initialization runs.

```python
import numpy as np
from sklearn.cluster import KMeans

# Feature matrix: Customer Annual Income ($k) vs Spending Score (1-100)
X = np.array([
    [15, 39], [15, 81], [16, 6],  [16, 77], [17, 40],
    [54, 48], [55, 53], [60, 49], [62, 55], [63, 52],
    [85, 90], [87, 95], [88, 91], [89, 94], [90, 88]
])

# Initialize KMeans (n_init='auto' is standard in modern scikit-learn)
kmeans = KMeans(n_clusters=3, random_state=42, n_init='auto')

# Fit model and predict cluster assignments
cluster_labels = kmeans.fit_predict(X)

print("Cluster Assignments:", cluster_labels)
print("\nCluster Centroids:\n", kmeans.cluster_centers_)
print("\nModel Inertia (WCSS):", kmeans.inertia_)
```

**Output:**
```text
Cluster Assignments: [0 2 0 2 0 1 1 1 1 1 2 2 2 2 2]

Cluster Centroids:
 [[16.         28.33333333]
 [58.8        51.4       ]
 [69.16666667 86.83333333]]

Model Inertia (WCSS): 1421.3333333333335
```
