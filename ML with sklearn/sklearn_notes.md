# Scikit-Learn (sklearn) & Machine Learning Notes

---

## Table of Contents
1. [Introduction to Scikit-Learn](#1-introduction-to-scikit-learn)
2. [Input (X) and Output (y) Concept](#2-input-x-and-output-y-concept)
3. [Machine Learning Execution Workflow](#3-machine-learning-execution-workflow)
4. [Data Preprocessing Pipeline](#4-data-preprocessing-pipeline)
5. [Handling Missing Data](#5-handling-missing-data)
6. [Encoding Categorical Values](#6-encoding-categorical-values)
   - [Label Encoding](#1-label-encoding)
   - [One Hot Encoding](#2-one-hot-encoding)
7. [Feature Scaling](#7-feature-scaling)
   - [StandardScaler](#1-standardscaler)
   - [MinMaxScaler](#2-minmaxscaler)
8. [Train-Test Data Splitting](#8-train-test-data-splitting)
9. [Supervised Machine Learning Overview](#9-supervised-machine-learning-overview)
10. [Model Training Paradigm (`fit()` and `predict()`)](#10-model-training-paradigm-fit-and-predict)
11. [Linear Regression](#11-linear-regression)
12. [Classification Algorithms](#12-classification-algorithms)
    - [Logistic Regression](#1-logistic-regression)
    - [K-Nearest Neighbors (KNN)](#2-k-nearest-neighbors-knn)
    - [Decision Tree Classifier](#3-decision-tree-classifier)
13. [Model Evaluation Metrics](#13-model-evaluation-metrics)
    - [Classification Metrics](#1-classification-metrics)
    - [Confusion Matrix](#2-confusion-matrix)
    - [Regression Metrics (MAE, MSE, RMSE)](#3-regression-metrics-mae-mse-rmse)
14. [Unsupervised Machine Learning & Clustering](#14-unsupervised-machine-learning--clustering)
    - [Unsupervised ML Overview](#unsupervised-ml-overview)
    - [Mathematical Foundations](#mathematical-foundations)
    - [K-Means Clustering & 5-Step Process](#k-means-clustering--5-step-process)
    - [Elbow Method & Inertia](#elbow-method--inertia)
    - [Scikit-Learn K-Means Implementation](#scikit-learn-k-means-implementation)
15. [Principal Component Analysis (PCA)](#15-principal-component-analysis-pca)
    - [3 Problems of High-Dimensional Data](#3-problems-of-high-dimensional-data)
    - [Dimensionality Reduction](#dimensionality-reduction)
    - [Scikit-Learn PCA Implementation](#scikit-learn-pca-implementation)

---

## 1. Introduction to Scikit-Learn

**Scikit-Learn (`sklearn`)** is a Python library that contains all the readymade algorithms that are useful to make ML models easier.

---

## 2. Input (X) and Output (y) Concept

In Machine Learning datasets, we structure data into inputs and outputs:

* **Input ($X$):** Can be data that contains many rows and columns (comparatively larger than the output).
* **Output ($y$):** Contains the output data (we would always try to predict smaller data than the one given as an input).

```
                      ┌──────────────────────────────────────────┐
                      │                 Dataset                  │
                      └────────────────────┬─────────────────────┘
                                           │
            ┌──────────────────────────────┴──────────────────────────────┐
            ▼                                                             ▼
   Input Features (X)                                            Output Target (y)
   - Contains many rows & columns                                - Target output data
   - Larger size compared to y                                   - Smaller data to predict
```

---

## 3. Machine Learning Execution Workflow

```mermaid
flowchart LR
    Input["Input Data (X)"] --> Model["Model Training"]
    Model --> Testing["Testing (X_test)"]
    Testing --> Output["Output Evaluation"]
    Output --> Prediction["Final Prediction (y_pred)"]
```

---

## 4. Data Preprocessing Pipeline

Data preprocessing cleans raw data through a 5-step process before model training:

```mermaid
flowchart TD
    Step1["1. Handling Missing Data"] --> Step2["2. Encoding Categorical Values"]
    Step2 --> Step3["3. Feature Scaling"]
    Step3 --> Step4["4. Split Data"]
    Step4 --> Prepared["Prepared Data"]
```

### Overview of Preprocessing Steps:
1. **Handling missing data:** Removing NaN values, missing values, etc.
2. **Encoding categorical values:** Converting text into numbers.
3. **Feature scaling:** Scaling the data into a specific range to avoid some issues (generally from 0 to 1).
4. **Split data:** Splitting data into train and test data (`X_train`, `X_test`, `y_train`, `y_test`).

---

## 5. Handling Missing Data

Removing NaN values, missing values, etc., to prepare data for training.

### Major Functions Used:
* `dropna()`: Remove rows or columns with missing values.
* `fillna()`: Fill missing values with a certain value.
* `isnull().sum()`: Number of missing values in a certain row or column.

> **Important Rule:** Always try to fill the data rather than dropping the rows. Majorly use **Mean** while dealing with numerical data and **Mode** while dealing with categorical data.

---

## 6. Encoding Categorical Values

The ML models can process only numerical values, so we have to convert the unique text values into numerical data.

There are two main types of encoding: **Label Encoding** and **One-Hot Encoding**.

### 1. Label Encoding
Replaces the category values with unique numbers from $0$ to $n-1$ (where $n$ is the number of unique values). For example, if we have two categories (e.g. Male and Female), it gives `0` and `1` as unique values.

```python
from sklearn.preprocessing import LabelEncoder
import pandas as pd

df = pd.read_csv(data)
df_label = df.copy()

le = LabelEncoder()
# Creates a new column and fills with 0 and 1 (giving each category a unique value)
df_label['Gender'] = le.fit_transform(df_label['Gender'])

# Always pass double brackets [['Gender', 'Name']], otherwise pandas assumes it as a Series data
print(df_label[['Gender', 'Name']])
```

---

### 2. One-Hot Encoding
Creates a new column for each unique value and fills with `1` or `0` (for the value which is true for a certain row it gets filled with `1` else `0`).

```python
import pandas as pd

# Create dummy data
data = {'Color': ['Red', 'Blue', 'Green', 'Blue']}
df = pd.DataFrame(data)

# Perform one-hot encoding (creates cols for each unique value)
encoded_df = pd.get_dummies(df, columns=['Color'], dtype=int)

print('\n One -hot encoded data')
print(encoded_df)
```

---

## 7. Feature Scaling

Scaling the data into a specific range to avoid some issues.

### 1. StandardScaler
Brings mean = 0 and standard deviation = 1 (i.e., in between -1 and 1).

$$\text{Scaled Output} = \frac{X_{\text{actual}} - \text{Mean}}{\text{Standard Deviation}}$$

```python
from sklearn.preprocessing import StandardScaler

scalar = StandardScaler()  # mean = 0 and standard deviation = 1
X_scaled = scalar.fit_transform(X)  # fitting and transforming the data
```

---

### 2. MinMaxScaler
Scales feature values into the range between **0 and 1**.

$$\text{Scaled Output} = \frac{X_{\text{actual}} - X_{\min}}{X_{\max} - X_{\min}}$$

```python
from sklearn.preprocessing import MinMaxScaler

scalar = MinMaxScaler()  # in between 0 and 1
X_scaled = scalar.fit_transform(X)
```

---

## 8. Train-Test Data Splitting

Splitting the scaled data into training and testing parts to build and evaluate models.

```python
from sklearn.model_selection import train_test_split

# Used to split the data into train and test parts
# y is the column that we are targeting to get the output as
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# test_size: determines the test size of the data (randomly assigns data)
# random_state: used to fix the splitting process so that we get the same output every time we run the code

print('training data')
print(X_train)
print('training output')
print(y_train)
print('testing data')
print(X_test)
print('testing output')
print(y_test)  # prints all the test and train data
```

---

## 9. Supervised Machine Learning Overview

In Supervised ML, we collect labelled data, train the model, make predictions, evaluate performance, and refine the model:

```mermaid
flowchart LR
    Data["Collect Labelled Data"] --> Train["Train Model"]
    Train --> Predict["Make Predictions"]
    Predict --> Eval["Evaluate Performance"]
    Eval --> Refine["Refine Model"]
```

### Types of Supervised ML:

```mermaid
flowchart TD
    Supervised["Supervised ML"]
    Supervised --> Regression["Regression"]
    Supervised --> Classification["Classification"]

    Regression --> RegDesc["Predict numerical values"]
    Regression --> LinReg["Linear Regression"]

    Classification --> ClassDesc["Predict label or category"]
    Classification --> LogReg["Logistic Regression (0 or 1)"]
    Classification --> KNN["KNN (K-Nearest Neighbors)"]
    Classification --> DT["Decision Tree Classifier"]
```

* **Regression:** Model will learn to predict numerical values.
  * **Linear Regression:** Predict values (numbers) by drawing a straight line in between two points.
* **Classification:** Used to predict the label or category.
  * **Logistic Regression:** Gives output either 0 or 1.
  * **KNN (K-Nearest Neighbors):** Gives output on the basis of neighbor data points.
  * **Decision Tree Classifier:** Works as a flowchart (like if/else - yes/no).

---

## 10. Model Training Paradigm (`fit()` and `predict()`)

* **`.fit()`:** Train the model based on the data.
* **`.predict()`:** Predict the output based on the trained model.

---

## 11. Linear Regression

Clean and mathematical prediction of the output based on patterns found by drawing a line.

> **Key Context & Tips:**
> * `# it's not about the line it's about the story (have some human context on it)`
> * `# do not try for training all the data (can try for small data)`
> * `# accuracy is not always a goal (dont always go for accuracy)`

### Syntax:
```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X, y)  # train the model using fit() function
model.predict([[value]])
```

---

## 12. Classification Algorithms

Predicting labels/categories.

### 1. Logistic Regression
Predicts True or False (if it has two labels only) - predicts `0` or `1`.

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
model.fit(X, y)
result = model.predict([[value]])[0]
```

---

### 2. K-Nearest Neighbors (KNN)
Predicts the values based on the nearest points of the input value.

#### How it works:
```mermaid
flowchart TD
    KVal["1. Pass K value (how many nearest neighbours to choose)"] --> Dist["2. Fetch closest points to input points"]
    Dist --> Votes["3. Count which category (class) has more votes"]
    Votes --> Pred["4. Predict output based on majority votes"]
```

> **Rules & Tips:**
> * Recommended to use **odd K values**.
> * Used for smaller data; takes a lot of time for large datasets.

```python
from sklearn.neighbors import KNeighborsClassifier

model = KNeighborsClassifier(n_neighbors=k)  # replace k with any odd number recommended according to dataset
model.fit(X_train, y_train)  # train the model
model.predict([[value]])
```

---

### 3. Decision Tree Classifier
Works like a flowchart (contains a tree of questions which lands us to an output).

```mermaid
flowchart TD
    Question1["Question 1 (If/Else)"] -->|Yes| Question2["Question 2"]
    Question1 -->|No| OutcomeA["Output A"]
    Question2 -->|Yes| OutcomeB["Output B"]
    Question2 -->|No| OutcomeC["Output C"]
```

```python
from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier()
model.fit(X, y)  # training
model.predict([[value]])  # predict final value
```

> **Rules & Tips:**
> * Works better if instructions are classified.
> * Don't overfit the data.

---

## 13. Model Evaluation Metrics

Evaluates the performance of models using `sklearn.metrics`.

---

### 1. Classification Metrics

* **Accuracy:** Correct prediction / Total prediction
  $$\text{Accuracy} = \frac{\text{Correct Predictions}}{\text{Total Predictions}}$$

* **Precision:** True Positive / (True Positive + False Positive) — *When it predicts positive, how often is it correct?*
  $$\text{Precision} = \frac{TP}{TP + FP}$$

* **Recall:** True Positive / (True Positive + False Negative) — *When the actual answer is positive, how often did it predict it as positive?*
  $$\text{Recall} = \frac{TP}{TP + FN}$$

* **F1 Score:** Controls the biased data when both precision and recall are given equal weight (mix of precision and recall).
  $$\text{F1 Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

```python
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

y_test = [0, 1, 0, 1, 1, 1, 0]
y_pred = [1, 0, 0, 1, 0, 1, 0]

# evaluation
print("accuracy :", accuracy_score(y_test, y_pred))
print("precision :", precision_score(y_test, y_pred))
print("recall :", recall_score(y_test, y_pred))
print("f1 score :", f1_score(y_test, y_pred))
```

---

### 2. Confusion Matrix

Compares actual values vs predicted values:

* **True Positive (TP):** Actually true and machine predicted positive.
* **True Negative (TN):** Actually negative and machine predicted negative.
* **False Positive (FP):** Actually negative but machine predicted positive.
* **False Negative (FN):** Actually positive but machine predicted negative.

```
                         Predicted Values
                       Column 0        Column 1
                    ┌──────────────┬──────────────┐
  Row 0 (Actual 0)  │ True Negative│False Positive│
                    │     (TN)     │     (FP)     │
                    ├──────────────┼──────────────┤
  Row 1 (Actual 1)  │False Negative│ True Positive│
                    │     (FN)     │     (TP)     │
                    └──────────────┴──────────────┘
```

```python
from sklearn.metrics import confusion_matrix

y_test = [0, 1, 0, 1, 1, 1, 0]
y_pred = [1, 0, 0, 1, 0, 1, 0]

cm = confusion_matrix(y_test, y_pred)
print("confusion matrix")
print(cm)
```

**Output Matrix Structure:**
```text
[[2 1]
 [2 2]]

Row 0, Col 0 - True negative (2)
Row 0, Col 1 - False positive (1)
Row 1, Col 0 - False negative (2)
Row 1, Col 1 - True positive (2)
```

> **Note:** The False Negative and False Positive are relatively important in prediction evaluation.

---

### 3. Regression Metrics (MAE, MSE, RMSE)

* **Mean Absolute Error (MAE):** How far the model is predicting in comparison with actual value.
  $$\text{MAE} = |\text{actual value} - \text{predicted value}|$$
  $$\text{MAE} = \frac{\sum |\text{actual value} - \text{predicted value}|}{\text{total samples}}$$

* **Mean Squared Error (MSE):** Similar to MAE but it squares the difference.
  $$\text{MSE} = (\text{actual value} - \text{predicted value})^2$$
  $$\text{MSE} = \frac{\sum (\text{actual value} - \text{predicted value})^2}{\text{total samples}}$$

* **Root Mean Squared Error (RMSE):** Square root of MSE.
  $$\text{RMSE} = \sqrt{\text{MSE}}$$

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error

# real scores
real_scores = [1, 2, 3, 4, 5]
predicted_scores = [1, 3, 5, 7, 9]

# evaluating the mean absolute error
mae = mean_absolute_error(real_scores, predicted_scores)
print("MAE :", mae)

# mean squared error
mse = mean_squared_error(real_scores, predicted_scores)
print("MSE :", mse)

# root mean squared error
rmse = mse**0.5
print("RMSE :", rmse)
```

---

## 14. Unsupervised Machine Learning & Clustering

### Unsupervised ML Overview
When machine is given data without any labels, the machine itself understands the patterns and classifies the data into groups.

* **Cluster:** The group of similar data points.
* **Common Algorithm:** **KMEANS**. Clustering does not predict any values, it just groups similar data points.
* **MNC Application:** Majorly used in MNCs to find customer insights and unveil data insights.

---

### Mathematical Foundations

Foundational statistical and linear algebra concepts for data analysis & clustering:

1. **Central Tendency Measures:**
   * **Mean ($\mu$):** Average of data points $\mu = \frac{1}{N}\sum x_i$.
   * **Centroid:** Center point of a multi-dimensional cluster formed by mean feature coordinates.
2. **Measures of Data Point Separation:**
   * **Euclidean Distance:** Straight line distance between two points $d(p, q) = \sqrt{\sum (p_i - q_i)^2}$.
3. **Variance & Spread of Data:**
   * **Variance ($\sigma^2$):** Measure of spread $\sigma^2 = \frac{\sum (x_i - \mu)^2}{N}$.
   * **Standard Deviation ($\sigma$):** Square root of variance ($\sqrt{\sigma^2}$).
4. **Foundations of Data Manipulation:**
   * **Basic Linear Algebra:** Scalars, vectors, feature matrices, and matrix manipulation.

---

### K-Means Clustering & 5-Step Process

Used to group data into clusters based on the similarity of data points:
> Observe the data $\rightarrow$ Guess how many clusters are required $\rightarrow$ Group them

```mermaid
flowchart TD
    Step1["1. Tell machine how many groups (K) you want (randomly)"] --> Step2["2. Randomly assign cluster centers (3 random points)"]
    Step2 --> Step3["3. Calculate distance of all points to nearest center & assign to cluster"]
    Step3 --> Step4["4. Recalculate center of each cluster (moving center to mean/center point)"]
    Step4 --> Step5["5. Repeat process until centers don't change"]
```

---

### Elbow Method & Inertia

* **Inertia:** The amount the dots are spread out from the center. Calculated as the sum of squares of distances of points from their assigned cluster center.
  $$\text{Inertia} = \sum (\text{distance to center})^2$$
  *(Goal: We want minimum inertia)*
* **Elbow Point:** The point on the curve where it bends (plotting Number of Clusters vs Inertia).

---

### Scikit-Learn K-Means Implementation

Customer spending segmentation using `KMeans` and `matplotlib`:

```python
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# sample data
data = {
    "Costumers": ['Gokul', 'Kavitha', 'Magesh', 'Vetri', 'Divya', 'Priya', 'Sanjay', 'Deepa', 'Karthik', 'Anitha'],
    "Age": [23, 24, 25, 26, 27, 28, 29, 30, 31, 32],
    "Spending": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
}

df = pd.DataFrame(data)
X = df[['Age', 'Spending']]

# random_state = to get the same output every time
# n_init = number of times we should try clustering
model = KMeans(n_clusters=3, random_state=42, n_init=10)
model.fit(X)

df['Group'] = model.fit_predict(X)

plt.figure(figsize=(6, 5))
for group in df['Group'].unique():
    cluster = df[df['Group'] == group]
    plt.scatter(cluster['Age'], cluster['Spending'], label=f'Group {group}')

plt.xlabel("Age")
plt.ylabel("Spending")
plt.title("Customer Spending (k-means)")
plt.legend()
plt.show()
```

---

## 15. Principal Component Analysis (PCA)

Helps in removing the less important columns and keeping the most important columns.

---

### 3 Problems of High-Dimensional Data

When working with high-dimensional data (datasets with many features/columns), three main problems arise:

```mermaid
flowchart TD
    HighDim["High-Dimensional Data (Many Columns)"]
    HighDim --> Prob1["1. Model Training Becomes Slower"]
    HighDim --> Prob2["2. Visualization Becomes Harder"]
    HighDim --> Prob3["3. Overfitting Risk Increases"]
```

* **Model training becomes slower:** Processing many features requires significantly more computational power and time.
* **Visualization becomes harder:** It is difficult to plot and visualize data beyond 2D or 3D.
* **Overfitting:** Too many features can cause the model to learn noise rather than signal.

---

### Dimensionality Reduction

To reduce these problems, we use **Dimensionality Reduction**.

> **Core Idea:** While performing dimensionality reduction, we try to keep the data intact without deleting the actual important information (like converting detailed data into a summary).

---

### Scikit-Learn PCA Implementation

Using `PCA` from `sklearn.decomposition` along with `StandardScaler` to reduce high-dimensional data into 2 principal components:

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler  # used to scale data, otherwise it is biased towards high values
from sklearn.decomposition import PCA

# Sample high-dimensional data
data = {
    'Age': [23, 24, 25, 26, 27, 28, 29, 30, 31, 32],
    'Income': [20000, 30000, 40000, 50000, 60000, 70000, 80000, 90000, 100000, 110000],
    'Spending': [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
    'Savings': [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000]
}

df = pd.DataFrame(data)

# Scaling data before PCA (essential to avoid bias towards large numerical scales)
scalar = StandardScaler()
scaled_data = scalar.fit_transform(df)

# Deduce high-component data into just 2 components / columns
pca = PCA(n_components=2)
pca_result = pca.fit_transform(scaled_data)  # applying PCA to the scaled data

pca_df = pd.DataFrame(data=pca_result, columns=['PCA_1', 'PCA_2'])

# Calculate the amount of data/variance we should actually keep
explained_variance = pca.explained_variance_ratio_
print('Variance captured by each PCA component:')
print(np.round(explained_variance * 100, 2))

# Visualization
plt.figure(figsize=(5, 3))
plt.scatter(pca_df['PCA_1'], pca_df['PCA_2'], color='black')
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA")
plt.grid(True)
plt.show()
```

