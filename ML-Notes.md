# Machine Learning Notes

---

## 1. Introduction to Machine Learning

### **What is Machine Learning?**
**Machine Learning (ML)** is a branch of Computer Science that utilizes statistics to identify trends, patterns, and relationships within data.

---
 
### **Evolution: Symbolic AI vs. Machine Learning**

```
┌─────────────────────────────────────────────────────────┐
│                      Symbolic AI                        │
│   Input Data  +  Handcrafted Rules  ->  Output Results   │
└─────────────────────────────────────────────────────────┘
┌─────────────────────────────────────────────────────────┐
│                   Machine Learning                      │
│   Input Data  +  Output Data        ->  Learned Logic   │
└─────────────────────────────────────────────────────────┘
```

* **Symbolic AI (1950s Era):**
  * Relied on vast sets of hardcoded rules and logic (`if-else` conditions) to predict outcomes.
  * **Limitation:** Fails when encountering new or complex problems because it is impossible to write manual rules for every real-world scenario.
* **Machine Learning:**
  * The machine automatically discovers the underlying logic and patterns by training on dataset samples related to the problem.

---

### **Machine Learning (ML) vs. Deep Learning (DL)**

| Feature | Machine Learning (ML) | Deep Learning (DL) |
| :--- | :--- | :--- |
| **Feature Extraction** | **Manual:** Humans must explicitly specify and engineer features. | **Automatic:** Neural networks automatically discover optimal features. |
| **Scaling with Data** | Performance plateaus after a certain data volume. | Performance continuously improves as neural layers & data increase. |
| **Complexity** | Suitable for simpler, tabular data. | Ideal for complex, high-dimensional data (vision, audio, NLP). |

> **Key Takeaway:** As the depth (number of neural layers) in Deep Learning increases, the model's predictive capability and efficiency continuously scale upward.

---

## 2. Types of Machine Learning (Based on Supervision)

```mermaid
flowchart TD
    ML["Types of Machine Learning"]
    ML --> Supervised["Supervised Learning"]
    ML --> Unsupervised["Unsupervised Learning"]
    ML --> SemiSupervised["Semi-Supervised Learning"]
    ML --> Reinforcement["Reinforcement Learning"]

    Supervised --> Reg["Regression (Numerical Output)"]
    Supervised --> Class["Classification (Categorical Output)"]

    Unsupervised --> Cluster["Clustering"]
    Unsupervised --> DimRed["Dimensionality Reduction"]
    Unsupervised --> Anomaly["Anomaly Detection"]
    Unsupervised --> Assoc["Association Rule Learning"]
```

---

### **1. Supervised Machine Learning**
* **Concept:** The model is trained using **both input data ($X$) and ground-truth output labels ($Y$)** to learn the mapping relationship $f(X) = Y$.
* **Subcategories:**
  1. **Regression:** Predicts **continuous numerical outputs** (e.g., predicting house prices, temperature, stock trends).
  2. **Classification:** Predicts **discrete categorical outputs** (e.g., email spam detection, disease diagnosis).

---

### **2. Unsupervised Machine Learning**
* **Concept:** The dataset contains **only input data without target labels**. The algorithm independently discovers hidden patterns, structures, and groupings within the data.
* **Key Techniques:**
  * **Clustering:** 
    * Groups similar data points into distinct clusters based on feature similarity when plotted.
    * New unseen data points are subsequently assigned to the nearest matching cluster.
  * **Dimensionality Reduction:** 
    * Reduces the number of input variables/columns (e.g., pixel matrices in images or redundant table features) into a lower-dimensional representation while preserving essential information.
  * **Anomaly Detection:** 
    * Identifies unique, rare, or outlier data points that significantly deviate from normal behavior, filtering them out of systems.
  * **Association Rule Learning:** 
    * Uncovers interesting associations and co-occurrence patterns between variables in large datasets (e.g., market basket analysis).

---

### **3. Semi-Supervised Machine Learning**
* **Concept:** Combines a small portion of **labeled data** with a large amount of **unlabeled data**.
* **Why Use It?** Manual data labeling is extremely time-consuming and expensive. Semi-supervised learning uses the small labeled set to guide learning, enabling the model to self-label the remaining data automatically.

---

### **4. Reinforcement Learning (RL)**
* **Concept:** The system is **not provided with static training datasets upfront**. Instead, an agent learns dynamically by taking actions within an environment and receiving rewards or penalties.
* **Example:** Self-driving cars, robotics, and game-playing AI (e.g., Chess, Go).

---

## 3. Model Deployment Strategies: Batch vs. Online ML

```mermaid
graph LR
    subgraph Batch ML
        B1[Full Dataset] --> B2[Train Locally] --> B3[Deploy Static Model]
    end
    subgraph Online ML
        O1[Streaming Data Chunks] --> O2[Deploy Model] --> O3[Continuous Real-Time Updates]
    end
```

### **Batch Machine Learning (Offline Learning)**
* **Workflow:** Trained on the **entire dataset all at once** in an offline environment (local machine / GPU cluster), tested, and deployed to a production server.
* **Key Characteristics:**
  * **Static Model:** Cannot learn incrementally from live user interactions.
  * **Retraining Requirement:** To incorporate new data, the entire model must be retrained from scratch on the expanded dataset and redeployed.
  * **Limitations:** High compute costs, memory hardware bottlenecks, and inability to adapt quickly to real-time data changes.

---

### **Online Machine Learning (Dynamic Learning)**
* **Workflow:** Trained sequentially using **small streamable chunks of data** collected continuously from production environments.
* **Key Characteristics:**
  * **Incremental Updates:** Model is deployed to a server and dynamically updates parameters in real-time as new data streams in.
  * **Personalization:** Highly effective for systems requiring instant adaptation to individual user preferences (e.g., chatbots, news feeds, recommendation engines).
  * **Cost & Speed Efficiency:** Economical and fast because training occurs on small mini-batches rather than massive datasets.
  * **Learning Rate:** Governs how quickly or frequently the model adapts and updates its parameters in response to new data.
  * **Challenges & Risks:** Tricky to manage and risky; requires continuous monitoring to prevent flawed incoming data from corrupting model predictions.

---

## 4. Types of Learning: Instance-Based vs. Model-Based

```mermaid
flowchart TD
    Learning["Types of Learning"]
    Learning --> Instance["Instance-Based Learning (Memorization)"]
    Learning --> ModelBased["Model-Based Learning (Generalization)"]

    Instance --> Ex1["Examples: KNN, K-Means"]
    ModelBased --> Ex2["Examples: Logistic Regression, SVM, Decision Trees, Random Forest, Naive Bayes, Neural Networks"]
```

### **1. Instance-Based Learning (Memorization)**
* **Concept:** The model does not learn an explicit mathematical function upfront. Instead, it **memorizes the training dataset**.
* **Mechanism:** Performs predictions by comparing new input data directly to stored instances using similarity metrics.
* **Examples:** $K$-Nearest Neighbors ($KNN$), $K$-Means Clustering.
* **Trade-offs:** Minimal initial training time, but high storage requirements as the entire training dataset must be retained in memory.

---

### **2. Model-Based Learning (Generalization)**
* **Concept:** The algorithm analyzes training data to extract underlying patterns, generalizing them into a **parameterized mathematical model or equation**.
* **Mechanism:** Once trained, raw training data can be discarded because the learned parameters (weights/biases) encapsulate the model's logic.
* **Examples:** Linear Regression, Logistic Regression, Support Vector Machines (SVM), Decision Trees, Random Forests, Naive Bayes, Neural Networks.
* **Trade-offs:** Requires significant initial training time, but results in fast inference and low memory footprint.

> **Note:** Data preprocessing is mandatory for both Instance-Based and Model-Based learning paradigms.

---

## 5. Main Challenges in Machine Learning

1. **Data Collection:**
   * Gathering sufficient, relevant real-world data is difficult.
   * **Mitigation:** Utilizing web scraping, fetching from external APIs, or data augmentation.

2. **Insufficient Labeled Data:**
   * ML models require large volumes of data to achieve high accuracy. Larger, well-labeled datasets generally yield superior performance.

3. **Non-Representative Data:**
   * If training data does not reflect the target domain, the model fails to generalize.
   * **Risks:** 
     * **Sampling Noise:** Unrepresentative patterns caused by small sample sizes.
     * **Sampling Bias:** Flawed collection methods leading to biased predictions.

4. **Poor Quality Data ("Garbage In, Garbage Out"):**
   * Missing values, noise, outliers, and errors severely degrade model accuracy regardless of model complexity.

5. **Irrelevant Features:**
   * Including non-informative features introduces noise and degrades performance. Feature selection and engineering are vital.

6. **Overfitting:**
   * Occurs when a model learns training data noise and details too closely.
   * **Symptom:** Performs exceptionally well on training data, but poorly on new, unseen test data.

7. **Underfitting:**
   * Occurs when a model is too simple to capture the underlying structure of the data.
   * **Symptom:** Performs poorly on **both** training data and unseen test data.

8. **Software Integration:** 
   * Developing full stack machine learning models that are made for real users is a difficult task - it should be done in a proper way.

9. **Offline learning / deployment:** 
   * The model is not updated constantly and deployment costs are high.

10. **Cost involved:** 
    * Cost of the system is high and cost of maintaining it is also high - making an end to end model is necessary to understand the topics betterly.

---

## 6. Machine Learning Development Life Cycle (MLDC / MLDLC)

A set of guidelines to be followed when building an ML model (majorly useful for making end-to-end products using ML).

### **Steps:**

1. **Frame the Problem:** Clear understanding of the complete problem and what needs to be predicted (understanding how the problem can be solved).

2. **Gathering Data:** May be downloading a CSV file from the web, fetching through an API, web scraping, or fetching from a data warehouse/database/Spark clusters.

3. **Data Pre-processing:** Filtering the data - removing duplicates, missing values, removing outliers, and scaling values (scale up or down as required).

4. **Exploratory Data Analysis (EDA):** Experimenting with data and analyzing the relationship between the terms in the data.
   * Visualization, univariate analysis (analyzing a single column), bivariate analysis, multivariate analysis.
   * Handling imbalanced datasets → balanced dataset.

5. **Feature Engineering and Selection:** Creating new columns, deleting columns, or making changes in existing columns wisely to make the model better.

6. **Model Training, Evaluation, and Selection:**
   * **Training:** Get good algorithms to make the model perform better.
   * **Evaluation:** Evaluating the performance of the model, testing errors in the model, etc.
   * **Selection:** Pick up one or more models and set up the parameters for the model to make it perform better.

7. **Model Deployment:** Deploy the ML model like a desktop app or a web-based application.
   * Stored as a pickle file and then converted into an API (takes input and gets the output as JSON data, mainly key-value pairs). The user will be displayed JSON data which is predicted by the models.

8. **Testing:** Can be beta testing (only available for some users - basically for testing the functionality of the model if it is working properly or not).
   * If it is working properly then it is fine. If not, the prior steps are repeated.

9. **Optimize:** Improve the model or the function of the model - like training the model frequently to make it up to date, refining the data, etc.

---

## 7. Tensors in ML

Tensors are a type of container/data structure that stores numbers (majorly).

### **Dimensions:**
* **0D tensors:** Single number or a scalar value (no dimension).
* **1D tensor:** List of numbers (maybe a list or an array - along one axis). A numpy 1D tensor can be called a vector. The dimension of a vector is the number of items in the array.
* **2D tensors:** Collection of vectors (has rows and columns). Also called a matrix. Collection of 1D arrays.
* **ND tensors:** Can subsequently increase dimensions (3D, 4D, 5D, etc.).
  * 4D = collection of 3D tensors
  * 5D = collection of 4D tensors
  * 6D = collection of 5D tensors, etc.

In ML we use majorly 1D to 5D tensors.

### **Rank, Axis, and Shape:**
* **Rank** of a tensor = number of dimensions
* **Shape:** For a 2D array with 2 rows and 2 columns, shape is `(2,2)`
* **Size:** Total number of items in the array (for a scalar, size is 1)
* **Axis:** The direction of the data

### **Examples:**

**1D Tensors:**
* Each row of tabular data is a 1D tensor (vector), dimension = number of columns
* Each column of a matrix is a vector (1D tensor)

**2D Tensor:**
* Data in rows and columns → stack of 1D tensors (rows)

**3D Tensors:**
* **NLP:** Sentence → 2D tensor; multiple sentences stacked → 3D tensor
* **Time series data:** Collection of frequently changing data over time

**4D Tensors:**
* **Image processing:** Images are 3D tensors (height, width, channels); collection of images forms a 4D tensor
* Images are 3D tensors containing layers of 2D tensors (RGB channels)

**5D Tensors:**
* **Video:** Collection of images (4D tensors); collection of videos = 5D tensor

---

## 8. Framing an ML Problem

### **Converting a Business Problem to an ML Problem**

**Example: Netflix**
* **Business Goal:** Increase revenue
  * Increase incoming customers / charge more / stop existing customers leaving
* **Mathematical Problem:** Decrease churn rate

### **Steps:**

1. **Identify the type of problem:**
   * See the big picture: To decrease churn rate, identify who is leaving the platform → plan a solution for retaining them
   * Generate a probability score for each user leaving → give discounts accordingly

2. **Get an idea of the current solution**

3. **Get the data required** to solve the problem (take time to get actual data for better results)

4. **Get an idea of the metrics to measure**

5. **Decide the process:** Online ML or Batch ML (Netflix case → preferably Online ML)

6. **Check assumptions:**
   * Data availability
   * Model adaptation for different locations/world regions

---

## 9. Gathering and Working with Data

### **Sources:**
- CSV files
- JSON and SQL data
- APIs
- Web scraping

---

### **Handling CSV Files**

**Basics:**
* CSV = Comma Separated Values
* TSV = Tab Separated Values

**Importing:**
```python
import pandas as pd
```

**Opening local CSV file:**
```python
df = pd.read_csv('path')
```

**Opening CSV from URL:**
```python
import requests
from io import StringIO

url = 'url'
headers = {"User-Agent": "Mozilla/5.0"}
req = requests.get(url, headers=headers)
data = StringIO(req.text)
pd.read_csv(data)
```

**Direct URL (pandas):**
```python
import pandas as pd
url = "https://example.com"
df = pd.read_csv(url)
print(df.head())
```

**Common Parameters:**

| Parameter | Description |
|-----------|-------------|
| `sep` | `pd.read_csv('data.tsv', sep='\t')` - tab separated |
| `names` | Pass list of column names if no headers exist |
| `index_col` | Set specific column as index |
| `header` | `header=1` if column names are in row 1 |
| `usecols` | `usecols=[col_list]` - only load required columns |
| `squeeze` | `squeeze=True` - return Series instead of DataFrame |
| `skiprows` | `skiprows=[index_list]` - skip specific rows |
| `nrows` | `nrows=n` - load only n rows |
| `encoding` | `encoding='type'` - handle different encodings |
| `error_bad_lines` | `error_bad_lines=False` - skip malformed lines |
| `dtype` | `dtype={'col': int}` - override column data types |
| `parse_dates` | `parse_dates=['col']` - convert string dates to datetime |
| `converters` | `converters={'col': func}` - apply transformation function |
| `na_values` | `na_values=[list]` - specify custom NaN values |
| `chunksize` | `chunksize=size` - load huge datasets in chunks (returns iterator) |

---

### **Working with JSON and SQL Files**

**JSON:**
```python
import pandas as pd
pd.read_json('filename')
# Supports similar operations as read_csv, can load from URL
```

**SQL:**
```python
# Use XAMPP or similar to create database and import SQL file
# Install mysql.connector (bridge between SQL and Python)
import mysql.connector
import pandas as pd

conn = mysql.connector.connect(
    host="localhost",
    user="username",
    password="password",
    database="dbname"
)

df = pd.read_sql_query('SELECT * FROM table', conn)
# Can also manipulate data using SQL
# All read_csv functions available
```

---

### **Fetching Data from an API**

**API** = Application Programming Interface - communicates between software (data pipelines).

```python
import pandas as pd
import requests

response = requests.get('url')  # Get response
data = response.json()          # Convert to JSON
df = pd.DataFrame(data)         # Convert to DataFrame

# For paginated APIs, loop through pages
```

---

### **Web Scraping**

Extract data from websites without an API.

```python
import pandas as pd
import requests
from bs4 import BeautifulSoup

# Need headers to appear as browser, not bot
headers = {"User-Agent": "Mozilla/5.0"}
webpage = requests.get('url', headers=headers)

# Parse HTML
soup = BeautifulSoup(webpage.content, 'lxml')
print(soup.prettify())  # View formatted HTML

# Extract data
soup.find_all('h1')  # List of all <h1> tags
# Loop through divs/elements to extract specific data
# Inspect website to find class names and div identifiers
```

**Note:** Must inspect the entire website to know class names and div variable names for extraction.

---

## 10. Understanding Data (Descriptive Statistics)

Before training machine learning algorithms, analyzing dataset geometry, data types, missing records, duplicates, and initial statistical parameters is critical.

### **The 7 Fundamental Questions for Tabular Data**

1. **How big is the data?**
2. **How does the data look like?**
3. **What is the data type of the columns?**
4. **Are there any missing values?**
5. **How does the data look mathematically?**
6. **Are there any duplicate values?**
7. **How is the correlation between columns?**

---

### **1. Data Size & Dimensions**

```python
import pandas as pd
df = pd.read_csv('train.csv')

# Returns tuple representing (rows, columns)
df.shape
```

---

### **2. Previewing the Data**

```python
# View top n rows (default 5)
df.head()

# View bottom n rows
df.tail()

# View random n rows (prevents bias from ordered or grouped datasets)
df.sample(5)
```

---

### **3. Data Types & Memory Usage**

```python
# Detailed summary: column data types, non-null counts, and memory footprint
df.info()
```

---

### **4. Missing Values Detection**

```python
# Returns total count of missing/NaN values per column
df.isnull().sum()
```

---

### **5. Mathematical Summary (Descriptive Stats)**

```python
# Generates 5-number summary (min, 25%, 50%, 75%, max), mean, count, and std for numerical columns
df.describe()
```

---

### **6. Duplicate Values Detection**

```python
# Returns total count of duplicated rows across the dataset
df.duplicated().sum()
```

---

### **7. Feature Correlation**

**Correlation** measures the strength and direction of a linear relationship between two numerical variables.

```python
# Pearson correlation coefficient matrix between all numerical columns
df.corr()

# Correlation of all numerical features with a specific target column
df.corr()['Survived']
```

| Value of Pearson Coefficient ($r$) | Relationship | Interpretation |
| :--- | :--- | :--- |
| $+1$ | Perfect Positive Correlation | Both variables increase simultaneously |
| $0$ | No Linear Correlation | No linear relationship between variables |
| $-1$ | Perfect Negative Correlation | One variable increases as the other decreases |

> **Key Takeaway:** Always inspect `df.sample()` over `df.head()` during initial analysis to avoid misleading conclusions from sorted or grouped rows, and examine `df.corr()['target']` to instantly identify linear predictors.

---

## 11. Exploratory Data Analysis (EDA): Univariate Analysis

**Univariate Analysis** is the analysis of a single variable/feature in isolation to understand its frequency distribution, spread, central tendency, and anomalies.

```mermaid
flowchart TD
    EDA["Univariate Analysis"]
    EDA --> Cat["Categorical Data"]
    EDA --> Num["Numerical Data"]

    Cat --> CP["Countplot (Frequency Counts)"]
    Cat --> PC["Pie Chart (Percentage Share)"]

    Num --> Hist["Histogram (Grouped Frequencies/Bins)"]
    Num --> Dist["Distplot / KDE (Probability Density Function)"]
    Num --> Box["Box Plot (5-Number Summary & Outliers)"]
```

---

### **1. Categorical Data Analysis**

**Countplot:**
Bar chart representing the frequency/count of observations in each category.

```python
import seaborn as sns

# Frequency plot for categorical column
sns.countplot(df['Embarked'])

# Equivalent using pandas
df['Survived'].value_counts().plot(kind='bar')
```

**Pie Chart:**
Visualizes the percentage share distribution of categorical classes.

```python
# Percentage representation with 2 decimal precision
df['Sex'].value_counts().plot(kind='pie', autopct='%.2f')
```

---

### **2. Numerical Data Analysis**

**Histogram:**
Discretizes continuous numerical values into consecutive, non-overlapping intervals (bins) to plot frequency counts.

```python
import matplotlib.pyplot as plt

# Plot histogram with custom bin intervals
plt.hist(df['Age'], bins=5)
```

**Distribution Plot (Distplot / KDE):**
Combines histogram bars with a Kernel Density Estimate (KDE) curve representing the continuous Probability Density Function ($PDF$).

* The total area under the KDE curve equals $1$.
* Provides probability density across continuous ranges.

```python
# Distribution plot with KDE curve
sns.distplot(df['Age'])
```

**Skewness:**
Measures the asymmetry of the probability distribution of a real-valued random variable.

* $Skew = 0$: Perfectly symmetric (Normal / Gaussian distribution)
* $Skew > 0$: Positively skewed / Right-skewed (tail extends towards right)
* $Skew < 0$: Negatively skewed / Left-skewed (tail extends towards left)

```python
# Calculate skewness metric
df['Age'].skew()
```

**Box Plot:**
Visual representation of the 5-number summary and an effective tool for detecting outliers.

* **5-Number Summary:**
  1. Minimum (whisker threshold): $Q1 - 1.5 \times IQR$
  2. First Quartile ($Q1$): 25th percentile
  3. Median / Second Quartile ($Q2$): 50th percentile
  4. Third Quartile ($Q3$): 75th percentile
  5. Maximum (whisker threshold): $Q3 + 1.5 \times IQR$
* **Interquartile Range ($IQR$):** $IQR = Q3 - Q1$
* Any data point lying outside $[Q1 - 1.5 \times IQR, Q3 + 1.5 \times IQR]$ is classified as an **outlier**.

```python
# Box plot for outlier detection
sns.boxplot(df['Age'])
```

---

### **3. Descriptive Summary Functions**

```python
# Basic statistical aggregations
df['Age'].min()
df['Age'].max()
df['Age'].mean()
df['Age'].median()
df['Age'].std()
df['Age'].skew()
```

> **Key Takeaway:** Box plots utilize the Interquartile Range ($IQR$) rule to isolate extreme outliers, whereas the Kernel Density Estimate ($KDE$) curve in distplots reveals whether feature distributions deviate from normality via skewness.

---

## 12. Exploratory Data Analysis (EDA): Bivariate and Multivariate Analysis

**Bivariate Analysis** examines the relationship and dependencies between two variables simultaneously, whereas **Multivariate Analysis** explores patterns, correlations, and clusters across three or more variables.

```mermaid
flowchart TD
    EDA["Bivariate & Multivariate Analysis"]
    EDA --> NumNum["Numerical - Numerical"]
    EDA --> NumCat["Numerical - Categorical"]
    EDA --> CatCat["Categorical - Categorical"]
    EDA --> Multi["Multivariate"]

    NumNum --> Scatter["Scatter Plot"]
    NumNum --> Line["Line Plot (Time Series)"]

    NumCat --> Bar["Bar Plot (Mean & Spread)"]
    NumCat --> BBox["Box Plot"]
    NumCat --> BDist["KDE / Distplot Overlay"]

    CatCat --> Heat["HeatMap (Contingency Table)"]
    CatCat --> Clust["ClusterMap (Hierarchical Clustering)"]

    Multi --> Pair["Pairplot (All Combinations)"]
```

---

### **1. Numerical - Numerical Analysis**

**Scatter Plot:**
Plots individual data points on Cartesian coordinates to observe correlation, direction, and clusters between two continuous features.

```python
import pandas as pd
import seaborn as sns

tips = sns.load_dataset('tips')

# Bivariate scatter plot
sns.scatterplot(x=tips['total_bill'], y=tips['tip'])

# Multivariate scatter plot using hue, style, and size
sns.scatterplot(
    x=tips['total_bill'],
    y=tips['tip'],
    hue=tips['sex'],       # Categorical color differentiation
    style=tips['smoker'],  # Marker symbol differentiation
    size=tips['size']      # Marker magnitude differentiation
)
```

**Line Plot:**
Used primarily for continuous or sequential data (e.g., time series) to identify temporal trajectories and trends.

```python
flights = sns.load_dataset('flights')

# Aggregate numerical values across time intervals
yearly_flights = flights.groupby('year').sum().reset_index()

# Trend line plot
sns.lineplot(x=yearly_flights['year'], y=yearly_flights['passengers'])
```

---

### **2. Numerical - Categorical Analysis**

**Bar Plot:**
Displays aggregated numerical metrics (default is the mean) across discrete categorical groupings, including confidence interval error margins.

```python
titanic = pd.read_csv('train.csv')

# Mean age across passenger classes partitioned by sex
sns.barplot(x=titanic['Pclass'], y=titanic['Age'], hue=titanic['Sex'])
```

**Box Plot:**
Compares the median, interquartile spread, and outlier distribution of a numerical variable across discrete categorical segments.

```python
# Age distribution across sexes partitioned by survival outcome
sns.boxplot(x=titanic['Sex'], y=titanic['Age'], hue=titanic['Survived'])
```

**Distplot / KDE Overlay:**
Overlays estimated Probability Density Functions ($PDF$) of a numerical feature split across target categories.

```python
# Distribution comparison between survival classes
sns.distplot(titanic[titanic['Survived'] == 0]['Age'], hist=False, label='Not Survived')
sns.distplot(titanic[titanic['Survived'] == 1]['Age'], hist=False, label='Survived')
```

---

### **3. Categorical - Categorical Analysis**

**Contingency Table (`pd.crosstab`):**
Computes joint frequency distribution counts or proportion percentages across two categorical columns.

```python
# Cross-tabulation table
contingency_table = pd.crosstab(titanic['Pclass'], titanic['Survived'])
print(contingency_table)

# Percentage survival by embarkation port
survival_rate = titanic.groupby('Embarked').mean()['Survived'] * 100
```

**HeatMap:**
Visualizes cross-tabulated contingency tables or correlation matrices as color-encoded grid matrices.

```python
# Heatmap of cross-tabulated categories
sns.heatmap(pd.crosstab(titanic['Pclass'], titanic['Survived']), annot=True, fmt='d')
```

**ClusterMap:**
Performs hierarchical clustering on matrix rows and columns using distance metrics, organizing related categories into dendrogram groupings.

```python
# Hierarchical clustering of category relationships
sns.clustermap(pd.crosstab(titanic['Parch'], titanic['Survived']))

# Clustered heatmap on pivoted time-series matrix
flight_matrix = flights.pivot_table(values='passengers', index='month', columns='year')
sns.clustermap(flight_matrix)
```

---

### **4. Multivariate Analysis**

**Pairplot:**
Constructs a pairwise matrix of scatter plots for all numerical feature combinations, with univariate distributions (histograms/KDE) along the main diagonal.

```python
iris = sns.load_dataset('iris')

# Pairwise feature matrix colored by class label
sns.pairplot(iris, hue='species')
```

---

### **Summary of Bivariate & Multivariate Techniques**

| Comparison Type | Visualization Method | Primary Seaborn Function | Core Objective |
| :--- | :--- | :--- | :--- |
| **Numerical vs. Numerical** | Scatter Plot, Line Plot | `sns.scatterplot()`, `sns.lineplot()` | Identifying correlation, slope, and temporal trends |
| **Numerical vs. Categorical** | Bar Plot, Box Plot, KDE Overlay | `sns.barplot()`, `sns.boxplot()`, `sns.distplot()` | Comparing category means, distributions, and outliers |
| **Categorical vs. Categorical** | HeatMap, ClusterMap | `sns.heatmap()`, `sns.clustermap()` | Visualizing joint frequencies via `pd.crosstab()` and hierarchical clusters |
| **Multivariate (All Pairs)** | Pairplot | `sns.pairplot()` | Exhaustive feature-pair exploration and class separability |

> **Key Takeaway:** Multivariate analysis maps additional dimensions onto 2D plots using `hue` for color categories, `size` for magnitude, and `style` for marker shapes, while `sns.pairplot()` provides an instant matrix of all feature-pair relationships.

---

## 13. Automated EDA: Pandas Profiling

**Pandas Profiling** (now known as `ydata-profiling`) is an open-source library that automates exploratory data analysis, generating a comprehensive interactive HTML report with a single execution.

### **Core Components of a Profiling Report**

1. **Overview:** Dataset statistics (number of variables, observations, missing cells %, duplicate rows %, memory size).
2. **Variable Analysis:** Detailed column summaries including data type, unique values, missing values, distinct values, and zero counts.
3. **Interactions:** Bivariate scatter plots displaying pairwise variable interactions.
4. **Correlations:** Highlighting collinearity via Pearson ($r$), Spearman ($\rho$), Kendall ($\tau$), and Phik ($\phi_K$) heatmaps.
5. **Missing Values:** Missing data patterns visualized through matrix representations, bar counts, and dendrograms.
6. **Warnings:** Alerts flagging high cardinality, skewness, zero inflation, and collinearity.

---

### **Implementation**

```python
import pandas as pd
from ydata_profiling import ProfileReport

df = pd.read_csv('train.csv')

# Generate automated report
profile = ProfileReport(df, title="Dataset Profiling Report", explorative=True)

# Export report to standalone HTML file
profile.to_file("eda_report.html")
```

> **Key Takeaway:** While automated profiling accelerates baseline exploratory data analysis, manual EDA remains mandatory for validating domain-specific logic, feature interactions, and task-oriented anomalies.

---

## 14. Feature Scaling: Standardization & Normalization

**Feature Scaling** is a data preprocessing technique used to transform numerical features into a standardized scale or bounded range.

```mermaid
flowchart TD
    FS["Feature Scaling"]
    FS --> Stand["Standardization (Z-score Scaling)"]
    FS --> Norm["Normalization (Min-Max Scaling)"]
    FS --> Rob["Robust Scaling (Outlier-Resistant)"]

    Stand --> SFormula["x_scaled = (x - mean) / std"]
    Norm --> NFormula["x_scaled = (x - min) / (max - min)"]
    Rob --> RFormula["x_scaled = (x - median) / IQR"]
```

### **Why Feature Scaling is Critical**

* **Distance-Based Algorithms:** Algorithms dependent on Euclidean or Manhattan distances ($KNN$, $K$-Means, $SVM$, $PCA$) are heavily distorted if one feature has a vastly larger scale than others.
* **Gradient Descent Algorithms:** Gradient descent converges significantly faster when cost function contours are spherical rather than elongated ellipsoids (Linear Regression, Logistic Regression, Neural Networks).
* **Scale-Invariant Algorithms:** Tree-based models (Decision Trees, Random Forests, Gradient Boosted Trees) split single features independently and are unaffected by feature scaling.

---

### **Standardization vs. Normalization vs. Robust Scaling**

| Attribute | Standardization (`StandardScaler`) | Normalization (`MinMaxScaler`) | Robust Scaling (`RobustScaler`) |
| :--- | :--- | :--- | :--- |
| **Formula** | $x' = \frac{x - \mu}{\sigma}$ | $x' = \frac{x - x_{min}}{x_{max} - x_{min}}$ | $x' = \frac{x - \text{median}}{IQR}$ |
| **Output Range** | Unbounded (centered at mean $\mu = 0$, $\sigma = 1$) | Bounded strictly between $[0, 1]$ (or custom range) | Unbounded (centered at median $0$, $IQR = Q3 - Q1$) |
| **Outlier Sensitivity** | Outliers remain visible as large $z$-scores | Outliers compress genuine data into narrow intervals | Less affected by extreme outliers |
| **Best Used When** | Feature distribution is roughly normal or algorithms assume normality | Feature distribution is non-Gaussian, image pixels ($0-255$), or neural network inputs | Numerical columns have heavy outliers you want to keep |

---

### **Implementation**

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit scaler exclusively on training data to prevent data leakage
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Min-Max Scaling
min_max = MinMaxScaler(feature_range=(0, 1))
X_train_norm = min_max.fit_transform(X_train)
X_test_norm = min_max.transform(X_test)

# Robust Scaling (outlier-resistant)
robust = RobustScaler()
X_train_rob = robust.fit_transform(X_train)
X_test_rob = robust.transform(X_test)
```

> **Key Takeaway:** Always fit scalers strictly on training data (`fit_transform`) and only apply `transform` on testing data to eliminate data leakage.

---

## 15. Categorical Encoding: Ordinal & One-Hot Encoding

**Categorical Encoding** converts qualitative text or categorical variables into numerical representations acceptable by mathematical algorithms.

```mermaid
flowchart TD
    CE["Categorical Data"]
    CE --> Ord["Ordinal Data (Inherent Ranking)"]
    CE --> Nom["Nominal Data (No Order)"]

    Ord --> OE["OrdinalEncoder"]
    Nom --> OHE["OneHotEncoder (Dummy Variables)"]
```

---

### **1. Ordinal Encoding**

Used when categories possess an intrinsic rank, order, or scale (e.g., Education: High School < Graduate < Postgraduate; Feedback: Poor < Average < Good).

```python
from sklearn.preprocessing import OrdinalEncoder

# Specify exact hierarchical category ordering
oe = OrdinalEncoder(categories=[['Poor', 'Average', 'Good', 'Excellent']])
X_train['Review_Encoded'] = oe.fit_transform(X_train[['Review']])
```

* **Note:** `LabelEncoder` is strictly reserved for the 1D target label ($y$), not the multidimensional feature matrix ($X$):
  ```python
  from sklearn.preprocessing import LabelEncoder

  le = LabelEncoder()
  y_train_enc = le.fit_transform(y_train)
  y_test_enc = le.transform(y_test)
  ```

---

### **2. One-Hot Encoding (OHE)**

Used for nominal features lacking inherent order (e.g., Country, Gender, Department). Creates separate binary columns ($0$ or $1$) for each unique category.

* **Dummy Variable Trap:** Multicollinearity introduced when dummy variables can be perfectly predicted from others. Eliminated by dropping one reference category (`drop='first'`).
* **Handling Unseen Test Categories:** Set `handle_unknown='ignore'` to prevent runtime exceptions during production inference.

```python
from sklearn.preprocessing import OneHotEncoder

# One-hot encode nominal columns
ohe = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')
encoded_cols = ohe.fit_transform(X_train[['Gender', 'Embarked']])

# Quick pandas alternative for exploration (do not use inside sklearn pipelines)
encoded_df = pd.get_dummies(df, columns=['Gender', 'Embarked'], dtype=int)
```

---

### **Encoding Strategy Comparison**

| Technique | Category Type | Dimensionality Impact | Suitable Scenarios |
| :--- | :--- | :--- | :--- |
| **Ordinal Encoding** | Ordinal (Ranked) | Zero dimensional expansion ($1 \to 1$ column) | Features with obvious natural hierarchy |
| **One-Hot Encoding** | Nominal (Unranked) | Expands dimensionality ($k$ categories $\to k-1$ columns) | Low-to-moderate cardinality nominal variables |

> **Key Takeaway:** Use `OneHotEncoder` with `drop='first'` for linear models to avoid multicollinearity, and `handle_unknown='ignore'` when deploying inference pipelines to handle unseen categories gracefully.

---

## 16. Feature Transformation: ColumnTransformer & Scikit-Learn Pipelines

**ColumnTransformer** applies heterogeneous transformations to distinct subsets of dataset columns, while **Pipeline** bundles preprocessing steps and estimators into a single reproducible object.

```
┌────────────────────────────────────────────────────────────────────────┐
│                        Machine Learning Pipeline                       │
│  Raw Data  -->  Imputation  -->  Encoding/Scaling  -->  Model (Estimator) │
└────────────────────────────────────────────────────────────────────────┘
```

### **Why Use Pipelines?**

1. **Prevents Data Leakage:** Ensures parameter estimations (means, encodings) happen solely within cross-validation train folds.
2. **Code Encapsulation:** Transforms complex multi-step workflows into a single `fit()` and `predict()` call.
3. **Hyperparameter Tuning:** Enables simultaneous grid searching over both preprocessing parameters and model hyperparameters.

---

### **Implementation**

```python
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

# Define numerical and categorical transformers
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(drop='first', handle_unknown='ignore'))
])

# Combine into ColumnTransformer
preprocessor = ColumnTransformer([
    ('num', num_pipeline, ['Age', 'Fare']),
    ('cat', cat_pipeline, ['Sex', 'Embarked'])
], remainder='passthrough')

# Build final execution pipeline with model estimator
model_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression())
])

# Train and predict
model_pipeline.fit(X_train, y_train)
y_pred = model_pipeline.predict(X_test)
```

> **Key Takeaway:** `ColumnTransformer` handles multi-column preprocessing heterogeneity, and nesting it inside a `Pipeline` guarantees zero data leakage during cross-validation and deployment.

---

## 17. Mathematical Transforms: Function & Power Transformers

**Mathematical Transformations** reshape skewed numerical feature distributions into normal (Gaussian) bell curves to satisfy linear model assumptions and stabilize variance.

### **1. FunctionTransformer**

Applies arbitrary mathematical functions to features.

* **Log Transform (`np.log1p`):** Shrinks extreme right-skewed positive tails (financial income, house prices).
* **Reciprocal Transform (`1/x`):** Inverts scale, useful for ratios and rates.
* **Square Root Transform (`np.sqrt`):** Moderately reduces right skewness.

```python
import numpy as np
from sklearn.preprocessing import FunctionTransformer

# Log transformation: log(1 + x) to handle zero values safely
log_transformer = FunctionTransformer(func=np.log1p)
X_train_log = log_transformer.fit_transform(X_train[['Fare']])
```

---

### **2. PowerTransformer (Box-Cox & Yeo-Johnson)**

Parametric transformations that find an optimal parameter $\lambda$ maximizing normality.

| Method | Value Constraints | Optimal Use Case |
| :--- | :--- | :--- |
| **Box-Cox** | Requires strictly positive values ($x > 0$) | Strictly positive continuous physical or financial features |
| **Yeo-Johnson** | Supports positive, zero, and negative values ($x \in \mathbb{R}$) | Generalized data containing zero or negative readings |

```python
from sklearn.preprocessing import PowerTransformer

# Box-Cox transformation (strictly positive data)
pt_box = PowerTransformer(method='box-cox')
X_train_box = pt_box.fit_transform(X_train[['Strictly_Positive_Feature']])

# Yeo-Johnson transformation (supports zero and negatives)
pt_yeo = PowerTransformer(method='yeo-johnson')
X_train_yeo = pt_yeo.fit_transform(X_train[['Mixed_Sign_Feature']])
```

* **Normality Verification:** Verified visually via Quantile-Quantile (Q-Q) plots (`scipy.stats.probplot`), where points closely tracking the $45^\circ$ reference line indicate Gaussian distribution.

> **Key Takeaway:** When numerical features violate linear normality assumptions, apply `Yeo-Johnson` for generalized data with zeroes/negatives, or `Box-Cox` for strictly positive values.

---

## 18. Feature Engineering: Discretization, Mixed Variables & Date-Time

### **1. Discretization (Binning) & Binarization**

**Discretization** partitions continuous numerical features into discrete intervals or bins to eliminate non-linear noise and prevent overfitting.

* **Equal Width Binning:** Divides the variable range into intervals of equal width: $Width = \frac{x_{max} - x_{min}}{k}$. Sensitive to outliers.
* **Equal Frequency Binning:** Divides data such that every bin contains the exact same number of samples (percentiles/quantiles). Outlier-resistant.
* **K-Means Binning:** Partitions data clusters using 1D $K$-Means clustering.

```python
from sklearn.preprocessing import KBinsDiscretizer, Binarizer

# Quantile-based equal frequency binning
kbd = KBinsDiscretizer(n_bins=5, encode='ordinal', strategy='quantile')
X_train['Age_Binned'] = kbd.fit_transform(X_train[['Age']])

# Binarization: threshold continuous variable into 0 or 1
binarizer = Binarizer(threshold=30.0)
X_train['Age_Above_30'] = binarizer.fit_transform(X_train[['Age']])
```

---

### **2. Handling Mixed Variables**

Mixed variables contain numbers and characters simultaneously in the same column (e.g., Ticket numbers `'A/5 21171'`, Cabin `'C85'`, Vehicle plates).

* **Extraction Strategy:** Separate into two standalone columns: one numerical and one categorical.

```python
# Extract numerical and categorical parts using regex
df['Cabin_Letter'] = df['Cabin'].str.extract('([A-Za-z]+)')
df['Cabin_Number'] = df['Cabin'].str.extract('(\\d+)')
```

---

### **3. Handling Date and Time**

Dates must be broken down into cyclical, categorical, and elapsed features:

```python
df['Date'] = pd.to_datetime(df['Date'])

# Extracted temporal features
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Day'] = df['Date'].dt.day
df['DayOfWeek'] = df['Date'].dt.dayofweek
df['Is_Weekend'] = df['Date'].dt.dayofweek.isin([5, 6]).astype(int)

# Elapsed duration
df['Days_Elapsed'] = (pd.to_datetime('today') - df['Date']).dt.days
```

> **Key Takeaway:** Raw timestamps and mixed strings cannot be consumed directly by ML models; decompose dates into calendar attributes and split mixed variables into separate clean components.

---

## 19. Handling Missing Data: Univariate & Multivariate Imputation

**Missing Data Imputation** replaces null or unrecorded values with substituted statistical estimates.

```mermaid
flowchart TD
    MD["Missing Data Techniques"]
    MD --> CCA["Complete Case Analysis (Drop Rows)"]
    MD --> Univar["Univariate Imputation"]
    MD --> Multivar["Multivariate Imputation"]

    Univar --> MeanMed["Mean / Median / Mode Imputation"]
    Univar --> Arb["Arbitrary / Random Imputation"]
    Univar --> Flag["Missing Indicator Flag"]

    Multivar --> KNN["KNNImputer (Distance-Based)"]
    Multivar --> MICE["IterativeImputer (Chained Equations)"]
```

### **Mechanisms of Missing Data**

1. **MCAR (Missing Completely At Random):** Probability of missingness is completely independent of observed or unobserved data.
2. **MAR (Missing At Random):** Probability of missingness depends on observed features, but not on the missing value itself.
3. **MNAR (Missing Not At Random):** Probability of missingness depends directly on the unobserved missing value (e.g., high-income respondents refusing to state income).

---

### **Imputation Methods Comparison**

| Strategy | Applicable Types | Advantages | Disadvantages |
| :--- | :--- | :--- | :--- |
| **Complete Case Analysis (CCA)** | All types | Simple; preserves distribution shape | Severe data loss; biased if data is not MCAR |
| **Mean / Median Imputation** | Numerical | Fast; easy implementation | Distorts variance; alters covariance with other columns |
| **Mode / 'Missing' Category** | Categorical | Maintains categorical structure | May over-inflate frequent category count |
| **Missing Indicator** | Numerical / Categorical | Captures predictive importance of missingness | Doubles feature dimensionality |
| **KNN Imputer** | Numerical | Considers cross-feature relationships | Computationally expensive on large datasets ($O(n^2)$) |
| **Iterative Imputer (MICE)** | Numerical | Highly accurate multi-feature modeling | High computational complexity; iterative convergence |

---

### **Quick Pandas Options (Exploration)**

Before building an sklearn pipeline, you can inspect and handle missing values directly in pandas:

* `df.isnull().sum()` — count missing values per column.
* `df.dropna()` — drop rows (or columns with `axis=1`) containing nulls.
* `df.fillna(value)` — fill nulls with a value (typically mean/median for numbers, mode for categories).

---

### **Implementation**

```python
from sklearn.impute import SimpleImputer, MissingIndicator, KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

# 1. Univariate Median Imputation with Missing Indicator flag
num_imputer = SimpleImputer(strategy='median', add_indicator=True)
X_train_imp = num_imputer.fit_transform(X_train[['Age']])

# 2. Categorical Imputation: Most Frequent or Constant
cat_imputer = SimpleImputer(strategy='constant', fill_value='Missing')
X_train_cat = cat_imputer.fit_transform(X_train[['Cabin']])

# 3. Multivariate KNN Imputation
knn_imp = KNNImputer(n_neighbors=5, weights='distance')
X_train_knn = knn_imp.fit_transform(X_train[['Age', 'Fare', 'Pclass']])

# 4. Multivariate Iterative Imputer (MICE)
iter_imp = IterativeImputer(max_iter=10, random_state=42)
X_train_mice = iter_imp.fit_transform(X_train[['Age', 'Fare', 'Pclass']])
```

> **Key Takeaway:** Use Median imputation with an added `MissingIndicator` for fast baseline modeling, and upgrade to `IterativeImputer` (MICE) when feature interdependencies must be preserved.

---

## 20. Outlier Detection and Removal Techniques

An **Outlier** is a data point that deviates drastically from the overall pattern of the remaining observations.

```mermaid
flowchart TD
    Out["Outlier Detection"]
    Out --> Z["Z-Score Method (Normal Data)"]
    Out --> IQR["IQR Method (Skewed Data)"]
    Out --> Perc["Percentile Capping (Winsorization)"]

    Z --> ZCut["Cutoff: |Z| > 3"]
    IQR --> IQRCut["Cutoff: Q1 - 1.5*IQR to Q3 + 1.5*IQR"]
    Perc --> PCut["Cutoff: 1st to 99th Percentile"]
```

---

### **1. Z-Score Method (For Normally Distributed Features)**

Measures how many standard deviations an observation lies away from the mean:

$$Z = \frac{x - \mu}{\sigma}$$

* Outliers defined as samples where $|Z| > 3$ (or $|Z| > 2.5$).

```python
# Compute Z-score and filter outliers
upper_limit = df['col'].mean() + 3 * df['col'].std()
lower_limit = df['col'].mean() - 3 * df['col'].std()
trimmed_df = df[(df['col'] >= lower_limit) & (df['col'] <= upper_limit)]
```

---

### **2. IQR Method (For Skewed Features)**

* Interquartile Range: $IQR = Q3 - Q1$
* Lower Boundary: $Q1 - 1.5 \times IQR$
* Upper Boundary: $Q3 + 1.5 \times IQR$

```python
Q1 = df['col'].quantile(0.25)
Q3 = df['col'].quantile(0.75)
IQR = Q3 - Q1

lower_boundary = Q1 - 1.5 * IQR
upper_boundary = Q3 + 1.5 * IQR

# Trimming
trimmed_df = df[(df['col'] >= lower_boundary) & (df['col'] <= upper_boundary)]

# Capping (Winsorization)
df['col'] = np.where(df['col'] > upper_boundary, upper_boundary,
             np.where(df['col'] < lower_boundary, lower_boundary, df['col']))
```

---

### **3. Percentile Capping (Winsorization)**

Replaces extreme tail values outside fixed percentiles (e.g., $1\%$ and $99\%$) with boundary percentile values, avoiding data row deletion.

```python
lower_bound = df['col'].quantile(0.01)
upper_bound = df['col'].quantile(0.99)

df['col'] = np.clip(df['col'], lower_bound, upper_bound)
```

> **Key Takeaway:** Apply the Z-score rule only when features are Gaussian; otherwise, use the IQR or Percentile Capping method to prevent trimming valid tail data.

---

## 21. Feature Construction and Feature Splitting

**Feature Construction** creates new domain-relevant predictors from existing attributes, while **Feature Splitting** breaks compound strings into individual informative indicators.

### **Examples (Titanic Dataset)**

1. **Feature Construction:**
   * Combining family columns:
     $$Family\_Size = SibSp + Parch + 1$$
   * Classifying traveler category:
     * $Family\_Size = 1 \implies Alone$
     * $1 < Family\_Size \le 4 \implies Small\_Family$
     * $Family\_Size > 4 \implies Large\_Family$
   * Calculating individual ticket fare:
     $$Individual\_Fare = \frac{Fare}{Family\_Size}$$

2. **Feature Splitting:**
   * Extracting social status titles from passenger name:
     ```python
     # Extract title from 'Name' column
     df['Title'] = df['Name'].str.split(', ', expand=True)[1].str.split('.', expand=True)[0]
     ```

> **Key Takeaway:** Feature construction leverages domain knowledge to produce synthetic indicators that frequently outperform raw inputs in linear and tree models.

---

## 22. Dimensionality Reduction: Principal Component Analysis (PCA)

**Principal Component Analysis (PCA)** is an unsupervised linear dimensionality reduction technique that transforms a large set of correlated features into a smaller set of orthogonal, uncorrelated variables called **Principal Components**, while retaining maximal variance.

```mermaid
flowchart LR
    HighDim["High-Dimensional Space (p features)"] --> CovMat["Covariance Matrix Calculation"]
    CovMat --> Eig["Eigen-Decomposition"]
    Eig --> Proj["Project onto Top k Eigenvectors"]
    Proj --> LowDim["Reduced Space (k components)"]
```

### **3 Problems of High-Dimensional Data**

* **Slower training:** More columns mean more distance/matrix math and longer runtimes.
* **Harder visualization:** Anything beyond 2D or 3D cannot be plotted directly.
* **Higher overfitting risk:** Too many features let models fit noise instead of real signal.

---

### **Mathematical Steps of PCA**

1. **Mean Centering & Standardization:** Features must be scaled to zero mean and unit variance.
2. **Covariance Matrix ($\Sigma$):** Measures pairwise variance and covariances:
   $$\Sigma = \frac{1}{n} X^T X$$
3. **Eigen-Decomposition:** Compute eigenvalues ($\lambda$) and eigenvectors ($v$):
   $$\Sigma v = \lambda v$$
   * **Eigenvectors:** Define the directions (axes) of maximum variance (principal axes).
   * **Eigenvalues:** Quantify the magnitude of variance captured along each principal component.
4. **Sort and Select Top $k$ Components:** Rank eigenvectors by descending eigenvalues and project data:
   $$X_{projected} = X \cdot W_k$$

---

### **Implementation**

```python
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Scaling is strictly mandatory prior to PCA
X_scaled = StandardScaler().fit_transform(X)

# Fit PCA retaining 90% of total variance
pca = PCA(n_components=0.90)
X_pca = pca.fit_transform(X_scaled)

print("Original Features:", X_scaled.shape[1])
print("Reduced Components:", X_pca.shape[1])
print("Explained Variance Ratio per Component:", pca.explained_variance_ratio_)
```

> **Key Takeaway:** PCA eliminates multicollinearity and mitigates the curse of dimensionality, but transforms input features into linear combinations that sacrifice direct feature interpretability.

---

## 23. Linear Regression & Ordinary Least Squares (OLS)

**Simple Linear Regression** models the linear relationship between a continuous scalar dependent variable $y$ and an independent predictor $x$:

$$y = \beta_0 + \beta_1 x + \epsilon$$

Where $\beta_1$ is the slope (weight), $\beta_0$ is the intercept (bias), and $\epsilon$ is the residual error.

### **Ordinary Least Squares (OLS) Closed-Form Solution**

OLS minimizes the Sum of Squared Residuals ($SSR$):

$$SSR = \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 = \sum_{i=1}^{n} (y_i - (\beta_0 + \beta_1 x_i))^2$$

Setting partial derivatives with respect to $\beta_0$ and $\beta_1$ to zero yields:

$$\beta_1 = \frac{\sum_{i=1}^n (x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^n (x_i - \bar{x})^2} = \frac{Cov(x, y)}{Var(x)}$$

$$\beta_0 = \bar{y} - \beta_1 \bar{x}$$

---

### **Implementation**

```python
from sklearn.linear_model import LinearRegression

lr = LinearRegression()
lr.fit(X_train, y_train)

# Extracted parameters
slope = lr.coef_
intercept = lr.intercept_
y_pred = lr.predict(X_test)
```

> **Key Takeaway:** OLS derives optimal regression parameters analytically without iterations, but matrix inversion scales cubically with feature count ($O(p^3)$).

---

## 24. Regression Evaluation Metrics

```mermaid
flowchart TD
    Metrics["Regression Metrics"]
    Metrics --> MAE["MAE (Linear Error Scale)"]
    Metrics --> MSE["MSE (Penalizes Large Errors)"]
    Metrics --> RMSE["RMSE (Interpretable Units)"]
    Metrics --> R2["R2 Score (Goodness of Fit)"]
    Metrics --> AdjR2["Adjusted R2 (Feature Penalty)"]
```

### **Mathematical Definitions & Comparisons**

| Metric | Mathematical Formula | Key Characteristics |
| :--- | :--- | :--- |
| **Mean Absolute Error (MAE)** | $\frac{1}{n}\sum |y_i - \hat{y}_i|$ | Robust to extreme outliers; same units as target $y$. |
| **Mean Squared Error (MSE)** | $\frac{1}{n}\sum (y_i - \hat{y}_i)^2$ | Heavily penalizes large outlier errors due to squaring; units are squared ($y^2$). |
| **Root Mean Squared Error (RMSE)** | $\sqrt{\frac{1}{n}\sum (y_i - \hat{y}_i)^2}$ | Penalizes large errors while restoring metric to target units ($y$). |
| **Coefficient of Determination ($R^2$)** | $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2} = 1 - \frac{SS_{res}}{SS_{tot}}$ | Proportion of variance explained by the model compared to baseline mean line. Range: $(-\infty, 1]$. |
| **Adjusted $R^2$** | $1 - \left[\frac{(1 - R^2)(n - 1)}{n - p - 1}\right]$ | Penalizes addition of non-informative features; increases only if new feature improves model beyond chance. |

---

### **Implementation**

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

# Adjusted R²
n = X_test.shape[0]
p = X_test.shape[1]
adj_r2 = 1 - ((1 - r2) * (n - 1) / (n - p - 1))
```

> **Key Takeaway:** Use RMSE when large errors are unacceptable, and always monitor Adjusted $R^2$ instead of raw $R^2$ when evaluating models with multiple input features.

---

## 25. Multiple Linear Regression & Optimization via Gradient Descent

**Multiple Linear Regression** generalizes linear modeling to $p$ input features:

$$\hat{y} = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_p x_p$$

Matrix formulation:

$$Y = X\beta + \epsilon \implies \hat{\beta} = (X^T X)^{-1} X^T Y$$

---

### **Gradient Descent Optimization**

When feature dimension $p$ is large ($p > 10,000$), matrix inversion $(X^T X)^{-1}$ becomes intractable. **Gradient Descent** updates parameter weights iteratively by stepping against the gradient of the Cost Function ($J(\beta)$):

$$J(\beta) = \frac{1}{2n} \sum_{i=1}^{n} (\hat{y}_i - y_i)^2$$

Parameter Update Rule:

$$\beta_j := \beta_j - \alpha \frac{\partial J(\beta)}{\partial \beta_j}$$

Where $\alpha$ is the **Learning Rate**.

---

### **Gradient Descent Variants Comparison**

| Variant | Data per Update Step | Computational Speed | Convergence Path | Memory Demand |
| :--- | :--- | :--- | :--- | :--- |
| **Batch GD** | Entire dataset ($n$ samples) | Slow on large datasets | Smooth, direct convergence | High ($O(n)$) |
| **Stochastic GD (SGD)** | Exactly $1$ random sample | Fast updates | Oscillatory / Noisy convergence | Minimal ($O(1)$) |
| **Mini-Batch GD** | Mini-batch ($32-256$ samples) | Optimal GPU vectorization | Stable and fast convergence | Moderate |

```python
from sklearn.linear_model import SGDRegressor

# SGD Regressor with learning rate schedule
sgd = SGDRegressor(max_iter=1000, tol=1e-3, learning_rate='optimal', eta0=0.01)
sgd.fit(X_train_scaled, y_train)
```

> **Key Takeaway:** Mini-Batch Gradient Descent combines the computational efficiency of vectorization with stochastic noise that helps escape saddle points in non-convex optimization.

---

## 26. Polynomial Regression

**Polynomial Regression** models non-linear curvilinear relationships by constructing higher-order polynomial powers and cross-product interaction terms of existing features.

$$y = \beta_0 + \beta_1 x + \beta_2 x^2 + \beta_3 x^3 + \dots + \beta_d x^d + \epsilon$$

```mermaid
flowchart LR
    Features["Input Features (x1, x2)"] --> Poly["PolynomialFeatures (degree d)"]
    Poly --> Expanded["Expanded Space (x1, x2, x1^2, x2^2, x1x2)"]
    Expanded --> LinModel["LinearRegression().fit()"]
```

### **Bias-Variance Tradeoff in Polynomials**

* **Degree $d = 1$:** High Bias, Low Variance (Underfitting). Model cannot capture the underlying curvature.
* **Optimal Degree:** Balances training accuracy with test generalization.
* **High Degree ($d \ge 5$):** Low Bias, High Variance (Overfitting). Fits training noise and oscillates wildly at dataset boundaries.

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression

# Pipeline for Polynomial Regression
poly_model = Pipeline([
    ('poly', PolynomialFeatures(degree=2, include_bias=False)),
    ('linear', LinearRegression())
])

poly_model.fit(X_train, y_train)
```

> **Key Takeaway:** Polynomial regression fits non-linear patterns using linear regression by projecting features into higher polynomial spaces, but degrees must be regularized to prevent overfitting.

---

## 27. Regularized Linear Models: Ridge, Lasso, and ElasticNet

**Regularization** prevents model overfitting by adding a penalty term to the OLS loss function that constrains the magnitude of learned coefficients $\beta$.

```mermaid
flowchart TD
    Reg["Regularization Techniques"]
    Reg --> Ridge["Ridge Regression (L2 Regularization)"]
    Reg --> Lasso["Lasso Regression (L1 Regularization)"]
    Reg --> ENet["ElasticNet (Combined L1 + L2)"]

    Ridge --> RPenalty["Penalty: lambda * sum(beta^2)"]
    Lasso --> LPenalty["Penalty: lambda * sum(abs(beta))"]
    ENet --> EPenalty["Penalty: r*L1 + (1-r)*L2"]
```

---

### **Ridge vs. Lasso vs. ElasticNet**

| Feature | Ridge Regression ($L_2$) | Lasso Regression ($L_1$) | ElasticNet |
| :--- | :--- | :--- | :--- |
| **Loss Function** | $SSR + \lambda \sum_{j=1}^p \beta_j^2$ | $SSR + \lambda \sum_{j=1}^p |\beta_j|$ | $SSR + \lambda \left[ r \sum |\beta_j| + \frac{1-r}{2} \sum \beta_j^2 \right]$ |
| **Shrinkage Behavior** | Shrinks coefficients asymptotically toward zero | Shrinks coefficients exactly to zero | Shrinks and zeroes coefficients concurrently |
| **Feature Selection** | No feature elimination (retains all features) | Automatic feature selection (sparse models) | Selects groups of correlated features |
| **Multicollinearity** | Robust (distributes weights evenly) | Arbitrarily selects one feature from correlated group | Handles multicollinear groups gracefully |
| **Solution** | Closed-form analytical solution exists | Requires iterative numerical optimization | Requires iterative coordinate descent |

---

### **Implementation**

```python
from sklearn.linear_model import Ridge, Lasso, ElasticNet, RidgeCV

# Ridge Regression with cross-validated alpha selection
ridge = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0])
ridge.fit(X_train_scaled, y_train)

# Lasso Regression (promotes sparsity)
lasso = Lasso(alpha=0.1)
lasso.fit(X_train_scaled, y_train)

# ElasticNet Regression
elastic = ElasticNet(alpha=0.1, l1_ratio=0.5)
elastic.fit(X_train_scaled, y_train)
```

> **Key Takeaway:** Use Ridge when most features are useful and collinear; use Lasso when many features are redundant and sparsity is desired; use ElasticNet when features are correlated in groups.

---

## 28. Logistic Regression: Binary & Multiclass Classification

**Logistic Regression** is a classification algorithm that models the probability that a given instance belongs to a discrete category.

```mermaid
flowchart LR
    Linear["z = beta_0 + beta_1*x_1 + ... + beta_p*x_p"] --> Sigmoid["Sigmoid Function: 1 / (1 + e^-z)"]
    Sigmoid --> Prob["Probability P(y=1|x)"]
    Prob --> Threshold["Threshold Decision (Default 0.5)"]
```

### **Mathematical Formulation**

1. **Odds Ratio:** Ratio of probability of success to failure:
   $$Odds = \frac{p}{1 - p}$$
2. **Log-Odds (Logit Function):** Maps odds from $(0, \infty)$ to $(-\infty, \infty)$:
   $$\ln\left(\frac{p}{1 - p}\right) = \beta_0 + \beta_1 x_1 + \dots + \beta_p x_p = z$$
3. **Sigmoid Function:** Inverts logit back to bounded probability $p \in (0, 1)$:
   $$P(y=1|X) = \sigma(z) = \frac{1}{1 + e^{-z}}$$

---

### **Loss Function: Binary Cross-Entropy (Log-Loss)**

MSE on sigmoid outputs results in a non-convex surface with local minima. Logistic regression uses convex **Binary Cross-Entropy Loss**:

$$J(\beta) = -\frac{1}{n} \sum_{i=1}^{n} \left[ y_i \ln(\hat{p}_i) + (1 - y_i) \ln(1 - \hat{p}_i) \right]$$

---

### **Multiclass Classification Strategies**

1. **One-vs-Rest (OvR):** Trains $K$ distinct binary classifiers for $K$ classes, predicting the class with the highest confidence.
2. **Multinomial Logistic Regression (Softmax):** Generalizes sigmoid to multiclass probability distribution:
   $$P(y = k | X) = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}$$

```python
from sklearn.linear_model import LogisticRegression

# Binary / Multiclass Logistic Regression
log_reg = LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=200)
log_reg.fit(X_train_scaled, y_train)
```

> **Key Takeaway:** Logistic regression models linear log-odds, maps probabilities via the Sigmoid/Softmax function, and trains via convex Log-Loss optimization.

---

## 29. Classification Evaluation Metrics

```mermaid
flowchart TD
    CM["Confusion Matrix"]
    CM --> Acc["Accuracy: (TP + TN) / Total"]
    CM --> Prec["Precision: TP / (TP + FP)"]
    CM --> Rec["Recall: TP / (TP + FN)"]
    CM --> F1["F1-Score: 2*(Prec*Rec) / (Prec + Rec)"]
    CM --> ROC["ROC-AUC Curve"]
```

### **Confusion Matrix Terminology**

* **True Positive (TP):** Positive instance correctly predicted as positive.
* **True Negative (TN):** Negative instance correctly predicted as negative.
* **False Positive (FP - Type I Error):** Negative instance incorrectly predicted as positive.
* **False Negative (FN - Type II Error):** Positive instance incorrectly predicted as negative.

---

### **Metrics Overview**

| Metric | Formula | Primary Optimization Goal | Real-World Scenario |
| :--- | :--- | :--- | :--- |
| **Accuracy** | $\frac{TP + TN}{TP + TN + FP + FN}$ | Overall correct prediction rate | Balanced classes only (fails on imbalanced data) |
| **Precision** | $\frac{TP}{TP + FP}$ | Minimizing False Positives | Spam filter (don't mark important mail as spam) |
| **Recall (Sensitivity)** | $\frac{TP}{TP + FN}$ | Minimizing False Negatives | Cancer detection (never miss a malignant patient) |
| **$F_1$-Score** | $2 \cdot \frac{Precision \cdot Recall}{Precision + Recall}$ | Harmonic balance between Precision & Recall | Imbalanced datasets |
| **ROC-AUC** | Area under curve of True Positive Rate vs False Positive Rate | Evaluates ranking capability across all thresholds | Model comparison invariant to threshold choice |

```python
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve

# Comprehensive classification metrics
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

# ROC-AUC score
y_prob = log_reg.predict_proba(X_test_scaled)[:, 1]
auc = roc_auc_score(y_test, y_prob)
```

> **Key Takeaway:** Accuracy is misleading on imbalanced datasets; prioritize Precision when false alarms (FP) are costly, and Recall when missed detections (FN) are dangerous.

---

## 30. Ensemble Learning: Bagging, Random Forest, AdaBoost & Stacking

**Ensemble Learning** combines predictions from multiple individual base learners to achieve superior predictive accuracy and robustness compared to any standalone model.

```mermaid
flowchart TD
    EL["Ensemble Learning Paradigms"]
    EL --> Bag["Bagging (Bootstrap Aggregation)"]
    EL --> Boost["Boosting (Sequential Error Correction)"]
    EL --> Stack["Stacking & Blending (Meta-Learning)"]

    Bag --> RF["Random Forest (Parallel Trees)"]
    Boost --> Ada["AdaBoost (Adaptive Sample Weights)"]
    Boost --> Grad["Gradient Boosting / XGBoost (Residual Fitting)"]
    Stack --> Meta["Meta-Classifier on Base Predictions"]
```

---

### **Ensemble Paradigms Comparison**

| Paradigm | Learner Training | Focus / Goal | Variance / Bias Reduction | Example Models |
| :--- | :--- | :--- | :--- | :--- |
| **Bagging** | Parallel & Independent | Aggregates bootstrapped samples | Reduces **Variance** (Prevents Overfitting) | Random Forest, BaggingClassifier |
| **Boosting** | Sequential & Dependent | Successive trees fit preceding errors | Reduces **Bias** (Boosts Underfitting) | AdaBoost, Gradient Boosting, XGBoost |
| **Stacking** | Heterogeneous Models | Meta-model trains on base model outputs | Optimizes both **Bias & Variance** | StackingClassifier |

---

### **Key Ensemble Algorithms**

1. **Random Forest:**
   * Combines bootstrap sampling (bagging) with random feature subspace sampling at every node split, decorrelating individual decision trees.
   * Out-of-Bag (OOB) error estimates validation loss without separate cross-validation folds.

2. **AdaBoost (Adaptive Boosting):**
   * Trains weak stumps sequentially, assigning higher sample weights to previously misclassified records at each iteration.

3. **Gradient Boosting & XGBoost:**
   * Optimizes an arbitrary differentiable loss function sequentially by fitting each new decision tree directly to the pseudo-residuals (negative gradient) of the ensemble's prior predictions.

---

### **Implementation**

```python
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

# 1. Random Forest
rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
rf.fit(X_train, y_train)

# 2. AdaBoost
ada = AdaBoostClassifier(n_estimators=50, learning_rate=1.0, random_state=42)
ada.fit(X_train, y_train)

# 3. Gradient Boosting
gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3)
gb.fit(X_train, y_train)

# 4. Stacking Classifier
base_learners = [
    ('rf', RandomForestClassifier(n_estimators=50, random_state=42)),
    ('knn', KNeighborsClassifier(n_neighbors=5))
]
stack = StackingClassifier(estimators=base_learners, final_estimator=LogisticRegression())
stack.fit(X_train, y_train)
```

> **Key Takeaway:** Bagging (Random Forest) trains decorrelated trees in parallel to reduce variance, while Boosting (Gradient Boosting) trains trees sequentially on residual errors to reduce bias.

---

## 31. Unsupervised Learning: K-Means Clustering

**K-Means Clustering** is an unsupervised partition-based algorithm that divides $n$ unlabeled data observations into $k$ distinct, non-overlapping clusters based on feature similarity.

```mermaid
flowchart LR
    Init["Initialize k Centroids"] --> Assign["Assign Points to Nearest Centroid"]
    Assign --> Recalc["Recalculate Cluster Centroids (Mean)"]
    Recalc --> Check{Centroids Changed?}
    Check -- Yes --> Assign
    Check -- No (Converged) --> Final["Final Clusters Output"]
```

### **The 5-Step K-Means Process**

1. **Choose $k$:** Specify the desired number of clusters.
2. **Initialize Centroids:** Pick $k$ random data points as initial cluster centers ($K$-Means++ initializes centers proportionally to squared distance, preventing sub-optimal local minima).
3. **Assign Clusters:** Assign every data point to its nearest centroid using Euclidean distance:
   $$d(p, q) = \sqrt{\sum_{i=1}^m (p_i - q_i)^2}$$
4. **Update Centroids:** Recompute the centroid of each cluster by calculating the mean of all points assigned to that cluster.
5. **Repeat until Convergence:** Repeat steps 3 and 4 until centroid coordinates stabilize or maximum iterations are reached.

---

### **Determining Optimal $k$: Elbow Method & Silhouette Score**

* **Within-Cluster Sum of Squares (WCSS / Inertia):** Measures compactness of clusters:
  $$WCSS = \sum_{j=1}^k \sum_{x_i \in C_j} \|x_i - \mu_j\|^2$$
* **Elbow Method:** Plot $WCSS$ against values of $k$. The "elbow" point where the rate of decrease abruptly bends indicates the optimal $k$.
* **Silhouette Score:** Quantifies separation distance between clusters, ranging from $-1$ (poor) to $+1$ (dense, well-separated clusters).

```python
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Scaling is mandatory for distance-based clustering
X_scaled = StandardScaler().fit_transform(X)

# Calculate WCSS across k range
wcss = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# Fit optimal K-Means
optimal_kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42)
cluster_labels = optimal_kmeans.fit_predict(X_scaled)
print("Silhouette Score:", silhouette_score(X_scaled, cluster_labels))
```

> **Key Takeaway:** $K$-Means clustering requires feature scaling due to Euclidean distance sensitivity, and $K$-Means++ initialization should always be used to prevent sub-optimal convergence.

---

## 32. K-Nearest Neighbors (KNN)

**K-Nearest Neighbors (KNN)** is a simple supervised algorithm used for both classification and regression. It does not learn an equation during training; it just stores the training points (instance-based / lazy learning) and predicts using the $K$ closest neighbors at prediction time.

```mermaid
flowchart LR
    KVal["1. Pick K"] --> Dist["2. Compute Distance to Training Points"]
    Dist --> TopK["3. Select K Nearest Neighbors"]
    TopK --> Pred["4. Majority Vote (Class) or Mean (Reg)"]
```

---

### **Distance Metrics**

* **Euclidean Distance** (default straight-line distance):
  $$d(p, q) = \sqrt{\sum_{i=1}^{m} (p_i - q_i)^2}$$
* **Manhattan Distance** (grid / city-block distance):
  $$d(p, q) = \sum_{i=1}^{m} |p_i - q_i|$$

---

### **Choosing $K$ & Practical Rules**

* **Small $K$ (e.g., $K = 1$):** Low bias, high variance (overfits to noisy points).
* **Large $K$:** Higher bias, lower variance (underfits / smooths out class boundaries).
* **Odd $K$ for binary classification:** Avoids tie votes between two classes.
* **Feature scaling is mandatory:** A column on a 0–10,000 scale will drown out a column on a 0–1 scale.
* **Dataset size:** Fast to `.fit()`, slow to `.predict()` on large datasets because it compares against all stored rows.

```python
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Classification (majority vote of K=5 neighbors)
knn_clf = KNeighborsClassifier(n_neighbors=5, metric='minkowski', p=2)  # p=2 Euclidean, p=1 Manhattan
knn_clf.fit(X_train_scaled, y_train)
y_pred = knn_clf.predict(X_test_scaled)

# Regression (average target value of K=5 neighbors)
knn_reg = KNeighborsRegressor(n_neighbors=5)
knn_reg.fit(X_train_scaled, y_train)
```

> **Key Takeaway:** Always scale features before KNN, pick an odd $K$ for binary tasks to avoid ties, and avoid raw KNN when prediction speed on large datasets matters.

---

## 33. Decision Trees

A **Decision Tree** works like a flowchart of `if-else` questions. At each node it splits the data on one feature and threshold to make the resulting groups as pure (same label) as possible. It works for both classification and regression and forms the base learner for Random Forest, AdaBoost, and Gradient Boosting.

```mermaid
flowchart TD
    Root["Feature <= Threshold?"] -->|Yes| Left["Left Split / Child Node"]
    Root -->|No| Right["Right Split / Child Node"]
    Left -->|Yes| Leaf1["Leaf: Prediction A"]
    Left -->|No| Leaf2["Leaf: Prediction B"]
```

---

### **How Splits Are Chosen (Impurity Metrics)**

For classification, the tree picks the split that lowers node impurity the most:

* **Gini Impurity** (sklearn default, slightly faster because there is no log):
  $$Gini = 1 - \sum_{i=1}^{C} p_i^2$$
* **Entropy** (information theory measure):
  $$Entropy = -\sum_{i=1}^{C} p_i \log_2(p_i)$$

Where $p_i$ is the fraction of samples in the node belonging to class $i$. A completely pure node (all one class) has Gini = $0$ and Entropy = $0$.

For **regression**, splits minimize Mean Squared Error (MSE) inside each child node, and each leaf predicts the mean of its training samples.

---

### **Preventing Overfitting (Pruning Parameters)**

An unconstrained tree keeps splitting until every leaf is pure, memorizing noise in the training set. Control complexity with:

* `max_depth`: maximum depth of the tree.
* `min_samples_split`: minimum samples needed to split an internal node.
* `min_samples_leaf`: minimum samples required in a leaf node.
* `max_leaf_nodes`: cap on total leaves.

```python
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

# Scaling is NOT required for tree-based models
clf = DecisionTreeClassifier(criterion='gini', max_depth=4, min_samples_leaf=5, random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

reg = DecisionTreeRegressor(max_depth=4, min_samples_leaf=5, random_state=42)
reg.fit(X_train, y_train)
```

* **Note on data prep:** Trees split one feature at a time using thresholds, so they are **scale-invariant** (no `StandardScaler` or `MinMaxScaler` needed).

> **Key Takeaway:** Decision trees are easy to interpret and need no feature scaling, but they overfit quickly unless constrained with parameters like `max_depth` or `min_samples_leaf`.

---

## 34. Scikit-Learn Basics: Estimator API & Train-Test Splitting

**Scikit-Learn (`sklearn`)** is the standard Python library for classical ML. It gives preprocessing tools, models, and metrics a single consistent interface.

---

### **Input ($X$) and Target ($y$) Convention**

* **$X$ (features):** 2D matrix/DataFrame of shape `(n_samples, n_features)`.
* **$y$ (target):** 1D array/Series of shape `(n_samples,)` (not used in unsupervised models).

---

### **Core Estimator Methods**

| Method | Used On | What It Does |
| :--- | :--- | :--- |
| `fit(X, y)` | Models & transformers | Learns parameters from training data (e.g., mean/std for a scaler, weights for regression). |
| `transform(X)` | Transformers | Applies the already-learned transformation (use this on `X_test`). |
| `fit_transform(X, y)` | Transformers | Runs `fit` then `transform` in one call (use on `X_train` only). |
| `predict(X)` | Supervised models | Outputs predicted labels or values for new inputs. |
| `fit_predict(X)` | Clustering (e.g., `KMeans`) | Fits the model and returns cluster assignments for `X`. |
| `predict_proba(X)` | Probabilistic classifiers | Returns class probabilities (used for ROC-AUC or custom thresholds). |

---

### **Train-Test Splitting**

Split the dataset **before** fitting scalers, encoders, or imputers so test statistics never leak into training.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # 20% reserved for testing, 80% for training
    random_state=42,    # fixes the random shuffle for reproducible splits
    stratify=y          # keeps class proportions equal in train and test (classification)
)
```

> **Key Takeaway:** Always split first, call `fit_transform` only on `X_train`, call `transform` on `X_test`, and pass `stratify=y` for imbalanced classification datasets.

---
