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