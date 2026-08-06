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


---
