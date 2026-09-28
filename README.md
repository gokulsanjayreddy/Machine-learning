# Machine Learning Notes & Reference Guide

A comprehensive, meticulously organized repository containing in-depth exam-ready notes, conceptual breakdowns, mathematical derivations, architecture diagrams, and Scikit-Learn implementations covering classical and modern Machine Learning.

---
 
## Repository Structure

```
Machine-learning/
├── ML-Notes.md                     # Complete 31-section comprehensive Machine Learning curriculum
├── ML with sklearn/
│   └── sklearn_notes.md            # Dedicated Scikit-Learn architecture, preprocessing & algorithm guide
├── ML_Notes.txt                    # Raw study notes and draft concepts
└── README.md                       # Repository documentation & syllabus roadmap
```

---

## Key Modules & Syllabus Roadmap

### 1. [Machine Learning Curriculum Notes](ML-Notes.md) (`ML-Notes.md`)

An exhaustive, 31-part curriculum covering the end-to-end Machine Learning Development Life Cycle (MLDLC):

#### **Module 1: Foundations & Architecture**
* **1. Introduction to Machine Learning:** Symbolic AI vs. ML, ML vs. Deep Learning trade-offs.
* **2. Types of Machine Learning:** Supervised (Regression, Classification), Unsupervised (Clustering, Dimensionality Reduction, Anomaly Detection, Association Rule Learning), Semi-Supervised, and Reinforcement Learning.
* **3. Model Deployment Strategies:** Batch (Offline) vs. Online (Dynamic/Streaming) Machine Learning.
* **4. Types of Learning Paradigms:** Instance-Based (Memorization / $KNN$) vs. Model-Based (Generalization / Parametric Models).
* **5. Main Challenges in ML:** Sampling noise/bias, overfitting vs. underfitting, data quality issues, and integration.
* **6. Machine Learning Development Life Cycle (MLDLC):** 9-step end-to-end pipeline from problem framing to deployment and optimization.
* **7. Tensors in ML:** 0D scalars to 5D video tensors, rank, shape, axes, and storage representations.
* **8. Framing an ML Problem:** Translating high-level business goals into measurable machine learning objectives.

#### **Module 2: Data Ingestion & Data Understanding**
* **9. Gathering and Working with Data:** Reading CSV/TSV, JSON, SQL databases, paginated REST APIs, and Web Scraping (`BeautifulSoup`).
* **10. Understanding Data (Descriptive Statistics):** The 7 essential questions for tabular data, missing values, duplicated records, and Pearson correlation coefficients.

#### **Module 3: Exploratory Data Analysis (EDA)**
* **11. Univariate Analysis:** Categorical frequency distribution (Countplots, Pie Charts), numerical distributions (Histograms, Distplots/KDE, skewness), and 5-number summary outlier detection via Box Plots.
* **12. Bivariate and Multivariate Analysis:** Numerical-Numerical (Scatter plots, Line plots), Numerical-Categorical (Bar plots, Box plots, KDE overlays), Categorical-Categorical (Contingency tables, Heatmaps, Clustermaps), and full Pairplots.
* **13. Automated EDA:** Fast interactive HTML report generation via `ydata-profiling` (Pandas Profiling).

#### **Module 4: Feature Engineering & Data Preprocessing**
* **14. Feature Scaling:** Mathematical derivations and trade-offs of Standardization (`StandardScaler`) vs. Min-Max Normalization (`MinMaxScaler`), and data leakage prevention rules.
* **15. Categorical Encoding:** Ordinal Encoding for ranked variables, One-Hot Encoding (`OneHotEncoder`) for nominal categories, dummy variable trap mitigation, and unseen category handling.
* **16. Feature Transformation Pipelines:** Modular preprocessing using `ColumnTransformer` and scikit-learn `Pipeline` objects.
* **17. Mathematical & Power Transforms:** `FunctionTransformer` (Log, Reciprocal, Square Root) and parametric Gaussian transformations (`PowerTransformer` with Box-Cox and Yeo-Johnson).
* **18. Discretization, Mixed Variables & Date-Time:** Equal width/frequency binning, binarization thresholds, regex extraction of mixed alpha-numeric features, and datetime decomposition.
* **19. Handling Missing Data:** Complete Case Analysis (CCA), Univariate Imputation (Mean, Median, Mode, Missing Indicator flags), and Multivariate Imputation (`KNNImputer`, `IterativeImputer` / MICE).
* **20. Outlier Detection & Handling:** Z-score method (Gaussian distributions), Interquartile Range ($IQR$) rule (skewed distributions), and Percentile Capping (Winsorization).
* **21. Feature Construction & Splitting:** Creating domain-specific composite indicators and parsing compound text strings.

#### **Module 5: Dimensionality Reduction**
* **22. Principal Component Analysis (PCA):** Covariance matrix decomposition, Eigenvalues and Eigenvectors, explained variance ratios, and orthogonal dimensional reduction.

#### **Module 6: Supervised Learning — Regression**
* **23. Simple Linear Regression & OLS:** Closed-form Ordinary Least Squares ($OLS$) mathematical derivation for slope ($\beta_1$) and intercept ($\beta_0$).
* **24. Regression Evaluation Metrics:** Mathematical formulations and trade-offs of MAE, MSE, RMSE, $R^2$ Score, and Adjusted $R^2$.
* **25. Multiple Linear Regression & Optimization:** Vectorized matrix formulation and iterative optimization via Batch Gradient Descent, Stochastic Gradient Descent (SGD), and Mini-Batch GD.
* **26. Polynomial Regression:** Modeling non-linear decision curves and managing the Bias-Variance tradeoff across polynomial degrees.
* **27. Regularized Linear Models:** Penalized regression to curb multicollinearity and overfitting — Ridge ($L_2$), Lasso ($L_1$ feature selection), and ElasticNet.

#### **Module 7: Supervised Learning — Classification**
* **28. Logistic Regression:** Odds ratios, Logit function, Sigmoid activation, convex Binary Cross-Entropy (Log-Loss), and Multiclass extensions (One-vs-Rest and Softmax).
* **29. Classification Evaluation Metrics:** Confusion Matrix ($TP, FP, TN, FN$), Accuracy, Precision, Recall, $F_1$-Score, and ROC-AUC curve analysis.

#### **Module 8: Ensemble Learning & Unsupervised Clustering**
* **30. Ensemble Learning:** Bagging (Random Forest, Out-of-Bag error), Boosting (AdaBoost, Gradient Boosting, XGBoost), and Stacking/Blending architectures.
* **31. Unsupervised Learning (K-Means):** Centroid initialization ($K$-Means++), Within-Cluster Sum of Squares ($WCSS$ / Inertia), Elbow Method, and Silhouette Score.

---

### 2. [Scikit-Learn Deep Dive](ML%20with%20sklearn/sklearn_notes.md) (`sklearn_notes.md`)

A hands-on implementation guide focusing specifically on Scikit-Learn patterns and algorithms:
* Input ($X$) and Target ($y$) structuring conventions.
* The standard Estimator API: `fit()`, `transform()`, `fit_transform()`, and `predict()`.
* Preprocessing utilities (`SimpleImputer`, `StandardScaler`, `MinMaxScaler`, `OneHotEncoder`, `LabelEncoder`).
* Core supervised algorithms (Linear Regression, Logistic Regression, KNN, Decision Tree Classifiers).
* Clustering and dimensionality reduction implementations (`KMeans`, `PCA`).

---

## Tech Stack & Dependencies

* **Language:** Python 3.x
* **Data Processing & Scraping:** `pandas`, `numpy`, `requests`, `beautifulsoup4`, `lxml`
* **Visualization & Profiling:** `matplotlib`, `seaborn`, `ydata-profiling`
* **Machine Learning & Modeling:** `scikit-learn`, `scipy`
* **Database Connectors:** `mysql-connector-python`

---

## Features of these Notes

* **Exam-Dense Register:** Zero filler language; distilled directly into definitions, core equations, and takeaways.
* **Mathematical Rigor:** Proper LaTeX formatting for all loss functions, closed-form derivations, and statistical formulas.
* **Structural Diagrams:** ASCII pipelines and Mermaid flowcharts encoding workflows and conceptual taxonomies.
* **Production-Ready Code:** Fully typed, runnable Python code blocks demonstrating exact function signatures and parameters.
