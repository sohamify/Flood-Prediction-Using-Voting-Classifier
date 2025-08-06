# Flood Prediction in NCR, Philippines: A Voting Ensemble Approach 🌊

This project develops a robust machine learning model for predicting flood occurrences in the National Capital Region (NCR) of the Philippines. It leverages a **Voting Ensemble Classifier** to combine the strengths of multiple diverse base models, aiming for higher accuracy and stability compared to individual models. The pipeline covers meticulous data preprocessing, feature engineering, and comprehensive model evaluation.

***

## Table of Contents
1.  **Project Overview**
2.  **Dataset Description**
3.  **Methodology & Key Steps**
4.  **Underlying Concepts: Voting Ensemble**
5.  **How to Run the Project**
6.  **Dependencies**

---

## 1. Project Overview

This project provides an end-to-end solution for a binary classification problem: predicting `FloodOccurrence` (1 for flood, 0 for no flood). Key aspects include:

* **Data Preparation:** Loading, initial inspection, and handling of temporal and categorical features.
* **Feature Engineering:** Extracting meaningful insights from the `Date` column and encoding `Location`.
* **Class Imbalance Handling:** Addressing the skewed distribution of flood events.
* **Ensemble Modeling:** Implementing a **Voting Classifier** that aggregates predictions from Logistic Regression, Decision Tree, and K-Nearest Neighbors models.
* **Hyperparameter Tuning:** Optimizing individual base models for peak performance before ensembling.
* **Robust Evaluation:** Using appropriate metrics (Accuracy, Precision, Recall, F1-score, Confusion Matrix) tailored for imbalanced classification.

---

## 2. Dataset Description

The dataset, `Flood_Prediction_NCR_Philippines.csv`, contains historical data related to flood occurrences in various locations within the NCR, Philippines.

| Feature Name | Description |
| :--- | :--- |
| `Date` | Date of observation |
| `Location` | Specific city or area in NCR (e.g., Quezon City, Marikina, Manila, Pasig) |
| `Rainfall_mm` | Rainfall amount in millimeters |
| `WaterLevel_m` | Water level in meters |
| `SoilMoisture_pct` | Soil moisture percentage |
| `Elevation_m` | Elevation in meters (of the location) |
| `FloodOccurrence` | **Target:** Binary indicator (1 for flood, 0 for no flood) |

---

## 3. Methodology & Key Steps

### Step 1: Data Loading & Initial Exploration
The process begins by loading the dataset into a Pandas DataFrame. An initial overview using `df.head()`, `df.info()`, and `df.describe()` helps identify data types (`Date` as object, `Location` as categorical), the target variable (`FloodOccurrence`), and confirm the absence of missing values.

### Step 2: Exploratory Data Analysis (EDA) & Preprocessing

* **Date Feature Engineering**: The `Date` column, initially an object type, is converted to datetime objects. New numerical features like `Month`, `DayOfWeek`, and `Year` are extracted. This is crucial as flood events often exhibit **seasonal patterns** (e.g., monsoon seasons) or weekly trends. The original `Date` column is then dropped.
* **Categorical Feature Handling (`Location`)**: The `Location` column is a nominal categorical feature. Machine learning models require numerical input, so **One-Hot Encoding** is used. This creates new binary columns for each unique location (e.g., `Location_Quezon City`, `Location_Manila`), preventing the model from assuming any ordinal relationship between locations.
* **Target Variable Distribution**: Analysis of the `FloodOccurrence` target variable reveals **class imbalance** (e.g., many more 'No Flood' instances than 'Flood' instances). This is a critical insight, as models trained on imbalanced data can become biased towards the majority class. This necessitates using `stratify=y` during data splitting and focusing on metrics like **Precision**, **Recall**, and **F1-score** for the minority class ('Flood').
* **Data Splitting & Preprocessing Pipeline**:
    * The dataset is split into **training** and **testing** sets using `train_test_split` with `stratify=y` to maintain the class distribution in both sets.
    * A **`ColumnTransformer`** is used to apply different preprocessing steps to different column types: `StandardScaler` for numerical features (to normalize their range) and `OneHotEncoder` for categorical features. This `ColumnTransformer` is then integrated into a **`Pipeline`** object. This ensures that all preprocessing steps are applied consistently to both training and new data, preventing **data leakage** and simplifying deployment.

### Step 3: Understanding Ensemble Learning: Voting Classifier 🤝

Ensemble methods combine predictions from multiple individual machine learning models (called **base estimators** or **weak learners**) to produce a single, more robust, and often more accurate prediction. The idea is that the "wisdom of the crowd" can overcome the limitations or biases of individual models.

* **Voting Classifier**: This ensemble technique aggregates the predictions of multiple diverse base estimators.
    * **Hard Voting (Majority Class Voting)**: Each base estimator casts a vote for a class, and the final prediction is the class that receives the most votes.
        * **Mathematical Intuition**: For an input $x$, given $N$ base classifiers $C_1, \dots, C_N$, each outputting a label $y_i \in \{0, 1\}$, the final prediction $\hat{y}$ is:
            $$\hat{y} = \text{mode}(y_1, y_2, \dots, y_N)$$
    * **Soft Voting (Weighted Average of Probabilities)**: Each base estimator provides a probability for each class. These probabilities are then averaged (optionally with weights), and the class with the highest average probability is chosen.
        * **Mathematical Intuition**: For an input $x$, if $P_{i,j}$ is the predicted probability of class $j$ by classifier $C_i$, and $w_i$ is the weight of $C_i$, the final probability for class $j$ is:
            $$P_j = \sum_{i=1}^{N} w_i P_{i,j}$$
            The final prediction $\hat{y}$ is the class $j$ with the maximum $P_j$.
        * **Benefit**: Soft voting often performs better as it considers the confidence of each classifier.

### Step 4: Base Model Selection & Initial Training

For an effective Voting Classifier, it's beneficial to use **diverse base estimators** that learn patterns in different ways. We select three common and distinct classifiers:
* **Logistic Regression**: A linear, probabilistic model.
* **Decision Tree Classifier**: A non-linear, rule-based model.
* **K-Nearest Neighbors (KNN) Classifier**: A non-parametric, instance-based model.

Each base model is wrapped in its own `Pipeline` (including the `preprocessor`) and initially trained and evaluated to establish baseline performance metrics.

### Step 5: Hyperparameter Tuning for Base Models

To ensure each base model contributes optimally to the ensemble, their key hyperparameters are tuned using **`GridSearchCV`**. This process systematically searches for the best combination of parameters (e.g., `C` for Logistic Regression, `max_depth` for Decision Tree, `n_neighbors` for KNN) that maximizes performance (using `f1-score` as the metric due to class imbalance) through cross-validation.

### Step 6: Building the Voting Ensemble

The individually optimized base models are then combined into a **`VotingClassifier`**. We use **soft voting** because our chosen base models can output class probabilities, which allows the ensemble to make more informed decisions by weighing the confidence of each model.

### Step 7: Ensemble Model Evaluation

The final Voting Ensemble model's performance is rigorously evaluated on the unseen test set. Key metrics are used:
* **Accuracy**: Overall correct predictions.
* **Precision**: Of all predicted positive cases, how many were actually positive.
* **Recall**: Of all actual positive cases, how many were correctly identified.
* **F1-score**: The harmonic mean of Precision and Recall, providing a balanced measure.
* **Confusion Matrix**: A visual summary of True Positives, True Negatives, False Positives, and False Negatives. For flood prediction, **high Recall for the 'Flood' class (1)** is crucial to minimize dangerous false negatives.

The ensemble's performance is compared against individual base models to demonstrate the benefits of combining them.

---

## 4. Underlying Concepts: Voting Ensemble

The **Voting Classifier** works on the principle of aggregating predictions.

* **Individual Classifiers**: Each classifier ($C_1, C_2, \dots, C_N$) is trained independently on the training data.
* **Soft Voting Mechanism**: For a given input $x$, each classifier $C_i$ outputs a probability distribution $P_{i,j}$ for each class $j$. If $w_i$ is the weight assigned to classifier $C_i$ (defaulting to 1 for equal weighting), the aggregated probability for class $j$ is calculated as:
    $$P_j = \sum_{i=1}^{N} w_i P_{i,j}$$
* **Final Prediction**: The class with the highest aggregated probability $P_j$ is chosen as the final prediction $\hat{y}$.
    $$\hat{y} = \text{argmax}_j (P_j)$$

This aggregation helps to smooth out the errors of individual models, leading to a more robust and often more accurate overall prediction.

---

## 5. How to Run the Project

1.  Ensure you have the `Flood_Prediction_NCR_Philippines.csv` file in the same directory as your Python script.
2.  Install the necessary Python libraries (listed in Section 6).
3.  Execute the Python script in your preferred environment (e.g., Jupyter Notebook, VS Code, or directly from the terminal).

The script will output various insights, model performance metrics, and display plots throughout the execution.

---

## 6. Dependencies

This project requires the following Python libraries. You can install them using pip:

* `pandas`
* `numpy`
* `scikit-learn`
* `matplotlib`
* `seaborn`
