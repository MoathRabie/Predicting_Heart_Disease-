Predicting Heart Disease

By: Moath Al-Shamrani

A machine learning project that explores, cleans, and models patient medical data to predict the presence of heart disease. The project compares three classification algorithms — Logistic Regression, K-Nearest Neighbors, and Decision Tree — and evaluates them using standard classification metrics.

📋 Overview

Cardiovascular disease is one of the leading causes of death worldwide, and early prediction from clinical measurements can support timely diagnosis and treatment. This notebook walks through the full ML pipeline: loading the dataset, exploring and understanding it, preprocessing the features, tuning model hyperparameters, training multiple classifiers, and evaluating their performance.

📊 Dataset
Source: Heart Disease Dataset (Kaggle), loaded via kagglehub
Target variable: target (0 = no heart disease, 1 = heart disease)

Key features used:

Feature	Description
age	Age in years
sex	Sex (1 = male, 0 = female)
cp	Chest pain type
trestbps	Resting blood pressure (mm Hg)
chol	Serum cholesterol (mg/dl)
thalach	Maximum heart rate achieved
oldpeak	ST depression induced by exercise relative to rest
🔍 Project Workflow
Data Loading — Load the dataset from Kaggle using kagglehub
Exploratory Data Analysis (EDA)
Preview the data (head()), inspect structure and types (info()), and generate summary statistics (describe())
Check class balance of the target variable
Check for missing values and duplicate rows (723 duplicate rows identified as a potential quality issue)
Preprocessing
Split data into features (X) and target (y)
Standardize numerical features using StandardScaler
One-hot encode categorical features (sex, cp) with drop_first=True to avoid multicollinearity
Split into training (80%) and testing (20%) sets
Hyperparameter Tuning
KNN: Tested k values of [3, 5, 7, 9] → best result at k = 3 (87.8% accuracy)
Decision Tree: Tested max depth values of [2, 3, 4, 5, 6, 7, 8, 10] → best result at max_depth = 5 (~88% accuracy, balancing performance and overfitting)
Model Training — Train three classifiers on the processed training data:
Logistic Regression (max_iter=1000)
K-Nearest Neighbors (n_neighbors=3)
Decision Tree Classifier (max_depth=5)
Evaluation
Confusion matrix visualization (heatmap) for the Decision Tree model
Accuracy, Precision, Recall, and F1-Score computed for all three models
📈 Results

The Decision Tree model's confusion matrix showed:

True Negatives: 92 (correctly predicted no heart disease)
True Positives: 89 (correctly predicted heart disease)
False Positives: 10
False Negatives: 14

Overall findings:

Logistic Regression performed decently as a baseline
K-Nearest Neighbors (k=3) performed strongly
Decision Tree (max_depth=5) performed strongly, with a good balance between accuracy and generalization (avoiding overfitting)
🛠️ Technologies Used
Python
pandas, kagglehub — data loading and manipulation
scikit-learn — preprocessing, model training, and evaluation (StandardScaler, train_test_split, LogisticRegression, KNeighborsClassifier, DecisionTreeClassifier, metrics)
seaborn, matplotlib — data visualization
🚀 How to Run
Open the notebook in Google Colab or Jupyter
Run the cells sequentially from top to bottom
The first code cell installs kagglehub and downloads the dataset automatically — no manual file download needed
Review the visualizations and evaluation metrics generated at each stage
📁 Files
Predicting_Heart_Disease.ipynb — the full analysis and modeling notebook

This project was created as a machine learning exercise, covering the end-to-end classification workflow: EDA, preprocessing, hyperparameter tuning, model comparison, and evaluation.
