
# Day 1 - Python for ML: NumPy Fundamentals

## Internship Practical Tasks

### 1. NumPy Arrays
- Created 1D, 2D and 3D arrays.
- Verified array shapes and dimensions.

### 2. NumPy Operations
- Broadcasting
- Vectorised operations
- Matrix multiplication

### 3. Statistics Using CSV
- Read student_scores.csv using Pandas.
- Calculated Mean.
- Calculated Standard Deviation.
- Calculated Correlation.

## Technologies Used
- Python 3.14
- NumPy
- Pandas
- VS Code
- Git

## Files
- day1_numpy.py
- day1_numpy_operations.py
- day1_numpy_statistics.py
- student_scores.csv

## Day 2 – Pandas for Data Manipulation

### Dataset
Used official Government of India state/UT datasets from data.gov.in.

### Tasks Completed
- Loaded Indian state-wise dataset using Pandas
- Checked dataset shape, data types, and first 10 rows
- Performed filtering based on population density
- Used groupby() to calculate average population density
- Merged population data with area, district, and village data
- Created a pivot table for population density by category
- Exported cleaned data to CSV
- Exported cleaned data to Parquet
- Compared CSV and Parquet file sizes

### Tools and Technologies
- Python
- Pandas
- PyArrow
- VS Code
- Git and GitHub

### Output
- Merged dataset: 34 rows × 13 columns
- CSV size: 3140 bytes
- Parquet size: 12000 bytes
## Day 3 – NumPy Data Loading, Cleaning & Inspection

### Tasks Completed
- Created and explored NumPy arrays.
- Calculated shape, mean, standard deviation, minimum and maximum.
- Used Boolean masking to find values above the average.
- Performed matrix addition, dot product and transpose operations.
- Applied broadcasting for column-wise normalization.
- Implemented z-score normalization.
- Added validation tests using assertions.
- Verified that all validation tests passed successfully.

### Tools and Technologies
- Python
- NumPy
- VS Code
- Git
- GitHub

### Validation
All Day 3 NumPy validation tests passed successfully.
## Day 4 – Exploratory Data Analysis (EDA)

### Tasks Completed
- Inspected the dataset using `df.describe()`, `df.info()`, and `df.isnull().sum()`.
- Identified and handled missing ML score values using the median.
- Documented five observations from the dataset.
- Created distributions for all important numeric columns.
- Created a correlation heatmap to analyze relationships between numeric features.
- Created a top-category count chart for student departments.
- Performed feature engineering by calculating average scores and grades.
- Wrote an EDA narrative describing findings, suspicious areas, and possible improvements.

### Tools and Technologies
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- VS Code
- Git
- GitHub

### Output Evidence
EDA plots were generated and saved in the `data/` directory:
- Numeric distribution plots
- Correlation heatmap
- Top category counts

### Key Findings
The dataset contains 20 student records with some missing ML scores. Missing values were replaced using the median. Subject scores show variation across students, while the correlation analysis helps identify relationships between academic features. The dataset is small, so the findings should not be generalized to a larger population without additional data.
## Day 5 – Data Visualisation

### Tasks Completed
- Created a simulated ML model training dataset for 20 epochs.
- Generated training and validation loss curves.
- Generated training and validation accuracy curves.
- Used Matplotlib subplots to create a two-panel model training dashboard.
- Added labels, titles, legends, and grid lines for better readability.
- Saved the final visualization as `training_curves.png`.
- Compared training and validation performance across epochs.

### Tools and Technologies
- Python
- NumPy
- Matplotlib
- VS Code
- Git
- GitHub

### Key Observations
- Training and validation loss generally decrease as the number of epochs increases.
- Training and validation accuracy generally improve over time.
- The validation curves contain some fluctuations, which can occur because of variation in validation performance.
- The final training accuracy is slightly higher than the validation accuracy.
- Visualising training curves makes it easier to understand model learning behaviour and identify possible overfitting.

### Output Evidence
The generated `training_curves.png` contains:
- Training vs Validation Loss
- Training vs Validation Accuracy


## Week 2 - Day 1: Feature Engineering and Encoding

### Objective
Practice categorical encoding, feature scaling, and feature selection using Python.

### Tasks Completed
- Applied Label Encoding to performance categories.
- Applied One-Hot Encoding to department categories.
- Applied Ordinal Encoding to performance levels.
- Applied StandardScaler, MinMaxScaler, and RobustScaler.
- Used SelectKBest with f_regression to select the top 5 features.
- Generated a feature score visualization.
- Exported the processed dataset to CSV.

### Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

### Output Files
- `day6_feature_engineering.py`
- `data/day6_feature_engineered.csv`
- `data/day6_top_features.png`

### Notes
The dataset is synthetic student performance data created for learning and practice.
## Week 2 - Day 2: Missing Data Handling

### Topics Covered
- Identifying missing values using Pandas
- Calculating missing value percentages
- SimpleImputer using Mean strategy
- SimpleImputer using Median strategy
- Categorical imputation using Mode
- KNNImputer for numerical data
- Comparing missing values before and after imputation

### Practical Files
- day7_missing_data.py
- data/day7_missing_data_cleaned.csv
- data/day7_missing_data_comparison.png

### Result
Successfully handled missing values using SimpleImputer and KNNImputer.
Generated a cleaned dataset with zero missing values.
## Week 2 - Day 3: Handling Imbalanced Data using SMOTE

### Topics Covered
- Understanding imbalanced datasets
- Checking class distribution
- Train-test splitting
- SMOTE oversampling technique
- Synthetic minority sample generation
- Random Forest classification
- Classification report
- Confusion matrix visualization

### Practical Files
- day8_smote.py
- data/day8_class_distribution.png
- data/day8_confusion_matrix.png
- data/day8_smote_balanced_train.csv

### Result
Successfully handled imbalanced data using SMOTE.
Trained a Random Forest model and evaluated its performance.
## Week 2 - Day 4: Train/Test Split & Cross-Validation

### Objective
To understand train-test splitting, feature scaling, and cross-validation for evaluating machine learning models.

### Tasks Completed
- Split the dataset into training and testing sets.
- Applied StandardScaler, MinMaxScaler, and RobustScaler.
- Trained a Random Forest Classifier.
- Evaluated model performance using classification metrics.
- Implemented K-Fold and Stratified K-Fold cross-validation.

### Generated Outputs
- `data/day9_cross_validation_results.csv`
- `data/day9_scaling_comparison.csv`
- `data/day9_cross_validation.png`

### Result
Successfully implemented train-test splitting, feature scaling, and cross-validation to evaluate model performance.

## Week 3 - Machine Learning Algorithms

### Day 1: Linear Regression
- Implemented Linear, Ridge and Lasso Regression.
- Evaluated models using MSE, RMSE, MAE and R2 Score.
- Generated Actual vs Predicted and Residual plots.

### Day 2: Logistic Regression & Classification
- Implemented Binary and Multiclass Classification.
- Evaluated Accuracy, Precision, Recall, F1 Score and ROC-AUC.
- Compared One-vs-Rest and Softmax classification.
- Generated Confusion Matrix, ROC Curve and Decision Boundary.

### Day 3: Decision Trees & Random Forests
- Implemented Decision Trees using Gini and Entropy.
- Trained Random Forest Classifier.
- Compared model performance.
- Visualized Decision Trees and Feature Importance.

### Day 4: SVM, KNN & Ensemble Learning
- Implemented Support Vector Machine and K-Nearest Neighbors.
- Applied feature scaling.
- Implemented Bagging and Random Forest.
- Compared model performance and Feature Importance.

### Day 5: Hyperparameter Tuning
- Implemented GridSearchCV and RandomizedSearchCV.
- Used Stratified K-Fold Cross-Validation.
- Identified best hyperparameters.
- Compared tuned models and evaluated final performance.

### Tools & Technologies
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- SciPy
- VS Code

### Result
Successfully implemented and evaluated multiple machine learning algorithms and generated performance comparison reports and visualizations.

# Week 4 – Advanced Machine Learning, Model Deployment & Responsible AI

## Day 16 – Model Evaluation Metrics
- Accuracy, Precision, Recall, F1-score and ROC-AUC.
- Confusion Matrix, ROC Curve and Precision-Recall Curve.
- Stratified Cross-Validation and Learning Curves.

## Day 17 – Bias-Variance Tradeoff & Regularisation
- Bias and Variance analysis.
- Decision Tree depth comparison.
- Ridge and Lasso Regularisation.
- Grid Search and Randomized Search.

## Day 18 – Model Serialization
- Model saving using Joblib and Pickle.
- Loading saved ML models.
- Prediction verification.
- Model evaluation and visualization.

## Day 19 – FastAPI Model Serving
- Class weighting and threshold optimization.
- ML model deployment using FastAPI.
- GET /health and POST /predict endpoints.
- Swagger API testing.

## Day 20 – Sentiment Classifier
- Text preprocessing using TF-IDF.
- Logistic Regression and Random Forest.
- Accuracy, Precision, Recall and ROC-AUC comparison.
- Confusion Matrix and ROC Curve.

Note: Used a small educational review dataset.

## Day 21 – Responsible AI
- UCI Adult Income dataset analysis.
- Gender-based Disparate Impact analysis.
- Logistic Regression and SHAP explainability.
- AIF360 Reweighing.
- Original vs Reweighed model comparison.
- Model Card PDF.
- India AI Bias Case Analysis.

## Technologies Used
- Python 3.11
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Joblib and Pickle
- FastAPI and Uvicorn
- AIF360
- SHAP
- ReportLab

## Week 4 Outcome
Completed six practicals covering machine learning evaluation,
regularisation, model serialization, API deployment,
sentiment classification and responsible AI.

# Week 5 – Local LLMs, Vector Databases & AI Applications

## Day 1 – Running LLMs Locally with Ollama

### Objective
To understand how to run Large Language Models locally using Ollama and integrate them with Python applications.

### Tasks Completed
- Installed and configured Ollama on Windows.
- Downloaded and executed Llama 3.2 (3B) locally.
- Tested local LLM inference using different prompts.
- Tested five different prompts covering AI, Machine Learning, Python programming, chatbots and career guidance.
- Verified Ollama API using localhost:11434.
- Integrated Ollama with Python using the Requests library.
- Implemented custom system prompts.
- Downloaded and tested Qwen 2.5 (3B).
- Compared Llama 3.2 and Qwen 2.5 using three identical questions.
- Recorded response times and qualitative observations.

### Tools & Technologies
- Python
- Ollama
- Llama 3.2 (3B)
- Qwen 2.5 (3B)
- Requests
- REST API
- Visual Studio Code
- Git and GitHub

### Practical Files
- `ollama_test.py`
- `model_comparison.py`
- `day1_model_comparison.md`

### Model Comparison Results

| Model | Test Questions | Average Response Time |
|---|---:|---:|
| Llama 3.2 (3B) | 3 | 11.94 seconds |
| Qwen 2.5 (3B) | 3 | 48.09 seconds |

*Note: Average response times are calculated from one test run and may vary.*

### Outcome
Successfully configured local LLM inference using Ollama, integrated the models with Python, implemented custom system prompts and compared two local language models based on response quality and generation time.
