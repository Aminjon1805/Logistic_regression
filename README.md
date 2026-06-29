# Logistic Regression Model Selection with Polynomial Features

## Overview

This project explores binary classification using Logistic Regression on a two-feature dataset. The objective is to find the polynomial degree that provides the best generalization performance while avoiding overfitting.

Instead of selecting a model by visual inspection, different polynomial feature degrees are evaluated using a Train / Cross-Validation / Test workflow.

In addition, the project compares two different optimization approaches:

* `SGDClassifier`
* `LogisticRegression`

to evaluate their performance on the same dataset.

---

## Project Workflow

1. Load and preprocess the dataset.
2. Split the data into:

   * Training set
   * Cross-validation set
   * Test set
3. Normalize features using `StandardScaler`.
4. Generate polynomial features from degree 1 to degree 10.
5. Train a Logistic Regression model for each polynomial degree.
6. Evaluate every model using:

   * Training Log Loss
   * Cross-validation Log Loss
   * Test Log Loss
7. Select the model with the lowest Cross-validation loss.
8. Compare the selected model against an `SGDClassifier` implementation.
9. Analyze model performance and overfitting.

---

## Technologies

* Python
* NumPy
* Pandas
* Matplotlib
* Scikit-learn

---

## Machine Learning Concepts Used

* Binary Classification
* Logistic Regression
* Polynomial Feature Engineering
* Feature Scaling
* Cross-Validation
* Model Selection
* Train / Cross-Validation / Test Split
* Log Loss (Cross-Entropy Loss)
* Overfitting Analysis
* Probability Prediction (`predict_proba`)
* Decision Boundary Visualization

---

## Evaluation Metric

The primary metric used for model selection is **Log Loss (Cross-Entropy Loss)**.

The polynomial degree with the lowest Cross-validation loss is selected as the final model.

---

## Results

* Polynomial degrees from **1 to 10** were evaluated.
* The best-performing Logistic Regression model was obtained with **Polynomial Degree 4**.
* A comparison between `SGDClassifier` and `LogisticRegression` was performed under the same preprocessing pipeline.
* On this dataset, `LogisticRegression` achieved a lower Cross-validation loss than the default `SGDClassifier`.

---

## Repository Structure

```
.
├── logistic.csv
├── Logistic_Regression.ipynb
└── README.md
```

---

## Learning Objectives

This project was created to practice and understand:

* Proper machine learning workflow
* Model selection using cross-validation
* Polynomial feature engineering
* Logistic Regression for binary classification
* Comparing different optimization methods
* Detecting overfitting using Train, Cross-validation, and Test losses

---

## Author

**Aminjon Asoev**
