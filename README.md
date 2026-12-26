# Semiconductor Manufacturing Failure Prediction

A probability-based semiconductor manufacturing failure prediction project using class-weighted logistic regression and the UCI SECOM dataset.

## Project Overview

This project investigates how probability can be used to estimate whether a semiconductor manufacturing observation will result in failure.

The model uses sensor measurements to estimate failure probabilities and evaluates its predictive performance using statistical and classification metrics.

## Dataset

- **Name:** SECOM (Semiconductor Manufacturing Dataset)
- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/179/secom)
- **Observations:** 1,567
- **Sensor features:** 590
- **Pass observations:** 1,463
- **Failure observations:** 104

## Methodology

The project uses logistic regression with the following methodology:

- Stratified 80/20 training and testing split.
- Random state: 42.
- Median imputation for missing values.
- Removal of constant features.
- Feature standardisation.
- Class-weighted logistic regression.
- L2 regularisation.
- Classification threshold of 0.50.

## Results

| Metric | Result |
|---|---:|
| Accuracy | 84.71% |
| Failure precision | 15.38% |
| Failure recall | 28.57% |
| Failure F1-score | 20.00% |
| Brier score | 0.1360 |

The model achieved 84.71% accuracy but detected only 6 of the 21 failures in the test set. This demonstrates why accuracy alone is insufficient when evaluating models trained on imbalanced datasets.

## Interactive Website

The project includes an interactive website presenting:

- Dataset overview
- Logistic regression and the sigmoid function
- Interactive probability calculator
- Confusion matrix
- Model performance visualisation
- Calibration reliability diagram
- Model limitations and interpretation

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- React
- TypeScript
- Vite

## Key Probability Concepts

Conditional probability, logistic regression, sigmoid function, probability estimation, classification metrics, calibration, log-likelihood and confidence intervals.

## AI Use

ChatGPT was used for conceptual explanations and interpretation of results. The research direction, modelling decisions, implementation and final evaluation were reviewed and directed by the student.

## Limitations

The dataset is highly imbalanced. The model has low failure recall and imperfect probability calibration. Its predictions should therefore not be treated as definitive manufacturing decisions.

## Author

Developed as a probability and data science project.
