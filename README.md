# Product Category Classifier

## Project Overview

A Machine Learning project for automatic product
category classification based on product titles.

Developed as part of the ITAcademy
Python & AI Programming program.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- SciPy
- Joblib
- Jupyter Notebook
- Git and GitHub

## Dataset

- Original dataset: 35,311 products
- Cleaned dataset: 30,822 products
- Number of categories: 10
- Training samples: 24,657
- Testing samples: 6,165

## Project Workflow

1. Data loading and exploration
2. Data cleaning
3. Category standardization
4. Duplicate and conflict removal
5. Data visualization
6. Feature engineering
7. Train-test split
8. TF-IDF vectorization
9. Feature combination
10. Model training and evaluation
11. Confusion matrix analysis
12. Product category prediction
13. Model serialization

## Machine Learning Models

- Logistic Regression
- Multinomial Naive Bayes
- Linear SVC

Each algorithm was evaluated using TF-IDF
features and combined numerical features.

## Feature Engineering

Six additional numerical features were created:

- Title length
- Word count
- Digit count
- Uppercase count
- Number presence
- Digit ratio

## Best Model

Linear SVC with TF-IDF and numerical features.

| Metric | Result |
|---|---:|
| Accuracy | 96.14% |
| Macro Precision | 96.57% |
| Macro Recall | 96.08% |
| Macro F1-score | 96.31% |

Correct predictions: 5,927

Incorrect predictions: 238

## Product Categories

- CPUs
- Digital Cameras
- Dishwashers
- Freezers
- Fridge Freezers
- Fridges
- Microwaves
- Mobile Phones
- TVs
- Washing Machines

## Saved Models

The models directory contains:

- product_classifier.joblib
- tfidf_vectorizer.joblib
- feature_scaler.joblib

## How to Run

Install the required libraries:

    pip install pandas numpy scikit-learn matplotlib scipy joblib jupyter

Open product_category_analysis.ipynb
and execute all notebook cells.

## Future Improvements

- Cross-validation
- Hyperparameter optimization
- Independent dataset evaluation
- Web application development

## Author

Bajrama Veladzic

Python & AI Programming - ITAcademy

2026
