# Ecommerce-Popularity-Prediction
Machine Learning classification project for e-commerce product popularity prediction
# E-Commerce Product Popularity Prediction

## Project Overview

This project aims to predict whether an e-commerce product will be popular or not using Machine Learning classification algorithms.

The prediction is based on product characteristics such as price, discount, rating, reviews, stock, brand, category, shipping, and other features.

The goal is to help e-commerce businesses identify products with a higher probability of popularity.

## Dataset Description

The dataset `products_dataset.csv` contains:

- **2,000 products**
- **15 columns**
- Numerical and categorical features
- Binary target variable: `popular`

### Features

**Numerical features:**
- Price
- Discount
- Rating
- Reviews
- Stock
- Weight
- Warranty
- Return rate

**Categorical features:**
- Category
- Brand
- Shipping
- Supplier region
- Promoted

**Target variable:**
- `popular`: Yes / No

## Project Workflow

### 1. Data Acquisition
- Load the dataset using Pandas.
- Explore the data using `head()`, `info()`, `shape()` and `describe()`.

### 2. Data Preprocessing
- Handle missing values using median and mode.
- Encode categorical variables.
- Apply One-Hot Encoding.
- Normalize numerical features using StandardScaler.

### 3. Exploratory Data Analysis (EDA)
- Analyze product popularity.
- Explore relationships between features and popularity.
- Create visualizations using Matplotlib and Seaborn.

### 4. Model Training
- Split the dataset into 80% training and 20% testing.
- Use stratified sampling.
- Train and compare different classification algorithms.

### 5. Model Evaluation
Models are evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

### 6. Hyperparameter Optimization
Use GridSearchCV with 5-fold cross-validation to optimize model parameters.

## Machine Learning Models

The project compares several classification algorithms:

- Logistic Regression
- Support Vector Machine (SVM)
- Decision Tree
- K-Nearest Neighbors (KNN)
- Random Forest
- Gradient Boosting

## Results

The Logistic Regression model achieved the best reported performance.

| Metric | Score |
|---|---:|
| F1-score | 0.784 |
| ROC-AUC | 0.907 |

**Conclusion:** Logistic Regression is the best-performing model according to the reported evaluation results.




*Adapt the structure above to your actual project folders.*

## Installation

Clone the repository:

```bash
git clone https://github.com/taktakrayen/Ecommerce-Popularity-Prediction.git
```

Navigate to the project folder:

```bash
cd Ecommerce-Popularity-Prediction
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project

Open the Jupyter Notebook to explore the Machine Learning workflow.

If the web application uses Flask, run:

```bash
python website/app.py
```

## Authors

**Rayen Taktak**  


## License

This project is licensed under the MIT License.
