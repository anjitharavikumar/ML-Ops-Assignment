#!/bin/bash

echo "Creating project files..."

# 1. Create .gitignore
cat << EOF > .gitignore
# Environment
venv/
.ipynb_checkpoints/
__pycache__/
*.pyc
.DS_Store

# Data and Models
data/
models/

# Logs and Reports
*.log
.coverage
htmlcov/
EOF
echo "Created .gitignore"

# 2. Create README.md (Setup instructions for the assignment)
cat << EOF > README.md
# ML Ops Assignment 1 - House Price Prediction

## Setup and Dependencies

1. **Create and Activate Environment** (using Conda or venv)
   \`\`\`bash
   # Using venv (as demonstrated in the report):
   python3 -m venv venv
   source venv/bin/activate
   \`\`\`

2. **Install Dependencies**
   \`\`\`bash
   pip install -r requirements.txt
   \`\`\`

## Run the Models

Run the individual model training scripts:

* **DecisionTreeRegressor**
  \`\`\`bash
  python train.py
  \`\`\`
* **KernelRidge**
  \`\`\`bash
  python train2.py
  \`\`\`
EOF
echo "Created README.md"

# 3. Create requirements.txt
cat << EOF > requirements.txt
numpy
pandas
scikit-learn>=1.0
joblib
EOF
echo "Created requirements.txt"

# 4. Create misc.py (The generic functions)
cat << EOF > misc.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error
import joblib
import os

# Function to load the deprecated Boston dataset (as per assignment instructions)
def load_data():
    """Loads the Boston Housing dataset from the specified URL."""
    print("Loading data...")
    # NOTE: Using a raw string r"\s+" for sep to handle whitespace robustly
    data_url = "http://lib.stat.cmu.edu/datasets/boston"
    raw_df = pd.read_csv(data_url, sep=r"\s+", skiprows=22, header=None)
    
    # Split raw data into feature and target arrays based on the structure
    data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
    target = raw_df.values[1::2, 2]
    
    # Feature names
    feature_names = [
        'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE',
        'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT'
    ]
    
    # Create a DataFrame
    df = pd.DataFrame(data, columns=feature_names)
    df['MEDV'] = target # Target variable is Median Value (MEDV)
    
    return df

# Function to split the DataFrame (used instead of preprocess_data)
def split_df(df, test_size=0.2, random_state=42):
    """Splits data into features (X) and target (y) and then into train/test sets."""
    print("Splitting data...")
    X = df.drop(columns=['MEDV'])
    y = df[f'MEDV']
    
    # Split data: 80% train, 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    return X_train, X_test, y_train, y_test

# Function to train the model
def train_model(model, X_train, y_train):
    """Trains the given model on the training data."""
    model_name = type(model).__name__
    print(f"[{model_name}] Training model...")
    model.fit(X_train, y_train)
    return model

# Function to evaluate the model
def evaluate_model(model, X_test, y_test):
    """Evaluates the model and returns the Mean Squared Error (MSE)."""
    model_name = type(model).__name__
    print(f"[{model_name}] Evaluating model...")
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    return mse

# Function to perform Cross-Validation
def cross_validate_model(model, X, y, cv=5, scoring='neg_mean_squared_error'):
    """Performs cross-validation and returns the average MSE (positive)."""
    model_name = type(model).__name__
    print(f"[{model_name}] Performing {cv}-fold CV...")
    # Scikit-learn scores are negative; we make them positive
    scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, error_score='raise')
    avg_mse = -scores.mean()
    return avg_mse

# Function to save the model
def save_model(model, path):
    """Saves the trained model using joblib."""
    model_name = type(model).__name__
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"Saved model to {path}")
EOF
echo "Created misc.py"

# 5. Create train.py (DecisionTreeRegressor)
cat << EOF > train.py
from misc import load_data, split_df, train_model, evaluate_model, cross_validate_model, save_model
from sklearn.tree import DecisionTreeRegressor

def main():
    print("--- DecisionTreeRegressor Workflow ---")
    
    # 1. Load Data
    df = load_data()
    
    # 2. Split Data
    X_train, X_test, y_train, y_test = split_df(df)
    
    # 3. Initialize Model
    dt_model = DecisionTreeRegressor(random_state=42)
    
    # 4. Cross-Validate (Using X_train, y_train for simplicity, though CV should ideally use X/y)
    # The split_df function returns split data, use the full features for CV for now
    X = df.drop(columns=['MEDV'])
    y = df['MEDV']
    avg_cv_mse = cross_validate_model(dt_model, X, y, cv=5)
    print(f"[DecisionTree] 5-fold CV average MSE: {avg_cv_mse:.4f}")
    
    # 5. Train Model
    trained_model = train_model(dt_model, X_train, y_train)
    
    # 6. Evaluate Model
    test_mse = evaluate_model(trained_model, X_test, y_test)
    print(f"[DecisionTree] Test MSE: {test_mse:.4f}")

    # 7. Save Model
    save_model(trained_model, "models/dtree_model.joblib")

if __name__ == "__main__":
    main()
EOF
echo "Created train.py"

# 6. Create train2.py (KernelRidge)
cat << EOF > train2.py
from misc import load_data, split_df, train_model, evaluate_model, cross_validate_model, save_model
from sklearn.kernel_ridge import KernelRidge

def main():
    print("--- KernelRidge Workflow ---")
    
    # 1. Load Data
    df = load_data()
    
    # 2. Split Data
    X_train, X_test, y_train, y_test = split_df(df)
    
    # 3. Initialize Model
    kr_model = KernelRidge(alpha=1.0, kernel='rbf', gamma=0.1)
    
    # 4. Cross-Validate (Using X_train, y_train for simplicity, though CV should ideally use X/y)
    X = df.drop(columns=['MEDV'])
    y = df['MEDV']
    avg_cv_mse = cross_validate_model(kr_model, X, y, cv=5)
    print(f"[KernelRidge] 5-fold CV average MSE: {avg_cv_mse:.4f}")
    
    # 5. Train Model
    trained_model = train_model(kr_model, X_train, y_train)
    
    # 6. Evaluate Model
    test_mse = evaluate_model(trained_model, X_test, y_test)
    print(f"[KernelRidge] Test MSE: {test_mse:.4f}")

    # 7. Save Model
    save_model(trained_model, "models/kernelridge_model.joblib")

if __name__ == "__main__":
    main()
EOF
echo "Created train2.py"

echo "All project files created."
