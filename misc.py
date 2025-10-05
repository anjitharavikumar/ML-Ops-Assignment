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
