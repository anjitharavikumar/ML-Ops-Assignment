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
