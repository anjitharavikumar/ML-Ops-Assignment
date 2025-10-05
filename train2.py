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
