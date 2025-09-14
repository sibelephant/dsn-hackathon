import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("USED CAR PRICE PREDICTION - COMPREHENSIVE ANALYSIS")
print("="*60)

# Load datasets
print("\n1. Loading datasets...")
train_df = pd.read_csv('archive/train.csv')
test_df = pd.read_csv('archive/test.csv')

print(f"Training set shape: {train_df.shape}")
print(f"Test set shape: {test_df.shape}")

# Data preprocessing function
def preprocess_data(df):
    df_processed = df.copy()
    
    print("   - Handling missing values...")
    df_processed['fuel_type'] = df_processed['fuel_type'].fillna(df_processed['fuel_type'].mode()[0])
    df_processed['accident'] = df_processed['accident'].fillna('Unknown')
    df_processed['clean_title'] = df_processed['clean_title'].fillna(df_processed['clean_title'].mode()[0])
    
    print("   - Creating new features...")
    # Feature engineering
    current_year = 2024
    df_processed['car_age'] = current_year - df_processed['model_year']
    df_processed['miles_per_year'] = df_processed['milage'] / (df_processed['car_age'] + 1)
    df_processed['brand_model'] = df_processed['brand'] + '_' + df_processed['model']
    
    # Extract engine features
    df_processed['engine_power'] = df_processed['engine'].str.extract(r'(\d+\.?\d*)HP').astype(float)
    df_processed['engine_power'] = df_processed['engine_power'].fillna(df_processed['engine_power'].median())
    
    df_processed['engine_displacement'] = df_processed['engine'].str.extract(r'(\d+\.?\d*)L').astype(float)
    df_processed['engine_displacement'] = df_processed['engine_displacement'].fillna(df_processed['engine_displacement'].median())
    
    print("   - Encoding categorical variables...")
    # Encode categorical variables
    categorical_columns = ['brand', 'model', 'fuel_type', 'engine', 'transmission', 
                          'ext_col', 'int_col', 'accident', 'clean_title', 'brand_model']
    
    for col in categorical_columns:
        if col in df_processed.columns:
            le = LabelEncoder()
            df_processed[col] = le.fit_transform(df_processed[col].astype(str))
    
    # Drop unnecessary columns
    columns_to_drop = ['id', 'engine']
    df_processed = df_processed.drop(columns=columns_to_drop, errors='ignore')
    
    return df_processed

# Preprocess data
print("\n2. Preprocessing training data...")
train_processed = preprocess_data(train_df)

print("\n3. Preprocessing test data...")
test_processed = preprocess_data(test_df)

print(f"\nTraining data shape after preprocessing: {train_processed.shape}")
print(f"Test data shape after preprocessing: {test_processed.shape}")

# Prepare data for modeling
print("\n4. Preparing data for modeling...")
X = train_processed.drop('price', axis=1)
y = train_processed['price']

# Split the data
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print(f"Number of features: {X_train.shape[1]}")

# Model training and evaluation
print("\n5. Training and evaluating models...")

models = {
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
    'Extra Trees': ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(alpha=1.0),
    'Lasso Regression': Lasso(alpha=1.0)
}

results = {}

for name, model in models.items():
    print(f"\n   Training {name}...")
    
    # Train model
    model.fit(X_train, y_train)
    
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_val_pred = model.predict(X_val)
    
    # Calculate metrics
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
    train_mae = mean_absolute_error(y_train, y_train_pred)
    val_mae = mean_absolute_error(y_val, y_val_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    val_r2 = r2_score(y_val, y_val_pred)
    
    results[name] = {
        'model': model,
        'val_rmse': val_rmse,
        'val_mae': val_mae,
        'val_r2': val_r2
    }
    
    print(f"     Validation RMSE: {val_rmse:.2f}")
    print(f"     Validation MAE: {val_mae:.2f}")
    print(f"     Validation R²: {val_r2:.4f}")

# Find best model
best_model_name = min(results.keys(), key=lambda x: results[x]['val_rmse'])
print(f"\n6. Best model: {best_model_name}")
print(f"   Validation RMSE: {results[best_model_name]['val_rmse']:.2f}")
print(f"   Validation MAE: {results[best_model_name]['val_mae']:.2f}")
print(f"   Validation R²: {results[best_model_name]['val_r2']:.4f}")

# Hyperparameter tuning for best model
print(f"\n7. Hyperparameter tuning for {best_model_name}...")

if best_model_name == 'Random Forest':
    model = RandomForestRegressor(random_state=42, n_jobs=-1)
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5]
    }
elif best_model_name == 'Gradient Boosting':
    model = GradientBoostingRegressor(random_state=42)
    param_grid = {
        'n_estimators': [100, 200],
        'learning_rate': [0.1, 0.15],
        'max_depth': [3, 5]
    }
else:
    model = results[best_model_name]['model']
    param_grid = {}

if param_grid:
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=3,
        scoring='neg_root_mean_squared_error',
        n_jobs=-1,
        verbose=0
    )
    
    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_
    print(f"   Best parameters: {grid_search.best_params_}")
    print(f"   Best CV score: {-grid_search.best_score_:.2f}")
else:
    best_model = model

# Final evaluation
y_val_pred = best_model.predict(X_val)
final_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
final_r2 = r2_score(y_val, y_val_pred)

print(f"   Final Validation RMSE: {final_rmse:.2f}")
print(f"   Final Validation R²: {final_r2:.4f}")

# Feature importance
if hasattr(best_model, 'feature_importances_'):
    print(f"\n8. Top 10 Feature Importances:")
    importances = best_model.feature_importances_
    indices = np.argsort(importances)[::-1][:10]
    feature_names = X.columns.tolist()
    
    for i in range(10):
        print(f"   {i+1:2d}. {feature_names[indices[i]]:20s}: {importances[indices[i]]:.4f}")

# Final predictions
print(f"\n9. Making final predictions...")
best_model.fit(X, y)  # Train on full training data
test_predictions = best_model.predict(test_processed)

# Create submission file
submission = pd.DataFrame({
    'id': test_df['id'],
    'price': test_predictions
})

submission.to_csv('final_submission.csv', index=False)

print(f"\n10. Submission file created: final_submission.csv")
print(f"    Submission shape: {submission.shape}")
print(f"    Prediction statistics:")
print(f"      Mean: ${submission['price'].mean():,.2f}")
print(f"      Median: ${submission['price'].median():,.2f}")
print(f"      Min: ${submission['price'].min():,.2f}")
print(f"      Max: ${submission['price'].max():,.2f}")
print(f"      Std: ${submission['price'].std():,.2f}")

print(f"\n" + "="*60)
print("ANALYSIS COMPLETE!")
print("="*60)
