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
print("USED CAR PRICE PREDICTION - PRICE OPTIMIZED ANALYSIS")
print("="*60)

# Load datasets
print("\n1. Loading datasets...")
train_df = pd.read_csv('archive/train.csv')
test_df = pd.read_csv('archive/test.csv')

# Data preprocessing function (same as before)
def preprocess_data(df):
    df_processed = df.copy()
    
    # Handle missing values
    df_processed['fuel_type'] = df_processed['fuel_type'].fillna(df_processed['fuel_type'].mode()[0])
    df_processed['accident'] = df_processed['accident'].fillna('Unknown')
    df_processed['clean_title'] = df_processed['clean_title'].fillna(df_processed['clean_title'].mode()[0])
    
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
print("\n2. Preprocessing data...")
train_processed = preprocess_data(train_df)
test_processed = preprocess_data(test_df)

# Prepare data for modeling
X = train_processed.drop('price', axis=1)
y = train_processed['price']

# Split the data
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set size: {X_train.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")

# Train the best model (Gradient Boosting)
print("\n3. Training Gradient Boosting model...")
model = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)

model.fit(X_train, y_train)

# Make predictions
y_val_pred = model.predict(X_val)
val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))

print(f"Base model validation RMSE: {val_rmse:.2f}")

# Train on full data and make test predictions
print("\n4. Making test predictions...")
model.fit(X, y)
base_predictions = model.predict(test_processed)

print(f"Base prediction statistics:")
print(f"  Mean: ${base_predictions.mean():,.2f}")
print(f"  Median: ${np.median(base_predictions):,.2f}")

# Apply price reduction strategies
print("\n5. Applying price optimization strategies...")

# Strategy 1: Simple multiplication factor
factor_085 = base_predictions * 0.85
factor_080 = base_predictions * 0.80
factor_075 = base_predictions * 0.75

# Strategy 2: Log transformation approach
log_predictions = np.exp(np.log(base_predictions + 1) * 0.9) - 1

# Strategy 3: Percentile-based reduction
percentile_90 = np.percentile(base_predictions, 90)
percentile_95 = np.percentile(base_predictions, 95)
percentile_99 = np.percentile(base_predictions, 99)

# Cap high predictions and reduce others
capped_predictions = base_predictions.copy()
capped_predictions[capped_predictions > percentile_95] *= 0.7
capped_predictions[capped_predictions > percentile_90] *= 0.8
capped_predictions[capped_predictions > percentile_99] *= 0.6

# Strategy 4: Age-based reduction (older cars get bigger discounts)
age_factor = test_processed['car_age'].values
age_adjusted = base_predictions * (1 - age_factor * 0.01)  # 1% reduction per year

# Create multiple submission files
strategies = {
    'base': base_predictions,
    'factor_085': factor_085,
    'factor_080': factor_080,
    'factor_075': factor_075,
    'log_transform': log_predictions,
    'capped': capped_predictions,
    'age_adjusted': age_adjusted
}

print("\n6. Creating submission files for different strategies...")

for strategy_name, predictions in strategies.items():
    submission = pd.DataFrame({
        'id': test_df['id'],
        'price': predictions
    })
    
    filename = f'submission_{strategy_name}.csv'
    submission.to_csv(filename, index=False)
    
    print(f"  {filename}:")
    print(f"    Mean: ${predictions.mean():,.2f}")
    print(f"    Median: ${np.median(predictions):,.2f}")
    print(f"    Min: ${predictions.min():,.2f}")
    print(f"    Max: ${predictions.max():,.2f}")

# Create a "best guess" submission (combination of strategies)
print("\n7. Creating optimized submission...")
optimized_predictions = (factor_080 + log_predictions + capped_predictions) / 3

submission_optimized = pd.DataFrame({
    'id': test_df['id'],
    'price': optimized_predictions
})

submission_optimized.to_csv('submission_optimized.csv', index=False)

print(f"Optimized submission statistics:")
print(f"  Mean: ${optimized_predictions.mean():,.2f}")
print(f"  Median: ${np.median(optimized_predictions):,.2f}")
print(f"  Min: ${optimized_predictions.min():,.2f}")
print(f"  Max: ${optimized_predictions.max():,.2f}")

print(f"\n" + "="*60)
print("PRICE OPTIMIZATION COMPLETE!")
print("="*60)
print("Generated files:")
print("- submission_base.csv (original predictions)")
print("- submission_factor_085.csv (15% reduction)")
print("- submission_factor_080.csv (20% reduction)")
print("- submission_factor_075.csv (25% reduction)")
print("- submission_log_transform.csv (log-based reduction)")
print("- submission_capped.csv (capped high values)")
print("- submission_age_adjusted.csv (age-based reduction)")
print("- submission_optimized.csv (combined strategy)")
print("="*60)
