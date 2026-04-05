from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectPercentile, mutual_info_regression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor
from sklearn.model_selection import KFold, cross_validate

# 1. Data Loading
data_path = Path("./data")
train_df = pd.read_csv(data_path/"train.csv")
test_df = pd.read_csv(data_path/"test.csv")

# 2. EDA
# print("Train Data:")
# print(train_df.head())
# print(train_df.isna().sum())

y = train_df['target']
X = train_df.drop(columns=['target'])

# 3. Feature Engineering
def feature_engineering(df):
    df = df.copy()

    # Breakdown publication_timestamp
    df['publication_timestamp'] = pd.to_datetime(df['publication_timestamp'])
    df['release_year'] = df['publication_timestamp'].dt.year
    df['release_month'] = df['publication_timestamp'].dt.month
    df['release_day'] = df['publication_timestamp'].dt.day

    # Removing text columns with high cardinality
    columns_to_drop = ['id', 'track_identifier', 'composition_label_0',
                       'composition_label_1', 'composition_label_2']
    df = df.drop(columns=columns_to_drop, errors='ignore')

    return df

# 4. Advanced Feature Engineering
def advanced_feature_engineering(df):
    df = df.copy()

    # Extract numeric weekday (0 = Monday, 6 = Sunday)
    weekday_num = df['publication_timestamp'].dt.dayofweek

    # 2. Cyclical Encoding for Time-Based Features
    # Months (1-12)
    df['month_sin'] = np.sin(2 * np.pi * df['release_month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['release_month'] / 12)

    # Days (1-31)
    df['day_sin'] = np.sin(2 * np.pi * df['release_day'] / 31)
    df['day_cos'] = np.cos(2 * np.pi * df['release_day'] / 31)

    # Weekdays (0-6)
    df['weekday_sin'] = np.sin(2 * np.pi * weekday_num / 7)
    df['weekday_cos'] = np.cos(2 * np.pi * weekday_num / 7)

    # 3. Boolean "Flag" Features
    df['is_weekend'] = (weekday_num >= 4).astype(int)

    # Is it a collaboration? (More than 1 artist)
    if 'artist_count' in df.columns:
        df['is_collaboration'] = (df['artist_count'] > 1).astype(int)

    # 4. Major key majority
    # tonal_mode is 1 for major, 0 for minor. If the sum of the 3 tracks is >= 2, the majority is major.
    df['is_major_key_majority'] = (
        df[['tonal_mode_0', 'tonal_mode_1', 'tonal_mode_2']].sum(axis=1) >= 2).astype(int)

    # 4. Cross-Track Aggregations
    # Average danceability across the first three tracks
    df['mean_rhythmic_cohesion'] = df[['rhythmic_cohesion_0',
                                       'rhythmic_cohesion_1', 'rhythmic_cohesion_2']].mean(axis=1)

    # Maximum energy across the first three tracks
    df['max_intensity'] = df[['intensity_index_0',
                              'intensity_index_1', 'intensity_index_2']].max(axis=1)

    # Total duration of the opening of the album
    df['total_front_duration'] = df[['duration_ms_0',
                                     'duration_ms_1', 'duration_ms_2']].sum(axis=1)

    df = df.drop(columns=['release_month', 'release_day',
                 'publication_timestamp'], errors='ignore')

    return df

# 5. Preprocessing
def preprocess_data(X):

    numerical_features = X.select_dtypes(include="number").columns

    cat_feature_names = ["weekday_of_release",
                         "season_of_release", "lunar_phase"]

    # I want to see how many different values there are for each of these features, and if they are ordinal in nature
    # print("Unique values in weekday_of_release:", X['weekday_of_release'].nunique())
    # print("Unique values in season_of_release:", X['season_of_release'].nunique())
    # print("Unique values in lunar_phase:", X['lunar_phase'].nunique())
    # print("Unique values in composition_label_0:", X['composition_label_0'].nunique())

    # Imputing missing values for numerical features with median
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Imputing and encoding categorical features with most frequent value and one-hot encoding
    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', cat_transformer, cat_feature_names)
    ])
    return preprocessor

# 6. Feature Selection using Mutual Information
def cal_mutual_info(X, y):
    print("Calculating mutual information scores...")
    preprocessor = preprocess_data(X)
    X_processed = preprocessor.fit_transform(X)
    mi_scores = mutual_info_regression(X_processed, y)
    feature_names = preprocessor.get_feature_names_out()
    mi_df = pd.DataFrame({'feature': feature_names, 'mutual_info': mi_scores})
    mi_df = mi_df.sort_values(by='mutual_info', ascending=False)

    print("Mutual Information Scores:")
    print(mi_df)
    return mi_df


print("Preprocessing and feature engineering...")
X = feature_engineering(X)
X = advanced_feature_engineering(X)

test_features = feature_engineering(test_df)
test_features = advanced_feature_engineering(test_features)

preprocessor = preprocess_data(X)
print("Data preprocessing completed.")

# mi_df = cal_mutual_info(X, y)

# Define XGBoost model and parameters
xgb_params = {
    'n_estimators': 1000,
    'learning_rate': 0.05,
    'max_depth': 8,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_weight': 5,
    'n_jobs': -1,
    'eval_metric': 'rmse',
    'objective': 'reg:squarederror',
    'random_state': 42,
    'tree_method': 'hist',
}

# Define RF model parameters
rf_params = {
    'n_estimators': 300,
    'max_depth': 15,
    'min_samples_leaf': 5,
    'min_samples_split': 10,
    'max_features': 'sqrt',
    'random_state': 42,
}

# Define models
rf_model = RandomForestRegressor(**rf_params)
xgb_model = XGBRegressor(**xgb_params)


def build_pipeline(model, X):
    preprocessor = preprocess_data(X)

    return Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('feature_selection', SelectPercentile(
            mutual_info_regression, percentile=90)),
        ('model', model)
    ])


pipelines = {
    'XGBoost': build_pipeline(xgb_model, X),
    'RandomForest': build_pipeline(rf_model, X)
}


# 7. Model Evaluation and Selection
def evaluate_models(X, y, pipelines):
    print("Performing 5-fold cross-validation for all models...")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    # Define multiple scoring metrics
    scoring = {
        'RMSE': 'neg_root_mean_squared_error',
        'MAE': 'neg_mean_absolute_error',
        'R2': 'r2'
    }

    results = []
    best_model_name = None
    best_rmse = np.inf

    for model_name, pipeline in pipelines.items():
        print(f"\nEvaluating {model_name}...")
        cv_scores = cross_validate(
            pipeline,
            X,
            y,
            cv=kf,
            scoring=scoring,
            n_jobs=1,
            return_train_score=False
        )

        rmse_scores = -cv_scores['test_RMSE']
        mae_scores = -cv_scores['test_MAE']
        r2_scores = cv_scores['test_R2']

        model_result = {
            'Model': model_name,
            'RMSE': rmse_scores.mean(),
            'MAE': mae_scores.mean(),
            'R2': r2_scores.mean(),
            'RMSE_STD': rmse_scores.std()
        }
        results.append(model_result)

        print(f"RMSE: {rmse_scores.mean():.5f} ± {rmse_scores.std():.5f}")
        print(f"MAE : {mae_scores.mean():.5f}")
        print(f"R2  : {r2_scores.mean():.5f}")

        if model_result['RMSE'] < best_rmse:
            best_rmse = model_result['RMSE']
            best_model_name = model_name

    results_df = pd.DataFrame(results).sort_values(by='RMSE', ascending=True)
    print("\nModel comparison (sorted by RMSE):")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    best_pipeline = clone(pipelines[best_model_name])
    print(f"\nTraining best model on full training data: {best_model_name}")
    best_pipeline.fit(X, y)
    print("Best model training completed.")

    return best_model_name, best_pipeline, results_df

# 8. Final Predictions and Submission
best_model_name, best_pipeline, comparison_df = evaluate_models(
    X, y, pipelines)

print("Generating predictions for the test set...")
submission_preds = best_pipeline.predict(test_features)

submission = pd.DataFrame({
    'id': test_df['id'],
    'target': submission_preds
})

Path('out').mkdir(parents=True, exist_ok=True)
submission.to_csv('submission_210364F.csv', index=False)

print(f"Best model selected: {best_model_name}")
print("Submission file created at 'submission_210364F.csv'")
