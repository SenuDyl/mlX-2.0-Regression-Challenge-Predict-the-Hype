from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectPercentile, mutual_info_regression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor
from sklearn.model_selection import KFold, cross_val_score

data_path = Path("./data")
train_df = pd.read_csv(data_path/"train.csv")
test_df = pd.read_csv(data_path/"test.csv")

# print("Train Data:")
# print(train_df.head())
# print(train_df.isna().sum())

y = train_df['target']
X = train_df.drop(columns=['target'])

def feature_engineering(df):
    # df = df.copy()

    # Breakdown publication_timestamp
    df['publication_timestamp'] = pd.to_datetime(df['publication_timestamp'])
    df['release_year'] = df['publication_timestamp'].dt.year
    df['release_month'] = df['publication_timestamp'].dt.month
    df['release_day'] = df['publication_timestamp'].dt.day

    # df = df.drop(columns=['publication_timestamp'])

    # Removing text columns with high cardinality
    columns_to_drop = ['id', 'track_identifier', 'composition_label_0',
                       'composition_label_1', 'composition_label_2']
    df = df.drop(columns=columns_to_drop, errors='ignore')

    return df

def advanced_feature_engineering(df):
    df = df.copy()

    # Extract numeric weekday (0 = Monday, 6 = Sunday) for math operations
    weekday_num = df['publication_timestamp'].dt.dayofweek 

    # 2. Cyclical Encoding for Time (The "Clock Face" trick)
    # Months (1-12)
    df['month_sin'] = np.sin(2 * np.pi * df['release_month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['release_month'] / 12)
    
    # Days (1-31)
    df['day_sin'] = np.sin(2 * np.pi * df['release_day'] / 31)
    df['day_cos'] = np.cos(2 * np.pi * df['release_day'] / 31)
    
    # Weekdays (0-6)
    df['weekday_sin'] = np.sin(2 * np.pi * weekday_num / 7)
    df['weekday_cos'] = np.cos(2 * np.pi * weekday_num / 7)

    # 3. Boolean "Flag" Features (Shortcuts for XGBoost)
    # Is it released on a Friday (4), Saturday (5), or Sunday (6)?
    df['is_weekend'] = (weekday_num >= 4).astype(int)
    
    # Is it a collaboration? (More than 1 artist)
    if 'artist_count' in df.columns:
        df['is_collaboration'] = (df['artist_count'] > 1).astype(int)

    # 3. Artist popularity interaction / Collaboration flag
    # Fixed the double assignment typo here!
    df['is_collaboration'] = (df['artist_count'] > 1).astype(int)

    # 4. Major key majority
    # tonal_mode is 1 for major, 0 for minor. If the sum of the 3 tracks is >= 2, the majority is major.
    df['is_major_key_majority'] = (df[['tonal_mode_0', 'tonal_mode_1', 'tonal_mode_2']].sum(axis=1) >= 2).astype(int)

    # 4. Cross-Track Aggregations (The "Vibe" Metrics)
    # Average danceability across the first three tracks
    df['mean_rhythmic_cohesion'] = df[['rhythmic_cohesion_0', 'rhythmic_cohesion_1', 'rhythmic_cohesion_2']].mean(axis=1)
    
    # Maximum energy across the first three tracks (Is there a banger?)
    df['max_intensity'] = df[['intensity_index_0', 'intensity_index_1', 'intensity_index_2']].max(axis=1)
    
    # Total duration of the opening of the album
    df['total_front_duration'] = df[['duration_ms_0', 'duration_ms_1', 'duration_ms_2']].sum(axis=1)

    df = df.drop(columns=['release_month', 'release_day', 'publication_timestamp'], errors='ignore')  # We can drop original month/day after encoding
    
    return df

def preprocess_data(X):

    numerical_features = X.select_dtypes(include="number").columns

    ordinal_features = ["weekday_of_release",
                        "season_of_release", "lunar_phase"]

    # I want to see how many different values there are for each of these features, and if they are ordinal in nature (e.g., seasons, weekdays).
    # print("Unique values in weekday_of_release:", X['weekday_of_release'].nunique())
    # print("Unique values in season_of_release:", X['season_of_release'].nunique())
    # print("Unique values in lunar_phase:", X['lunar_phase'].nunique())
    # print("Unique values in composition_label_0:", X['composition_label_0'].nunique())

    # Imputing missing values for numerical features with median
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Imputing and encoding ordinal features using ordinal encoding (if they are ordinal) or one-hot encoding (if they are nominal)
    ordinal_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
        # ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numerical_transformer, numerical_features),
        ('ord', ordinal_transformer, ordinal_features)
    ])
    # preprocessor.fit(X)
    return preprocessor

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

print("Preprocessing data...")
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
    'tree_method': 'hist',  # Faster training
}

model = XGBRegressor(**xgb_params)

# Create a pipeline that combines preprocessing and model training
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('feature_selection', SelectPercentile(mutual_info_regression, percentile=90)),
    ('model', model)
])

# print("Training the model...")
# pipeline.fit(X, y)
# print("Model training completed.")

# Since we don't have true labels for the test set, we will use a validation test with cross validation on the training set to evaluate performance
def evaluate_model(X, y, pipeline):
    print("Performing 5-fold cross-validation...")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        pipeline,
        X,
        y,
        cv=kf,
        scoring='neg_root_mean_squared_error',
        n_jobs=1
    )
    RMSE_scores = -cv_scores
    print(f"Cross-validation RMSE scores: {RMSE_scores}")
    print(f"Mean CV RMSE: {RMSE_scores.mean():.5f} ± {RMSE_scores.std():.5f}")
    
    print("Training the model...")
    pipeline.fit(X, y)
    print("Model training completed.")

evaluate_model(X, y, pipeline)

print("Generating predictions for the test set...")
submission_preds = pipeline.predict(test_features)

submission = pd.DataFrame({
    'id': test_df['id'],
    'target': submission_preds
})

Path('out').mkdir(parents=True, exist_ok=True)
submission.to_csv('out/popularity-score-submission.csv', index=False)

print("Submission file created at 'out/popularity-score-submission.csv'")