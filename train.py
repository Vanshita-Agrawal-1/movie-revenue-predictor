import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

print('1. Loading dataset...')
df = pd.read_csv('tmdb_5000_movies.csv')

print('2. Preprocessing data...')
# Clean missing/zero values
df = df.dropna(
    subset=['budget', 'revenue', 'runtime', 'vote_average', 'release_date']
)
df = df[(df['budget'] > 10000) & (df['revenue'] > 10000)]

# Extract release timing features
df['release_date'] = pd.to_datetime(df['release_date'])
df['release_year'] = df['release_date'].dt.year
df['release_month'] = df['release_date'].dt.month

# Feature matrix (X) and target variable (y)
features = [
    'budget',
    'popularity',
    'runtime',
    'release_year',
    'release_month',
    'vote_count',
]
X = df[features]
y = df['revenue']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print('3. Training Machine Learning model...')
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print('4. Saving model to model.pkl...')
joblib.dump(model, 'model.pkl')

print('✅ Success! model.pkl has been created and saved.')