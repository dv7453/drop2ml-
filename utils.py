"""
Utility functions for data preprocessing, model training, and persistence.
"""

import os
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import joblib


def ensure_models_dir():
    """
    Create a local 'models' directory if it doesn't exist.
    
    Returns:
        str: Path to the models directory
    """
    models_dir = "models"
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
    return models_dir


def preprocess_features(df, target):
    """
    Preprocess features by detecting column types and applying appropriate transformations.
    
    Args:
        df (pd.DataFrame): Input dataframe
        target (str): Target column name
        
    Returns:
        tuple: (X, y, transformer, label_encoder, numeric_cols, cat_cols)
    """
    # Separate features and target
    X_df = df.drop(columns=[target])
    y = df[target]
    
    # Detect numeric and categorical columns
    numeric_cols = X_df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Create preprocessing pipelines
    preprocessors = []
    
    if numeric_cols:
        numeric_transformer = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        preprocessors.append(('num', numeric_transformer, numeric_cols))
    
    if cat_cols:
        categorical_transformer = Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        preprocessors.append(('cat', categorical_transformer, cat_cols))
    
    # Create column transformer
    if preprocessors:
        transformer = ColumnTransformer(
            transformers=preprocessors,
            remainder='drop'
        )
    else:
        raise ValueError("No valid columns found for preprocessing")
    
    # Fit and transform features
    X = transformer.fit_transform(X_df)
    
    # Handle target encoding
    label_encoder = None
    if y.dtype == 'object' or y.dtype.name == 'category':
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y)
    
    return X, y, transformer, label_encoder, numeric_cols, cat_cols


def split_data(X, y, test_size=0.2, stratify=True):
    """
    Split data into training and testing sets.
    
    Args:
        X: Features
        y: Target
        test_size (float): Proportion of test set
        stratify (bool): Whether to stratify split
        
    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    stratify_param = y if stratify else None
    
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=42,
            stratify=stratify_param
        )
    except ValueError:
        # If stratification fails (e.g., not enough samples per class), split without stratification
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=42
        )
    
    return X_train, X_test, y_train, y_test


def save_model(model, transformer, label_encoder, path):
    """
    Save model, transformer, and label encoder to a file.
    
    Args:
        model: Trained model
        transformer: Fitted preprocessing transformer
        label_encoder: Label encoder (can be None)
        path (str): Path to save the model
    """
    model_data = {
        'model': model,
        'transformer': transformer,
        'label_encoder': label_encoder
    }
    
    joblib.dump(model_data, path)


def load_model(path):
    """
    Load model, transformer, and label encoder from a file.
    
    Args:
        path (str): Path to the saved model
        
    Returns:
        tuple: (model, transformer, label_encoder)
    """
    model_data = joblib.load(path)
    return model_data['model'], model_data['transformer'], model_data['label_encoder']