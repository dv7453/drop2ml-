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
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
import joblib
import json
import logging
import traceback
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import threading
import time


def ensure_models_dir():
    """
    Create a local 'models' directory if it doesn't exist.
    
    Returns:
        str: Path to the models directory
    """
    models_dir = "models"
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
    
    # Also create jobs subdirectory
    jobs_dir = os.path.join(models_dir, "jobs")
    if not os.path.exists(jobs_dir):
        os.makedirs(jobs_dir)
    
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


def setup_job_logger(job_id):
    """
    Set up logging for a background training job.
    
    Args:
        job_id (str): Unique job identifier
        
    Returns:
        logging.Logger: Configured logger
    """
    log_path = f"models/jobs/{job_id}.log"
    
    # Create logger
    logger = logging.getLogger(f"job_{job_id}")
    logger.setLevel(logging.INFO)
    
    # Remove existing handlers to avoid duplicates
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # Create file handler
    file_handler = logging.FileHandler(log_path, mode='w')
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    return logger


def training_worker(job_id, config):
    """
    Worker function that runs the actual training in background.
    
    Args:
        job_id (str): Unique job identifier
        config (dict): Training configuration
    """
    logger = setup_job_logger(job_id)
    status_file = f"models/jobs/{job_id}.json"
    
    try:
        # Initialize status
        status = {
            'job_id': job_id,
            'status': 'running',
            'start_time': datetime.now().isoformat(),
            'progress': 0,
            'metrics': None,
            'error': None,
            'model_path': None
        }
        
        with open(status_file, 'w') as f:
            json.dump(status, f, indent=2)
        
        logger.info(f"Starting training job {job_id}")
        logger.info(f"Model type: {config['model_type']}")
        logger.info(f"Dataset shape: {config['data_shape']}")
        
        # Extract data from config
        df = config['df']
        target_column = config['target_column']
        model_type = config['model_type']
        
        # Preprocess data
        logger.info("Starting data preprocessing...")
        status['progress'] = 10
        with open(status_file, 'w') as f:
            json.dump(status, f, indent=2)
        
        X, y, transformer, label_encoder, numeric_cols, cat_cols = preprocess_features(df, target_column)
        logger.info(f"Preprocessing complete. Features shape: {X.shape}")
        
        # Split data
        logger.info("Splitting data...")
        status['progress'] = 20
        with open(status_file, 'w') as f:
            json.dump(status, f, indent=2)
        
        X_train, X_test, y_train, y_test = split_data(X, y)
        logger.info(f"Data split complete. Train: {X_train.shape}, Test: {X_test.shape}")
        
        # Initialize model
        logger.info(f"Initializing {model_type} model...")
        status['progress'] = 30
        with open(status_file, 'w') as f:
            json.dump(status, f, indent=2)
        
        if model_type == "RandomForest":
            model = RandomForestClassifier(random_state=42, n_estimators=100)
        elif model_type == "MLP":
            model = MLPClassifier(hidden_layer_sizes=(100,), max_iter=200, random_state=42)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Train model
        logger.info("Starting model training...")
        status['progress'] = 40
        with open(status_file, 'w') as f:
            json.dump(status, f, indent=2)
        
        model.fit(X_train, y_train)
        logger.info("Model training complete")
        
        # Evaluate model
        logger.info("Evaluating model...")
        status['progress'] = 80
        with open(status_file, 'w') as f:
            json.dump(status, f, indent=2)
        
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='macro')
        report = classification_report(y_test, y_pred, output_dict=True)
        
        logger.info(f"Model evaluation complete. Accuracy: {accuracy:.3f}, F1: {f1:.3f}")
        
        # Save model
        logger.info("Saving model...")
        status['progress'] = 90
        with open(status_file, 'w') as f:
            json.dump(status, f, indent=2)
        
        ensure_models_dir()
        model_path = f'models/jobs/{job_id}_model.pkl'
        save_model(model, transformer, label_encoder, model_path)
        logger.info(f"Model saved to {model_path}")
        
        # Final status update
        status.update({
            'status': 'completed',
            'progress': 100,
            'end_time': datetime.now().isoformat(),
            'metrics': {
                'accuracy': accuracy,
                'f1_score': f1,
                'classification_report': report
            },
            'model_path': model_path
        })
        
        with open(status_file, 'w') as f:
            json.dump(status, f, indent=2)
        
        logger.info(f"Job {job_id} completed successfully")
        
    except Exception as e:
        error_msg = f"Error in training job {job_id}: {str(e)}"
        logger.error(error_msg)
        logger.error(traceback.format_exc())
        
        # Update status with error
        status = {
            'job_id': job_id,
            'status': 'failed',
            'end_time': datetime.now().isoformat(),
            'progress': 0,
            'error': error_msg,
            'metrics': None,
            'model_path': None
        }
        
        with open(status_file, 'w') as f:
            json.dump(status, f, indent=2)


# Global thread pool executor
_executor = None
_active_jobs = {}

def get_thread_pool():
    """Get or create the global thread pool executor."""
    global _executor
    if _executor is None:
        _executor = ThreadPoolExecutor(max_workers=2)  # Limit concurrent training jobs
    return _executor


def run_training_async(job_id, config, callbacks=None):
    """
    Start a background training job.
    
    Args:
        job_id (str): Unique job identifier
        config (dict): Training configuration containing df, target_column, model_type
        callbacks (list): Optional list of callback functions
        
    Returns:
        concurrent.futures.Future: Future object for the training job
    """
    global _active_jobs
    
    executor = get_thread_pool()
    future = executor.submit(training_worker, job_id, config)
    
    # Store job info
    _active_jobs[job_id] = {
        'future': future,
        'start_time': datetime.now(),
        'config': config
    }
    
    return future


def get_active_jobs():
    """
    Get list of currently active training jobs.
    
    Returns:
        dict: Dictionary of active jobs
    """
    global _active_jobs
    
    # Clean up completed jobs
    completed_jobs = []
    for job_id, job_info in _active_jobs.items():
        if job_info['future'].done():
            completed_jobs.append(job_id)
    
    for job_id in completed_jobs:
        del _active_jobs[job_id]
    
    return _active_jobs.copy()


def get_job_status(job_id):
    """
    Get the current status of a training job.
    
    Args:
        job_id (str): Job identifier
        
    Returns:
        dict: Job status information
    """
    status_file = f"models/jobs/{job_id}.json"
    
    if os.path.exists(status_file):
        try:
            with open(status_file, 'r') as f:
                return json.load(f)
        except Exception:
            return None
    
    return None


def get_job_logs(job_id, tail_lines=50):
    """
    Get the latest log lines from a training job.
    
    Args:
        job_id (str): Job identifier
        tail_lines (int): Number of lines to return from end of log
        
    Returns:
        str: Log content
    """
    log_file = f"models/jobs/{job_id}.log"
    
    if os.path.exists(log_file):
        try:
            with open(log_file, 'r') as f:
                lines = f.readlines()
                return ''.join(lines[-tail_lines:]) if lines else ""
        except Exception:
            return "Error reading log file"
    
    return "Log file not found"


def cleanup_old_jobs(max_age_hours=24):
    """
    Clean up old job files.
    
    Args:
        max_age_hours (int): Maximum age in hours before cleanup
    """
    jobs_dir = "models/jobs"
    if not os.path.exists(jobs_dir):
        return
    
    cutoff_time = time.time() - (max_age_hours * 3600)
    
    for filename in os.listdir(jobs_dir):
        filepath = os.path.join(jobs_dir, filename)
        if os.path.isfile(filepath):
            file_time = os.path.getmtime(filepath)
            if file_time < cutoff_time:
                try:
                    os.remove(filepath)
                except Exception:
                    pass  # Ignore cleanup errors