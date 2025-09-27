"""
Drop2ML — AutoML MVP
A Streamlit application for exploratory data analysis and machine learning.
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pandas.plotting import scatter_matrix
import warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay
import utils
import utils_subprocess
import utils_log
import utils_db
import notebook_generator
import io
import joblib
import time
from datetime import datetime
import os
import json

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Drop2ML — AutoML MVP",
    page_icon="🤖",
    layout="wide"
)

@st.cache_data
def load_data(file):
    """
    Load CSV data with caching for better performance.
    
    Args:
        file: Uploaded file object
        
    Returns:
        pd.DataFrame: Loaded dataframe
    """
    try:
        return pd.read_csv(file, low_memory=False)
    except Exception as e:
        st.error(f"Error reading CSV file: {str(e)}")
        return None

def create_histogram(df, column):
    """
    Create a histogram for a numeric column.
    
    Args:
        df (pd.DataFrame): Input dataframe
        column (str): Column name
        
    Returns:
        matplotlib.figure.Figure: Histogram figure
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df[column].dropna(), bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    ax.set_title(f'Distribution of {column}')
    ax.set_xlabel(column)
    ax.set_ylabel('Frequency')
    ax.grid(True, alpha=0.3)
    return fig

def create_correlation_heatmap(df):
    """
    Create a correlation heatmap for numeric columns.
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        matplotlib.figure.Figure: Heatmap figure
    """
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.empty:
        return None
    
    correlation_matrix = numeric_df.corr()
    
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(
        correlation_matrix, 
        annot=True, 
        cmap='coolwarm', 
        center=0,
        square=True,
        fmt='.2f',
        cbar_kws={"shrink": .8},
        ax=ax
    )
    ax.set_title('Correlation Heatmap')
    return fig

def create_scatter_matrix(df):
    """
    Create a scatter matrix for numeric columns.
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        matplotlib.figure.Figure: Scatter matrix figure
    """
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.empty or len(numeric_df.columns) < 2:
        return None
    
    fig, axes = plt.subplots(figsize=(15, 12))
    scatter_matrix(numeric_df, alpha=0.6, figsize=(15, 12), diagonal='hist')
    plt.suptitle('Scatter Matrix Plot', y=0.95)
    return plt.gcf()

def start_training_job(df, target_column, model_type):
    """
    Start a subprocess-based training job.
    
    Args:
        df (pd.DataFrame): Input dataframe
        target_column (str): Target column name
        model_type (str): Type of model to train
        
    Returns:
        str: Job ID
    """
    # Generate unique job ID
    job_id = f"train_{int(time.time())}_{model_type.lower()}"
    
    try:
        # Initialize database if it doesn't exist
        utils_db.init_db()
        
        # Start subprocess
        process, config_file = utils_subprocess.start_training_subprocess(
            job_id, df, target_column, model_type
        )
        
        # Record job in database
        utils_db.upsert_job(
            job_id=job_id,
            status='running',
            model_type=model_type,
            target_column=target_column,
            start_time=datetime.now().isoformat(),
            data_shape=df.shape
        )
        
        return job_id
        
    except Exception as e:
        # Record failed job
        utils_db.upsert_job(
            job_id=job_id,
            status='failed',
            model_type=model_type,
            target_column=target_column,
            error=str(e),
            data_shape=df.shape
        )
        raise e


def display_job_status(job_id):
    """
    Display the status of a training job with real-time updates.
    
    Args:
        job_id (str): Job identifier
    """
    # Try to get status from JSON file first, then database
    status = get_job_status_from_file(job_id)
    if not status:
        status = utils_db.get_job(job_id)
    
    if status is None:
        st.error("Job status not found")
        return
    
    # Display job header
    st.subheader(f"🚀 Training Job: {job_id}")
    
    # Status indicator with process info
    process_info = utils_subprocess.get_job_process_info(job_id)
    
    if status.get('status') == 'running':
        st.info("🏃 Job is currently running...")
        if process_info:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.text(f"PID: {process_info['pid']}")
            with col2:
                st.text(f"CPU: {process_info['cpu_percent']:.1f}%")
            with col3:
                st.text(f"Memory: {process_info['memory_mb']:.1f} MB")
    elif status.get('status') == 'completed':
        st.success("✅ Job completed successfully!")
    elif status.get('status') == 'failed':
        st.error("❌ Job failed")
    elif status.get('status') == 'cancelled':
        st.warning("⚠️ Job was cancelled")
    
    # Progress bar
    if status.get('progress') is not None:
        progress = status['progress'] / 100.0
        st.progress(progress)
        st.text(f"Progress: {status['progress']}%")
    
    # Current message
    if status.get('message'):
        st.text(f"Status: {status['message']}")
    
    # Time information
    col1, col2 = st.columns(2)
    with col1:
        st.text(f"Started: {status.get('start_time', 'N/A')}")
    with col2:
        if status.get('end_time'):
            st.text(f"Ended: {status['end_time']}")
    
    # Cancel button for running jobs
    if status.get('status') == 'running':
        if st.button(f"❌ Cancel Job {job_id}", type="secondary"):
            if utils_subprocess.cancel_job(job_id):
                st.success("Cancellation signal sent!")
                st.rerun()
            else:
                st.error("Failed to cancel job")
    
    # Show error if failed
    if status.get('status') == 'failed' and status.get('error'):
        st.error(f"Error: {status['error']}")
    
    # Show metrics if completed
    if status.get('status') == 'completed' and status.get('metrics'):
        metrics = status['metrics']
        
        st.subheader("📊 Model Performance")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Accuracy", f"{metrics['accuracy']:.3f}")
        with col2:
            st.metric("F1 Score (Macro)", f"{metrics['f1_score']:.3f}")
        
        # Classification report
        with st.expander("📋 Detailed Classification Report"):
            st.json(metrics['classification_report'])
        
        # Model download and notebook export
        if status.get('model_path') and os.path.exists(status['model_path']):
            st.subheader("💾 Download Trained Model & Notebook")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Model File**")
                try:
                    with open(status['model_path'], 'rb') as f:
                        model_bytes = f.read()
                    
                    st.download_button(
                        label="📥 Download Model",
                        data=model_bytes,
                        file_name=f"{job_id}_model.pkl",
                        mime="application/octet-stream",
                        help="Download the trained model for use in production"
                    )
                    
                except Exception as e:
                    st.error(f"Error preparing model download: {str(e)}")
            
            with col2:
                st.write("**Jupyter Notebook**")
                try:
                    # Generate notebook for this job
                    notebook_path = generate_inference_notebook(job_id, status)
                    
                    if notebook_path and os.path.exists(notebook_path):
                        with open(notebook_path, 'rb') as f:
                            notebook_bytes = f.read()
                        
                        st.download_button(
                            label="📓 Download Notebook",
                            data=notebook_bytes,
                            file_name=f"{job_id}_inference.ipynb",
                            mime="application/octet-stream",
                            help="Download Jupyter notebook with inference code"
                        )
                    else:
                        st.error("Failed to generate notebook")
                        
                except Exception as e:
                    st.error(f"Error generating notebook: {str(e)}")
            
            st.info("💡 The model file includes the preprocessing pipeline. The notebook contains ready-to-run inference code.")


def generate_inference_notebook(job_id, status):
    """
    Generate a Jupyter notebook for model inference.
    
    Args:
        job_id (str): Training job ID
        status (dict): Job status information
        
    Returns:
        str: Path to generated notebook or None if failed
    """
    try:
        # Load the trained model to extract components
        model_path = status.get('model_path')
        if not model_path or not os.path.exists(model_path):
            return None
        
        # Load model data
        model_data = joblib.load(model_path)
        
        # Get training metadata
        metadata = model_data.get('training_metadata', {})
        target_column = metadata.get('target_column')
        model_type = metadata.get('model_type')
        
        if not target_column:
            return None
        
        # Find the original CSV file
        csv_path = f"models/jobs/{job_id}_data.csv"
        if not os.path.exists(csv_path):
            return None
        
        # Create artifact files for notebook
        artifacts = notebook_generator.create_model_artifacts(
            job_id, model_data, csv_path, target_column
        )
        
        # Generate notebook
        notebook_path = f"models/jobs/{job_id}_inference.ipynb"
        
        notebook_generator.generate_notebook(
            csv_path=csv_path,
            target_column=target_column,
            transformer_path=artifacts['transformer_path'],
            model_path=artifacts['model_path'],
            label_encoder_path=artifacts['label_encoder_path'],
            output_path=notebook_path,
            job_id=job_id,
            model_type=model_type,
            metrics=status.get('metrics')
        )
        
        return notebook_path
        
    except Exception as e:
        print(f"Error generating notebook: {e}")
        return None


def get_job_status_from_file(job_id):
    """
    Get job status from JSON status file.
    
    Args:
        job_id (str): Job identifier
        
    Returns:
        dict: Job status or None
    """
    status_file = f"models/jobs/{job_id}.json"
    
    if os.path.exists(status_file):
        try:
            with open(status_file, 'r') as f:
                return json.load(f)
        except Exception:
            return None
    
    return None


def display_active_jobs():
    """Display a summary of all active training jobs."""
    active_jobs = utils_subprocess.get_active_subprocess_jobs()
    
    if active_jobs:
        st.sidebar.subheader("🔄 Active Jobs")
        
        for job_id in active_jobs:
            status = get_job_status_from_file(job_id)
            if status:
                status_icon = "🏃" if status.get('status') == 'running' else "⏸️"
                progress = status.get('progress', 0)
                st.sidebar.text(f"{status_icon} {job_id[:15]}... ({progress}%)")
    
    # Show recent jobs from database
    recent_jobs = utils_db.get_jobs(limit=5)
    if recent_jobs:
        st.sidebar.subheader("📋 Recent Jobs")
        for job in recent_jobs:
            status_icon = {
                'running': '🏃',
                'completed': '✅', 
                'failed': '❌',
                'cancelled': '⚠️'
            }.get(job['status'], '❓')
            st.sidebar.text(f"{status_icon} {job['job_id'][:15]}...")
    
    # Cleanup old jobs periodically
    if st.sidebar.button("🧹 Cleanup Old Jobs"):
        cleaned_files = 0
        cleaned_db = utils_db.cleanup_old_jobs()
        
        # Also cleanup temp files
        jobs_dir = "models/jobs"
        if os.path.exists(jobs_dir):
            for filename in os.listdir(jobs_dir):
                if filename.endswith(('_data.csv', '_config.json', '_checkpoint.pkl')):
                    try:
                        filepath = os.path.join(jobs_dir, filename)
                        file_age = time.time() - os.path.getmtime(filepath)
                        if file_age > 24 * 3600:  # 24 hours
                            os.remove(filepath)
                            cleaned_files += 1
                    except Exception:
                        pass
        
        st.sidebar.success(f"Cleaned {cleaned_db} DB records, {cleaned_files} temp files!")


def display_job_logs(job_id):
    """
    Display real-time logs for a training job.
    
    Args:
        job_id (str): Job identifier
    """
    st.subheader("📜 Training Logs")
    
    log_file = f"models/jobs/{job_id}.log"
    
    # Log statistics
    log_stats = utils_log.get_log_stats(log_file)
    
    if log_stats['exists']:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.text(f"Size: {log_stats['size_mb']:.2f} MB")
        with col2:
            st.text(f"Lines: {log_stats['line_count']}")
        with col3:
            if log_stats['last_modified']:
                mod_time = datetime.fromtimestamp(log_stats['last_modified'])
                st.text(f"Updated: {mod_time.strftime('%H:%M:%S')}")
    
    # Log container
    log_container = st.container()
    
    with log_container:
        logs = utils_log.tail_file(log_file, n_lines=30)
        
        if logs:
            st.code(logs, language="text")
        else:
            st.text("No logs available yet...")
    
    # Auto-refresh option
    if st.button("🔄 Refresh Logs"):
        st.rerun()

def main():
    """Main application function."""
    
    # App title
    st.title("🤖 Drop2ML — AutoML MVP")
    st.markdown("Upload your CSV file to explore your data and get insights!")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type="csv",
        help="Upload a CSV file to get started with data exploration"
    )
    
    if uploaded_file is not None:
        # Load data
        with st.spinner("Loading data..."):
            df = load_data(uploaded_file)
        
        if df is not None:
            st.success(f"Successfully loaded dataset with {len(df)} rows and {len(df.columns)} columns!")
            
            # Display basic info
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Rows", len(df))
            with col2:
                st.metric("Columns", len(df.columns))
            with col3:
                st.metric("Missing Values", df.isnull().sum().sum())
            
            # Display dataframe head
            st.subheader("📊 Data Preview")
            st.dataframe(df.head(), use_container_width=True)
            
            # Target column selection
            st.subheader("🎯 Target Column Selection")
            target_column = st.selectbox(
                "Select your target column for prediction:",
                options=df.columns.tolist(),
                help="Choose the column you want to predict"
            )
            
            if target_column:
                st.info(f"Selected target column: **{target_column}**")
                
                # Show target column statistics
                if df[target_column].dtype in ['int64', 'float64']:
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Mean", f"{df[target_column].mean():.2f}")
                    with col2:
                        st.metric("Std", f"{df[target_column].std():.2f}")
                    with col3:
                        st.metric("Min", f"{df[target_column].min():.2f}")
                    with col4:
                        st.metric("Max", f"{df[target_column].max():.2f}")
                else:
                    st.write(f"**Unique values in {target_column}:** {df[target_column].nunique()}")
            
            # Training Section in Sidebar
            st.sidebar.header("🤖 Model Training")
            
            # Initialize session state for training jobs
            if 'current_job_id' not in st.session_state:
                st.session_state.current_job_id = None
            if 'job_history' not in st.session_state:
                st.session_state.job_history = []
            
            # Display active jobs
            display_active_jobs()
            
            # Model selection
            model_type = st.sidebar.selectbox(
                "Choose Model:",
                ["RandomForest", "MLP"],
                help="Select the type of machine learning model to train"
            )
            
            # Train button
            if st.sidebar.button("🚀 Start Background Training", type="primary"):
                if target_column:
                    try:
                        # Check if target has enough unique values
                        unique_targets = df[target_column].nunique()
                        if unique_targets < 2:
                            st.error("Target column must have at least 2 unique values for classification.")
                        elif len(df) < 10:
                            st.error("Dataset must have at least 10 rows for training.")
                        else:
                            # Start background training job
                            job_id = start_training_job(df, target_column, model_type)
                            st.session_state.current_job_id = job_id
                            st.session_state.job_history.append(job_id)
                            st.success(f"🚀 Started training job: {job_id}")
                            st.rerun()
                    except Exception as e:
                        st.error(f"Error starting training job: {str(e)}")
                else:
                    st.error("Please select a target column first.")
            
            # Job selection dropdown for viewing results
            if st.session_state.job_history:
                st.sidebar.subheader("📋 Job History")
                selected_job = st.sidebar.selectbox(
                    "Select job to view:",
                    options=st.session_state.job_history,
                    index=len(st.session_state.job_history) - 1 if st.session_state.job_history else 0,
                    help="Select a training job to view its status and results"
                )
                
                if selected_job:
                    st.session_state.current_job_id = selected_job
            
            # Auto-refresh for active jobs
            if st.session_state.current_job_id:
                job_status = get_job_status_from_file(st.session_state.current_job_id)
                if job_status and job_status.get('status') == 'running':
                    # Manual refresh button for running jobs
                    if st.sidebar.button("🔄 Refresh Status"):
                        st.rerun()
                    
                    # Show auto-refresh info
                    st.sidebar.info("💡 Click 'Refresh Status' to update job progress")
            
            # Display current job status and results
            if st.session_state.current_job_id:
                st.markdown("---")
                display_job_status(st.session_state.current_job_id)
                
                # Show logs in an expander
                with st.expander("� View Training Logs", expanded=False):
                    display_job_logs(st.session_state.current_job_id)
            
            # Numeric columns analysis
            numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
            
            if numeric_columns:
                st.subheader("📈 Numeric Columns Distribution")
                st.info(f"Found {len(numeric_columns)} numeric columns")
                
                # Create histograms for each numeric column
                for column in numeric_columns:
                    st.write(f"**Distribution of {column}**")
                    try:
                        fig = create_histogram(df, column)
                        st.pyplot(fig)
                        plt.close(fig)  # Close figure to free memory
                    except Exception as e:
                        st.error(f"Error creating histogram for {column}: {str(e)}")
                
                # Scatter matrix (only if <= 10 numeric columns)
                if len(numeric_columns) <= 10 and len(numeric_columns) >= 2:
                    st.subheader("🔍 Scatter Matrix")
                    try:
                        with st.spinner("Generating scatter matrix..."):
                            fig = create_scatter_matrix(df)
                            if fig:
                                st.pyplot(fig)
                                plt.close(fig)
                    except Exception as e:
                        st.error(f"Error creating scatter matrix: {str(e)}")
                elif len(numeric_columns) > 10:
                    st.info("Scatter matrix not displayed (more than 10 numeric columns). Consider selecting fewer columns for visualization.")
                
                # Correlation heatmap
                if len(numeric_columns) >= 2:
                    st.subheader("🔥 Correlation Heatmap")
                    try:
                        with st.spinner("Generating correlation heatmap..."):
                            fig = create_correlation_heatmap(df)
                            if fig:
                                st.pyplot(fig)
                                plt.close(fig)
                    except Exception as e:
                        st.error(f"Error creating correlation heatmap: {str(e)}")
            else:
                st.warning("No numeric columns found in the dataset for distribution analysis.")
            
            # Data quality insights
            st.subheader("🔍 Data Quality Insights")
            
            # Missing values analysis
            missing_data = df.isnull().sum()
            if missing_data.sum() > 0:
                st.write("**Columns with missing values:**")
                missing_df = pd.DataFrame({
                    'Column': missing_data.index,
                    'Missing Count': missing_data.values,
                    'Missing Percentage': (missing_data.values / len(df) * 100).round(2)
                })
                missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values('Missing Count', ascending=False)
                st.dataframe(missing_df, use_container_width=True)
            else:
                st.success("✅ No missing values found in the dataset!")
            
            # Data types summary
            st.write("**Data Types Summary:**")
            dtype_df = pd.DataFrame({
                'Column': df.columns,
                'Data Type': df.dtypes.astype(str),
                'Unique Values': [df[col].nunique() for col in df.columns],
                'Sample Value': [str(df[col].iloc[0]) if len(df) > 0 else 'N/A' for col in df.columns]
            })
            st.dataframe(dtype_df, use_container_width=True)
            
    else:
        st.info("👆 Please upload a CSV file to get started!")
        
        # Show example of what to expect
        st.markdown("""
        ### What you'll get after uploading your CSV:
        - 📊 **Data Preview**: See the first few rows of your data
        - 🎯 **Target Selection**: Choose which column to predict
        - 📈 **Distribution Analysis**: Histograms for all numeric columns
        - 🔍 **Scatter Matrix**: Relationships between numeric variables (if ≤10 columns)
        - 🔥 **Correlation Heatmap**: See how variables correlate with each other
        - 🔍 **Data Quality Report**: Missing values and data type analysis
        """)

if __name__ == "__main__":
    main()