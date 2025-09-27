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