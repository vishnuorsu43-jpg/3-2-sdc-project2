import json
import yaml
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any


def save_config(config: Dict[str, Any], path: str):
    """Save configuration to file"""
    with open(path, 'w') as f:
        if path.endswith('.json'):
            json.dump(config, f, indent=4)
        elif path.endswith('.yaml') or path.endswith('.yml'):
            yaml.dump(config, f, default_flow_style=False)
    
    print(f"Configuration saved to {path}")


def load_config(path: str) -> Dict[str, Any]:
    """Load configuration from file"""
    with open(path, 'r') as f:
        if path.endswith('.json'):
            return json.load(f)
        elif path.endswith('.yaml') or path.endswith('.yml'):
            return yaml.safe_load(f)
    
    raise ValueError("Unsupported file format. Use .json or .yaml")


def plot_feature_distributions(df: pd.DataFrame, save_path: str = None):
    """
    Plot distributions of features
    
    Args:
        df (pd.DataFrame): Input dataframe
        save_path (str): Path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()
    
    features = ['Glucose', 'BMI', 'Age', 'BloodPressure']
    
    for idx, feature in enumerate(features):
        if feature in df.columns:
            axes[idx].hist(df[feature], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
            axes[idx].set_title(f'{feature} Distribution')
            axes[idx].set_xlabel(feature)
            axes[idx].set_ylabel('Frequency')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_correlation_matrix(df: pd.DataFrame, save_path: str = None):
    """
    Plot correlation matrix of features
    
    Args:
        df (pd.DataFrame): Input dataframe
        save_path (str): Path to save the plot
    """
    # Select numerical features
    numerical_features = df.select_dtypes(include=[np.number]).columns
    
    plt.figure(figsize=(10, 8))
    correlation_matrix = df[numerical_features].corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Feature Correlation Matrix')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def create_sample_data() -> pd.DataFrame:
    """Create sample data for testing"""
    data = {
        'Pregnancies': [2, 1, 3, 0, 2],
        'Glucose': [138, 85, 183, 89, 116],
        'BloodPressure': [72, 66, 64, 66, 74],
        'SkinThickness': [35, 29, 0, 23, 0],
        'Insulin': [0, 0, 0, 94, 0],
        'BMI': [33.6, 26.6, 23.3, 28.1, 25.6],
        'DiabetesPedigreeFunction': [0.627, 0.351, 0.672, 0.167, 0.201],
        'Age': [50, 31, 32, 21, 30],
        'Outcome': [1, 0, 1, 0, 0]
    }
    
    return pd.DataFrame(data)
