import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

class DiabetesPreprocessor:
    """Preprocess diabetes dataset for machine learning"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.selected_features = ['Glucose', 'BMI', 'Age', 'BloodPressure']
        
    def handle_missing_values(self, df):
        """
        Handle missing values in the dataset
        
        Args:
            df (pandas.DataFrame): Input dataframe
            
        Returns:
            pandas.DataFrame: Dataframe with handled missing values
        """
        # Create a copy to avoid modifying original data
        df_clean = df.copy()
        
        # Replace zeros with NaN for columns where zero is not valid
        # In medical data, zero values for these measurements are unrealistic
        columns_to_check = ['Glucose', 'BloodPressure', 'SkinThickness', 
                           'Insulin', 'BMI']
        
        for col in columns_to_check:
            df_clean[col] = df_clean[col].replace(0, np.nan)
        
        # Fill missing values with median (more robust to outliers)
        for col in df_clean.columns:
            if df_clean[col].isnull().sum() > 0 and col != 'Outcome':
                df_clean[col].fillna(df_clean[col].median(), inplace=True)
        
        return df_clean
    
    def select_features(self, df):
        """
        Select relevant features for the model
        
        Args:
            df (pandas.DataFrame): Input dataframe
            
        Returns:
            pandas.DataFrame: Dataframe with selected features
        """
        # Ensure all required features are present
        missing_features = [feat for feat in self.selected_features 
                          if feat not in df.columns]
        
        if missing_features:
            raise ValueError(f"Missing features: {missing_features}")
        
        return df[self.selected_features]
    
    def scale_features(self, X_train, X_test=None):
        """
        Scale features using StandardScaler
        
        Args:
            X_train (array-like): Training features
            X_test (array-like, optional): Test features
            
        Returns:
            tuple: Scaled training and test features
        """
        # Fit scaler on training data
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Scale test data if provided
        if X_test is not None:
            X_test_scaled = self.scaler.transform(X_test)
            return X_train_scaled, X_test_scaled
        
        return X_train_scaled
    
    def prepare_data(self, df, test_size=0.2, random_state=42):
        """
        Complete data preparation pipeline
        
        Args:
            df (pandas.DataFrame): Raw dataframe
            test_size (float): Proportion of test data
            random_state (int): Random seed for reproducibility
            
        Returns:
            tuple: Processed train-test split data
        """
        # Handle missing values
        df_clean = self.handle_missing_values(df)
        
        # Split features and target
        X = self.select_features(df_clean)
        y = df_clean['Outcome']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Scale features
        X_train_scaled, X_test_scaled = self.scale_features(X_train, X_test)
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def save_scaler(self, path='models/scaler.pkl'):
        """Save the fitted scaler"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.scaler, path)
    
    def load_scaler(self, path='models/scaler.pkl'):
        """Load the fitted scaler"""
        self.scaler = joblib.load(path)