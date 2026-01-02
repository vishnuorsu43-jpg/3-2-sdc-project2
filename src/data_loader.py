import pandas as pd
import numpy as np
import os

class DataLoader:
    """Load and prepare the diabetes dataset"""
    
    def __init__(self, data_path=None):
        """
        Initialize DataLoader
        
        Args:
            data_path (str): Path to the diabetes dataset
        """
        if data_path is None:
            # Default path
            self.data_path = os.path.join('data', 'diabetes.csv')
        else:
            self.data_path = data_path
        
        # Column names based on the dataset description
        self.columns = [
            'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
            'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome'
        ]
    
    def load_data(self):
        """
        Load the diabetes dataset
        
        Returns:
            pandas.DataFrame: Loaded dataset
        """
        try:
            # Load data with column names
            df = pd.read_csv(self.data_path)
            
            # If the CSV doesn't have headers, add them
            if df.shape[1] == len(self.columns):
                df.columns = self.columns
            
            return df
        
        except FileNotFoundError:
            print(f"File not found at {self.data_path}")
            
            # Create sample data from the provided dataset details
            print("Creating sample data from provided details...")
            data = [
                [6,148,72,35,0,33.6,0.627,50,1],
                [1,85,66,29,0,26.6,0.351,31,0],
                [8,183,64,0,0,23.3,0.672,32,1],
                [1,89,66,23,94,28.1,0.167,21,0],
                [0,137,40,35,168,43.1,2.288,33,1],
                [5,116,74,0,0,25.6,0.201,30,0],
                [3,78,50,32,88,31,0.248,26,1],
                [10,115,0,0,0,35.3,0.134,29,0],
                [2,197,70,45,543,30.5,0.158,53,1],
                [8,125,96,0,0,0,0.232,54,1]
            ]
            
            df = pd.DataFrame(data, columns=self.columns)
            
            # Save the sample data
            os.makedirs('data', exist_ok=True)
            df.to_csv(self.data_path, index=False)
            
            return df
    
    def get_data_info(self, df):
        """
        Get basic information about the dataset
        
        Args:
            df (pandas.DataFrame): Input dataframe
            
        Returns:
            dict: Dictionary containing dataset information
        """
        info = {
            'shape': df.shape,
            'columns': list(df.columns),
            'dtypes': df.dtypes.to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'description': df.describe().to_dict()
        }
        return info
    
    def split_features_target(self, df, target_col='Outcome'):
        """
        Split dataset into features and target
        
        Args:
            df (pandas.DataFrame): Input dataframe
            target_col (str): Name of the target column
            
        Returns:
            tuple: (features, target)
        """
        X = df.drop(target_col, axis=1)
        y = df[target_col]
        
        return X, y