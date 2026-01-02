import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from config.settings import MEDICAL_THRESHOLDS

class FeatureEngineer:
    """Handle feature engineering tasks"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_names = None
    
    def create_risk_features(self, df):
        """Create additional risk features based on medical thresholds"""
        df_engineered = df.copy()
        
        # Binary risk indicators
        df_engineered['High_Glucose'] = (df_engineered['Glucose'] > MEDICAL_THRESHOLDS['glucose']).astype(int)
        df_engineered['High_BMI'] = (df_engineered['BMI'] > MEDICAL_THRESHOLDS['bmi']).astype(int)
        df_engineered['High_BP'] = (df_engineered['BloodPressure'] > MEDICAL_THRESHOLDS['blood_pressure']).astype(int)
        df_engineered['Age_45_Plus'] = (df_engineered['Age'] > 45).astype(int)
        
        # Risk score (simple weighted sum)
        df_engineered['Risk_Score'] = (
            df_engineered['High_Glucose'] * 3 +
            df_engineered['High_BMI'] * 2 +
            df_engineered['High_BP'] * 1 +
            df_engineered['Age_45_Plus'] * 1
        )
        
        return df_engineered
    
    def scale_features(self, X_train, X_test=None):
        """Scale features using StandardScaler"""
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        if X_test is not None:
            X_test_scaled = self.scaler.transform(X_test)
            return X_train_scaled, X_test_scaled
        
        return X_train_scaled
    
    def get_feature_statistics(self, df, features):
        """Calculate statistics for features"""
        stats = {}
        for feature in features:
            stats[feature] = {
                'mean': df[feature].mean(),
                'median': df[feature].median(),
                'std': df[feature].std(),
                'min': df[feature].min(),
                'max': df[feature].max()
            }
        return stats