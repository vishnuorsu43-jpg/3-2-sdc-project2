import numpy as np
import pandas as pd
import joblib
from typing import Dict, List, Union

class DiabetesPredictor:
    """Make predictions using trained diabetes model"""
    
    def __init__(self, model_path='models/diabetes_model.pkl', 
                 scaler_path='models/scaler.pkl'):
        """
        Initialize predictor with trained model and scaler
        
        Args:
            model_path (str): Path to trained model
            scaler_path (str): Path to fitted scaler
        """
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.feature_names = ['Glucose', 'BMI', 'Age', 'BloodPressure']
    
    def prepare_input(self, input_data: Dict[str, float]) -> np.ndarray:
        """
        Prepare input data for prediction
        
        Args:
            input_data (dict): Dictionary with feature values
            
        Returns:
            numpy.ndarray: Prepared input array
        """
        # Create DataFrame from input data
        df_input = pd.DataFrame([input_data])
        
        # Ensure all required features are present
        missing_features = [feat for feat in self.feature_names 
                          if feat not in df_input.columns]
        if missing_features:
            raise ValueError(f"Missing features: {missing_features}")
        
        # Select and order features
        X = df_input[self.feature_names]
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        return X_scaled
    
    def predict(self, input_data: Dict[str, float]) -> Dict[str, Union[int, float]]:
        """
        Make prediction for input data
        
        Args:
            input_data (dict): Dictionary with feature values
            
        Returns:
            dict: Prediction results with probabilities
        """
        try:
            # Prepare input
            X_scaled = self.prepare_input(input_data)
            
            # Make prediction
            prediction = self.model.predict(X_scaled)[0]
            probabilities = self.model.predict_proba(X_scaled)[0]
            
            # Prepare result
            result = {
                'prediction': int(prediction),
                'probability_diabetes': float(probabilities[1]),
                'probability_no_diabetes': float(probabilities[0]),
                'risk_level': self._get_risk_level(probabilities[1])
            }
            
            return result
        
        except Exception as e:
            raise ValueError(f"Prediction error: {str(e)}")
    
    def predict_batch(self, input_data_list: List[Dict[str, float]]) -> List[Dict]:
        """
        Make predictions for multiple inputs
        
        Args:
            input_data_list (list): List of dictionaries with feature values
            
        Returns:
            list: List of prediction results
        """
        results = []
        for input_data in input_data_list:
            result = self.predict(input_data)
            results.append(result)
        
        return results
    
    def _get_risk_level(self, probability: float) -> str:
        """
        Convert probability to risk level
        
        Args:
            probability (float): Probability of diabetes
            
        Returns:
            str: Risk level description
        """
        if probability < 0.3:
            return "Low"
        elif probability < 0.6:
            return "Medium"
        else:
            return "High"
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance from the model
        
        Returns:
            dict: Feature importance scores
        """
        if hasattr(self.model, 'feature_importances_'):
            # For tree-based models
            importances = self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            # For linear models
            importances = np.abs(self.model.coef_[0])
        else:
            return {feat: 0.0 for feat in self.feature_names}
        
        # Normalize importances to sum to 1
        importances = importances / importances.sum()
        
        return {feat: imp for feat, imp in zip(self.feature_names, importances)}