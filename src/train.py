import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, confusion_matrix, classification_report,
                           roc_auc_score)
import joblib
import os
from datetime import datetime
import json

class DiabetesModelTrainer:
    """Train and evaluate diabetes prediction models"""
    
    def __init__(self, model_type='logistic_regression', random_state=42):
        """
        Initialize model trainer
        
        Args:
            model_type (str): Type of model to train
            random_state (int): Random seed for reproducibility
        """
        self.model_type = model_type
        self.random_state = random_state
        self.model = None
        self.metrics = {}
        
        # Define model parameters
        self.model_params = {
            'logistic_regression': {
                'class': LogisticRegression,
                'params': {
                    'random_state': random_state,
                    'max_iter': 1000
                }
            },
            'random_forest': {
                'class': RandomForestClassifier,
                'params': {
                    'n_estimators': 100,
                    'random_state': random_state,
                    'max_depth': 5
                }
            },
            'decision_tree': {
                'class': DecisionTreeClassifier,
                'params': {
                    'random_state': random_state,
                    'max_depth': 5
                }
            },
            'svm': {
                'class': SVC,
                'params': {
                    'random_state': random_state,
                    'probability': True
                }
            }
        }
    
    def initialize_model(self):
        """Initialize the selected model"""
        if self.model_type not in self.model_params:
            raise ValueError(f"Model type '{self.model_type}' not supported. "
                           f"Choose from {list(self.model_params.keys())}")
        
        model_info = self.model_params[self.model_type]
        self.model = model_info['class'](**model_info['params'])
    
    def train(self, X_train, y_train):
        """
        Train the model
        
        Args:
            X_train (array-like): Training features
            y_train (array-like): Training labels
            
        Returns:
            object: Trained model
        """
        if self.model is None:
            self.initialize_model()
        
        self.model.fit(X_train, y_train)
        return self.model
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate the model
        
        Args:
            X_test (array-like): Test features
            y_test (array-like): Test labels
            
        Returns:
            dict: Evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        self.metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'classification_report': classification_report(y_test, y_pred, output_dict=True)
        }
        
        return self.metrics
    
    def save_model(self, model_path='models/diabetes_model.pkl'):
        """
        Save the trained model
        
        Args:
            model_path (str): Path to save the model
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        # Save model
        joblib.dump(self.model, model_path)
        
        # Save metrics
        metrics_path = model_path.replace('.pkl', '_metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(self.metrics, f, indent=4)
        
        print(f"Model saved to {model_path}")
        print(f"Metrics saved to {metrics_path}")
    
    def load_model(self, model_path='models/diabetes_model.pkl'):
        """
        Load a trained model
        
        Args:
            model_path (str): Path to the saved model
        """
        self.model = joblib.load(model_path)
        return self.model
    
    def print_metrics(self):
        """Print evaluation metrics"""
        if not self.metrics:
            print("No metrics available. Run evaluate() first.")
            return
        
        print("\n" + "="*50)
        print("MODEL EVALUATION METRICS")
        print("="*50)
        print(f"Model Type: {self.model_type}")
        print(f"Accuracy: {self.metrics['accuracy']:.4f}")
        print(f"Precision: {self.metrics['precision']:.4f}")
        print(f"Recall: {self.metrics['recall']:.4f}")
        print(f"F1-Score: {self.metrics['f1_score']:.4f}")
        print(f"ROC-AUC: {self.metrics['roc_auc']:.4f}")
        print("\nConfusion Matrix:")
        cm = np.array(self.metrics['confusion_matrix'])
        print(f"[[{cm[0,0]:3d}  {cm[0,1]:3d}]")
        print(f" [{cm[1,0]:3d}  {cm[1,1]:3d}]]")