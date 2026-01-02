#!/usr/bin/env python3
"""
Main script for Diabetes Risk Detection System
"""

import argparse
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import DataLoader
from src.preprocessor import DiabetesPreprocessor
from src.train import DiabetesModelTrainer
from src.predict import DiabetesPredictor
from utils import plot_feature_distributions, plot_correlation_matrix
import pandas as pd
import numpy as np

def train_pipeline():
    """Complete training pipeline"""
    print("="*60)
    print("DIABETES RISK DETECTION - TRAINING PIPELINE")
    print("="*60)
    
    # 1. Load data
    print("\n1. Loading data...")
    loader = DataLoader('data/diabetes.csv')
    df = loader.load_data()
    
    print(f"   Dataset shape: {df.shape}")
    print(f"   Features: {', '.join(df.columns[:-1])}")
    print(f"   Target: {df.columns[-1]}")
    print(f"   Class distribution:\n{df['Outcome'].value_counts()}")
    
    # 2. Preprocess data
    print("\n2. Preprocessing data...")
    preprocessor = DiabetesPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.prepare_data(df)
    
    print(f"   Training set: {X_train.shape[0]} samples")
    print(f"   Test set: {X_test.shape[0]} samples")
    print(f"   Selected features: {preprocessor.selected_features}")
    
    # Save scaler
    preprocessor.save_scaler('models/scaler.pkl')
    
    # 3. Train model
    print("\n3. Training model...")
    trainer = DiabetesModelTrainer(model_type='logistic_regression')
    trainer.train(X_train, y_train)
    
    # 4. Evaluate model
    print("\n4. Evaluating model...")
    metrics = trainer.evaluate(X_test, y_test)
    trainer.print_metrics()
    
    # 5. Save model
    print("\n5. Saving model...")
    trainer.save_model('models/diabetes_model.pkl')
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)

def predict_pipeline():
    """Make predictions using trained model"""
    print("="*60)
    print("DIABETES RISK DETECTION - PREDICTION")
    print("="*60)
    
    # Load predictor
    try:
        predictor = DiabetesPredictor()
        print("✓ Model loaded successfully")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return
    
    # Sample predictions
    print("\nSample Predictions:")
    print("-"*40)
    
    test_cases = [
        {
            'Glucose': 148,
            'BMI': 33.6,
            'Age': 50,
            'BloodPressure': 72
        },
        {
            'Glucose': 85,
            'BMI': 26.6,
            'Age': 31,
            'BloodPressure': 66
        },
        {
            'Glucose': 183,
            'BMI': 23.3,
            'Age': 32,
            'BloodPressure': 64
        }
    ]
    
    for i, test_case in enumerate(test_cases, 1):
        try:
            result = predictor.predict(test_case)
            print(f"\nTest Case {i}:")
            print(f"  Features: Glucose={test_case['Glucose']}, "
                  f"BMI={test_case['BMI']}, "
                  f"Age={test_case['Age']}, "
                  f"BP={test_case['BloodPressure']}")
            print(f"  Prediction: {'Diabetic' if result['prediction'] == 1 else 'Not Diabetic'}")
            print(f"  Probability (Diabetic): {result['probability_diabetes']:.2%}")
            print(f"  Risk Level: {result['risk_level']}")
        except Exception as e:
            print(f"  Error: {e}")

def interactive_prediction():
    """Interactive prediction mode"""
    print("="*60)
    print("DIABETES RISK DETECTION - INTERACTIVE MODE")
    print("="*60)
    print("\nEnter patient health indicators:\n")
    
    try:
        # Load predictor
        predictor = DiabetesPredictor()
        
        # Get user input
        glucose = float(input("Glucose level (mg/dL): "))
        bmi = float(input("BMI (kg/m²): "))
        age = int(input("Age (years): "))
        blood_pressure = float(input("Blood Pressure (mmHg): "))
        
        # Prepare input data
        input_data = {
            'Glucose': glucose,
            'BMI': bmi,
            'Age': age,
            'BloodPressure': blood_pressure
        }
        
        # Make prediction
        result = predictor.predict(input_data)
        
        # Display results
        print("\n" + "="*60)
        print("PREDICTION RESULTS:")
        print("="*60)
        print(f"\nPatient Details:")
        print(f"  • Glucose: {glucose} mg/dL")
        print(f"  • BMI: {bmi} kg/m²")
        print(f"  • Age: {age} years")
        print(f"  • Blood Pressure: {blood_pressure} mmHg")
        
        print(f"\nPrediction: {'HIGH RISK - Likely Diabetic' if result['prediction'] == 1 else 'LOW RISK - Likely Not Diabetic'}")
        print(f"Probability of Diabetes: {result['probability_diabetes']:.2%}")
        print(f"Risk Level: {result['risk_level']}")
        
        # Show feature importance
        print(f"\nFeature Importance:")
        importances = predictor.get_feature_importance()
        for feature, importance in importances.items():
            print(f"  • {feature}: {importance:.2%}")
        
    except ValueError as e:
        print(f"\nError: {e}")
        print("Please enter valid numerical values.")
    except Exception as e:
        print(f"\nError: {e}")

def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description='Diabetes Risk Detection System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s train      # Train the model
  %(prog)s predict    # Run sample predictions
  %(prog)s interactive # Run in interactive mode
        """
    )
    
    parser.add_argument(
        'mode',
        choices=['train', 'predict', 'interactive', 'all'],
        help='Mode of operation'
    )
    
    args = parser.parse_args()
    
    # Create necessary directories
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    if args.mode == 'train':
        train_pipeline()
    elif args.mode == 'predict':
        predict_pipeline()
    elif args.mode == 'interactive':
        interactive_prediction()
    elif args.mode == 'all':
        train_pipeline()
        print("\n" + "="*60)
        predict_pipeline()

if __name__ == '__main__':
    main()