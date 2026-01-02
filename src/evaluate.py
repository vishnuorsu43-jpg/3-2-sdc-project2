import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)
from config.settings import PLOT_STYLE, COLOR_PALETTE, FIGURE_SIZE

class ModelEvaluator:
    """Handle model evaluation and visualization"""
    
    def __init__(self):
        plt.style.use(PLOT_STYLE)
        sns.set_palette(COLOR_PALETTE)
    
    def calculate_metrics(self, y_true, y_pred, y_prob=None):
        """Calculate comprehensive evaluation metrics"""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'f1_score': f1_score(y_true, y_pred)
        }
        
        if y_prob is not None:
            metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
        
        return metrics
    
    def generate_classification_report(self, y_true, y_pred):
        """Generate detailed classification report"""
        return classification_report(
            y_true, y_pred, 
            target_names=['No Diabetes', 'Diabetes'],
            output_dict=True
        )
    
    def plot_confusion_matrix(self, y_true, y_pred, model_name=""):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=FIGURE_SIZE)
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Predicted No Diabetes', 'Predicted Diabetes'],
            yticklabels=['Actual No Diabetes', 'Actual Diabetes']
        )
        plt.title(f'Confusion Matrix - {model_name}', fontsize=14, pad=20)
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        plt.show()
        
        return cm
    
    def plot_roc_curves(self, results, y_test):
        """Plot ROC curves for all models"""
        plt.figure(figsize=FIGURE_SIZE)
        
        for name, result in results.items():
            if result['probabilities'] is not None:
                fpr, tpr, _ = roc_curve(y_test, result['probabilities'])
                roc_auc = roc_auc_score(y_test, result['probabilities'])
                plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.3f})', linewidth=2)
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', alpha=0.5)
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves for Different Models', fontsize=14, pad=20)
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def plot_feature_importance(self, model, feature_names, model_name=""):
        """Plot feature importance for tree-based models"""
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            importance_df = pd.DataFrame({
                'Feature': feature_names,
                'Importance': importances
            }).sort_values('Importance', ascending=False)
            
            plt.figure(figsize=FIGURE_SIZE)
            bars = plt.barh(
                importance_df['Feature'], 
                importance_df['Importance'], 
                color='steelblue'
            )
            plt.xlabel('Importance', fontsize=12)
            plt.title(f'Feature Importance - {model_name}', fontsize=14, pad=20)
            plt.gca().invert_yaxis()
            
            # Add value labels
            for bar in bars:
                width = bar.get_width()
                plt.text(
                    width + 0.01, 
                    bar.get_y() + bar.get_height()/2, 
                    f'{width:.3f}', 
                    va='center'
                )
            
            plt.grid(True, alpha=0.3, axis='x')
            plt.tight_layout()
            plt.show()
            
            return importance_df
        
        return None
    
    def generate_evaluation_summary(self, results, y_test):
        """Generate comprehensive evaluation summary"""
        summary = {}
        
        for name, result in results.items():
            metrics = self.calculate_metrics(
                y_test, result['predictions'], result['probabilities']
            )
            summary[name] = metrics
        
        return pd.DataFrame(summary).T