from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import joblib
import yaml

class DiabetesClassifier:
    def __init__(self, config_path='config.yaml'):
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
    def create_model(self, algorithm=None):
        """Create the specified ML model"""
        if algorithm is None:
            algorithm = self.config['model']['algorithm']
        
        if algorithm == 'random_forest':
            model = RandomForestClassifier(
                n_estimators=self.config['random_forest']['n_estimators'],
                max_depth=self.config['random_forest']['max_depth'],
                random_state=self.config['random_forest']['random_state']
            )
        elif algorithm == 'logistic_regression':
            model = LogisticRegression(random_state=self.config['model']['random_state'])
        elif algorithm == 'decision_tree':
            model = DecisionTreeClassifier(random_state=self.config['model']['random_state'])
        elif algorithm == 'svm':
            model = SVC(probability=True, random_state=self.config['model']['random_state'])
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        
        return model
    
    def train_model(self, model, X_train, y_train):
        """Train the model"""
        model.fit(X_train, y_train)
        return model
    
    def evaluate_model(self, model, X_test, y_test):
        """Evaluate model performance"""
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred)
        }
        
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_test, y_pred_proba)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        
        # Detailed classification report
        tn, fp, fn, tp = cm.ravel()
        metrics['true_negative'] = tn
        metrics['false_positive'] = fp
        metrics['false_negative'] = fn
        metrics['true_positive'] = tp
        
        return metrics
    
    def save_model(self, model, path=None):
        """Save the trained model"""
        if path is None:
            path = self.config['paths']['model_save']
        joblib.dump(model, path)
        print(f"Model saved to {path}")
    
    def load_model(self, path=None):
        """Load a trained model"""
        if path is None:
            path = self.config['paths']['model_save']
        return joblib.load(path)