import pandas as pd
import numpy as np
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import pickle
import os
import warnings
from tqdm import tqdm
import gc
import time
warnings.filterwarnings('ignore')

class FastPhishingDetector:
    """Fast phishing detector optimized for speed"""
    
    def __init__(self):
        self.models = {}
        self.ensemble_weights = {}
        self.vectorizer = TfidfVectorizer(
            max_features=3000,  # Reduced features for speed
            ngram_range=(1, 2),
            stop_words='english',
            sublinear_tf=True,
            min_df=5,
            max_df=0.9
        )
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=500)  # Fixed small number
        
    def create_models(self):
        """Create only fast models"""
        self.models = {
            'logistic_regression': LogisticRegression(
                max_iter=500, 
                C=0.1, 
                class_weight='balanced',
                solver='liblinear',
                n_jobs=-1
            ),
            'passive_aggressive': PassiveAggressiveClassifier(
                max_iter=1000,
                class_weight='balanced',
                n_jobs=-1
            ),
            'extra_trees': ExtraTreesClassifier(
                n_estimators=50,  # Very small for speed
                max_depth=10,
                min_samples_split=20,
                min_samples_leaf=10,
                class_weight='balanced',
                n_jobs=-1
            )
        }
    
    def train_models(self, X_train, y_train, X_val, y_val):
        """Train all models with progress tracking"""
        print("🚀 Training FAST models...")
        
        # Create models
        self.create_models()
        
        # Transform data
        print("📊 Vectorizing text...")
        with tqdm(total=1, desc="Vectorizing") as pbar:
            X_train_tfidf = self.vectorizer.fit_transform(X_train)
            pbar.update(0.5)
            X_val_tfidf = self.vectorizer.transform(X_val)
            pbar.update(0.5)
        
        print(f"Features shape: {X_train_tfidf.shape}")
        
        # Convert to dense and reduce dimensions
        print("🔧 Converting to dense and reducing dimensions...")
        with tqdm(total=1, desc="Preprocessing") as pbar:
            # Convert sparse to dense
            X_train_dense = X_train_tfidf.toarray()
            X_val_dense = X_val_tfidf.toarray()
            pbar.update(0.2)
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train_dense)
            pbar.update(0.2)
            X_val_scaled = self.scaler.transform(X_val_dense)
            pbar.update(0.2)
            
            # Apply PCA
            X_train_pca = self.pca.fit_transform(X_train_scaled)
            X_val_pca = self.pca.transform(X_val_scaled)
            pbar.update(0.4)
        
        # Clear memory
        del X_train_tfidf, X_val_tfidf
        gc.collect()
        
        # Train each model
        model_scores = {}
        model_names = list(self.models.keys())
        
        for i, (name, model) in enumerate(self.models.items()):
            print(f"\n{'='*40}")
            print(f"🔥 Training {name} ({i+1}/{len(model_names)})")
            print(f"{'='*40}")
            
            start_time = time.time()
            
            try:
                with tqdm(total=1, desc=f"Training {name}") as pbar:
                    model.fit(X_train_pca, y_train)
                    pbar.update(0.5)
                    y_pred = model.predict(X_val_pca)
                    pbar.update(0.5)
                
                accuracy = accuracy_score(y_val, y_pred)
                model_scores[name] = accuracy
                elapsed_time = time.time() - start_time
                print(f"✅ {name} completed in {elapsed_time:.2f}s - Accuracy: {accuracy:.4f}")
                
            except Exception as e:
                print(f"❌ Error training {name}: {str(e)}")
                model_scores[name] = 0.0
                continue
            
            # Clear memory
            gc.collect()
        
        # Set ensemble weights
        successful_models = {name: score for name, score in model_scores.items() if score > 0}
        
        if successful_models:
            total_score = sum(successful_models.values())
            self.ensemble_weights = {name: score/total_score for name, score in successful_models.items()}
            self.models = {name: model for name, model in self.models.items() if name in successful_models}
        else:
            print("❌ No models trained successfully!")
            return {}
        
        print(f"✅ Successfully trained {len(successful_models)} models")
        print(f"Ensemble weights: {self.ensemble_weights}")
        return model_scores
    
    def predict(self, X):
        """Make ensemble prediction"""
        if not self.models:
            raise ValueError("Models not trained yet")
        
        # Transform data
        X_tfidf = self.vectorizer.transform(X)
        X_dense = X_tfidf.toarray()  # Convert sparse to dense
        X_scaled = self.scaler.transform(X_dense)
        X_pca = self.pca.transform(X_scaled)
        
        # Get predictions from all models
        predictions = []
        probabilities = []
        
        for name, model in self.models.items():
            pred = model.predict(X_pca)
            
            # Handle models without predict_proba
            if hasattr(model, 'predict_proba'):
                prob = model.predict_proba(X_pca)
            else:
                # For PassiveAggressiveClassifier, create dummy probabilities
                prob = np.column_stack([1 - pred, pred])
            
            predictions.append(pred)
            probabilities.append(prob)
        
        # Weighted ensemble prediction
        final_pred = np.zeros(len(X))
        final_prob = np.zeros((len(X), 2))
        
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            weight = self.ensemble_weights[list(self.models.keys())[i]]
            final_pred += weight * pred
            final_prob += weight * prob
        
        # Convert to binary predictions
        final_pred = (final_pred > 0.5).astype(int)
        
        return final_pred, final_prob
    
    def save_model(self, filepath):
        """Save the complete model"""
        model_data = {
            'vectorizer': self.vectorizer,
            'scaler': self.scaler,
            'pca': self.pca,
            'models': self.models,
            'ensemble_weights': self.ensemble_weights
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"💾 Model saved to {filepath}")

def load_datasets_fast():
    """Load datasets quickly"""
    print("📂 Loading datasets...")
    
    datasets = []
    dataset_configs = [
        {'path': 'data/CEAS_08.csv', 'name': 'CEAS_08', 'text_col': 'body', 'label_col': 'label'},
        {'path': 'data/Enron.csv', 'name': 'Enron', 'text_col': 'body', 'label_col': 'label'},
        {'path': 'data/Ling.csv', 'name': 'Ling', 'text_col': 'body', 'label_col': 'label'},
        {'path': 'data/Nazario.csv', 'name': 'Nazario', 'text_col': 'body', 'label_col': 'label'},
        {'path': 'data/Nigerian_Fraud.csv', 'name': 'Nigerian_Fraud', 'text_col': 'body', 'label_col': 'label'},
        {'path': 'data/spam_assassin.csv', 'name': 'SpamAssassin', 'text_col': 'text', 'label_col': 'target'},
        {'path': 'data/educational_phishing_examples.csv', 'name': 'Educational', 'text_col': 'content', 'label_col': 'label'},
        {'path': 'data/enron_spam_data.csv', 'name': 'Enron_Spam', 'text_col': 'Message', 'label_col': 'Spam/Ham'},
        {'path': 'data/enron_data_fraud_labeled.csv', 'name': 'Enron_Fraud', 'text_col': 'Body', 'label_col': 'Label'}
    ]
    
    for config in tqdm(dataset_configs, desc="Loading datasets"):
        try:
            if not os.path.exists(config['path']):
                continue
                
            data = pd.read_csv(config['path'])
            
            # Auto-detect columns
            if config['text_col'] is None:
                text_candidates = ['body', 'text', 'content', 'email', 'message', 'Message', 'email_text']
                for col in text_candidates:
                    if col in data.columns:
                        config['text_col'] = col
                        break
            
            if config['label_col'] is None:
                label_candidates = ['label', 'is_phishing', 'phishing', 'class', 'Spam/Ham', 'target', 'Label']
                for col in label_candidates:
                    if col in data.columns:
                        config['label_col'] = col
                        break
            
            if config['text_col'] not in data.columns or config['label_col'] not in data.columns:
                continue
            
            # Process data
            processed_data = pd.DataFrame({
                'text': data[config['text_col']].astype(str),
                'label': data[config['label_col']],
                'source': config['name']
            })
            
            # Convert labels to binary
            if processed_data['label'].dtype == object:
                if processed_data['label'].str.lower().isin(['ham', 'spam']).any():
                    processed_data['label'] = processed_data['label'].str.lower().map({'ham': 0, 'spam': 1})
                elif processed_data['label'].str.lower().isin(['legitimate', 'phishing']).any():
                    processed_data['label'] = processed_data['label'].str.lower().map({'legitimate': 0, 'phishing': 1})
            
            processed_data['label'] = pd.to_numeric(processed_data['label'], errors='coerce')
            processed_data = processed_data.dropna(subset=['label'])
            
            if len(processed_data) > 0:
                datasets.append(processed_data)
                print(f"✅ {config['name']}: {len(processed_data)} emails")
            
        except Exception as e:
            print(f"❌ Error loading {config['name']}: {e}")
            continue
    
    if datasets:
        combined_df = pd.concat(datasets, ignore_index=True)
        combined_df.drop_duplicates(subset=['text'], inplace=True)
        print(f"📊 Combined dataset: {len(combined_df)} emails")
        print(f"📈 Label distribution: {combined_df['label'].value_counts()}")
        return combined_df
    else:
        print("❌ No datasets loaded!")
        return None

def train_fast_model():
    """Train the fast model"""
    print("🚀 Starting FAST model training...")
    
    # Load data
    data = load_datasets_fast()
    if data is None:
        return None
    
    # Use a sample for very fast training
    if len(data) > 50000:
        print(f"📊 Large dataset detected ({len(data)} samples). Using 50k sample for speed...")
        data = data.sample(n=50000, random_state=42)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        data['text'], data['label'], 
        test_size=0.2, random_state=42, stratify=data['label']
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, 
        test_size=0.2, random_state=42, stratify=y_train
    )
    
    print(f"📊 Training set: {len(X_train)}")
    print(f"📊 Validation set: {len(X_val)}")
    print(f"📊 Test set: {len(X_test)}")
    
    # Create and train detector
    detector = FastPhishingDetector()
    model_scores = detector.train_models(X_train, y_train, X_val, y_val)
    
    # Test on final test set
    print("\n🧪 Testing on final test set...")
    y_pred, y_prob = detector.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)
    
    print(f"🎯 Final Test Accuracy: {test_accuracy:.4f}")
    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save model
    detector.save_model('fast_phishing_detector.pkl')
    
    return detector

if __name__ == "__main__":
    # Train the fast model
    detector = train_fast_model()
    
    if detector:
        print("\n🎉 Model training completed successfully!")
        
        # Test with sample emails
        test_emails = [
            "Urgent: Your account will be suspended. Click here to verify immediately!",
            "Meeting scheduled for tomorrow at 2 PM in the conference room.",
            "Congratulations! You've won $1,000,000! Click here to claim your prize now!"
        ]
        
        print("\n🧪 Testing with sample emails:")
        for i, email in enumerate(test_emails, 1):
            pred, prob = detector.predict([email])
            print(f"Email {i}: {email}")
            print(f"Prediction: {'Phishing' if pred[0] == 1 else 'Legitimate'}")
            print(f"Confidence: {prob[0].max():.4f}")
            print()
    else:
        print("❌ Model training failed!")
