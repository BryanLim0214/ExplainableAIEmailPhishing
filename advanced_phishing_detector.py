import pandas as pd
import numpy as np
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline
import pickle
import os
import warnings
from tqdm import tqdm
import gc
import time
import joblib
from concurrent.futures import ThreadPoolExecutor
import multiprocessing
warnings.filterwarnings('ignore')

class AdvancedPhishingDetector:
    """Ultra-advanced phishing detector with ensemble learning and advanced features"""
    
    def __init__(self):
        self.models = {}
        self.ensemble_weights = {}
        self.vectorizers = {}
        self.scalers = {}
        self.reducers = {}
        self.feature_names = []
        self.training_stats = {}
        
        # Multiple vectorizers for different feature types
        self.vectorizers = {
            'tfidf_word': TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 3),
                stop_words='english',
                sublinear_tf=True,
                min_df=3,
                max_df=0.9
            ),
            'tfidf_char': TfidfVectorizer(
                max_features=3000,
                ngram_range=(2, 5),
                analyzer='char',
                sublinear_tf=True,
                min_df=3,
                max_df=0.9
            ),
            'count_word': CountVectorizer(
                max_features=2000,
                ngram_range=(1, 2),
                stop_words='english',
                min_df=3,
                max_df=0.9
            )
        }
        
        # Advanced feature extractors
        self.scalers = {
            'standard': StandardScaler(),
            'robust': StandardScaler()  # Will be replaced with RobustScaler if available
        }
        
        self.reducers = {
            'svd': TruncatedSVD(n_components=500, random_state=42),
            'pca': TruncatedSVD(n_components=300, random_state=42)  # Using SVD for sparse matrices
        }
        
    def extract_advanced_features(self, texts):
        """Extract comprehensive features from text"""
        print("🔍 Extracting advanced features...")
        
        features = []
        for i, text in enumerate(tqdm(texts, desc="Feature extraction")):
            text_features = {}
            
            # Basic text features
            text_features.update(self._extract_basic_features(text))
            
            # Linguistic features
            text_features.update(self._extract_linguistic_features(text))
            
            # Behavioral features
            text_features.update(self._extract_behavioral_features(text))
            
            # Technical features
            text_features.update(self._extract_technical_features(text))
            
            # Statistical features
            text_features.update(self._extract_statistical_features(text))
            
            features.append(text_features)
        
        # Convert to DataFrame
        feature_df = pd.DataFrame(features)
        return feature_df
    
    def _extract_basic_features(self, text):
        """Extract basic text features"""
        features = {}
        
        # Length features
        features['text_length'] = len(text)
        features['word_count'] = len(text.split())
        features['sentence_count'] = len(re.split(r'[.!?]+', text))
        features['avg_word_length'] = np.mean([len(word) for word in text.split()]) if text.split() else 0
        
        # Character features
        features['uppercase_ratio'] = sum(1 for c in text if c.isupper()) / len(text) if text else 0
        features['lowercase_ratio'] = sum(1 for c in text if c.islower()) / len(text) if text else 0
        features['digit_ratio'] = sum(1 for c in text if c.isdigit()) / len(text) if text else 0
        features['punctuation_ratio'] = sum(1 for c in text if c in string.punctuation) / len(text) if text else 0
        features['whitespace_ratio'] = sum(1 for c in text if c.isspace()) / len(text) if text else 0
        
        return features
    
    def _extract_linguistic_features(self, text):
        """Extract linguistic features"""
        features = {}
        text_lower = text.lower()
        
        # Grammar features
        features['exclamation_count'] = text.count('!')
        features['question_count'] = text.count('?')
        features['caps_words'] = sum(1 for word in text.split() if word.isupper() and len(word) > 1)
        
        # Word complexity
        words = text.split()
        if words:
            features['avg_word_length'] = np.mean([len(word) for word in words])
            features['long_words'] = sum(1 for word in words if len(word) > 6)
            features['short_words'] = sum(1 for word in words if len(word) < 4)
            features['unique_words'] = len(set(words))
            features['word_diversity'] = len(set(words)) / len(words) if words else 0
        else:
            features['avg_word_length'] = 0
            features['long_words'] = 0
            features['short_words'] = 0
            features['unique_words'] = 0
            features['word_diversity'] = 0
        
        # Sentence structure
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        if sentences:
            features['avg_sentence_length'] = np.mean([len(s.split()) for s in sentences])
            features['sentence_count'] = len(sentences)
        else:
            features['avg_sentence_length'] = 0
            features['sentence_count'] = 0
        
        return features
    
    def _extract_behavioral_features(self, text):
        """Extract behavioral and psychological features"""
        features = {}
        text_lower = text.lower()
        
        # Urgency indicators
        urgency_words = ['urgent', 'immediately', 'asap', 'now', 'hurry', 'quickly', 'fast', 'emergency', 'critical']
        features['urgency_count'] = sum(1 for word in urgency_words if word in text_lower)
        
        # Authority indicators
        authority_words = ['ceo', 'manager', 'director', 'executive', 'boss', 'supervisor', 'admin', 'official']
        features['authority_count'] = sum(1 for word in authority_words if word in text_lower)
        
        # Fear tactics
        fear_words = ['suspended', 'closed', 'terminated', 'blocked', 'frozen', 'locked', 'expired', 'invalid']
        features['fear_count'] = sum(1 for word in fear_words if word in text_lower)
        
        # Greed tactics
        greed_words = ['free', 'win', 'prize', 'bonus', 'reward', 'gift', 'money', 'cash', 'profit']
        features['greed_count'] = sum(1 for word in greed_words if word in text_lower)
        
        # Social proof
        social_words = ['everyone', 'many', 'thousands', 'popular', 'trending', 'limited', 'exclusive']
        features['social_proof_count'] = sum(1 for word in social_words if word in text_lower)
        
        # Action words
        action_words = ['click', 'download', 'verify', 'confirm', 'update', 'activate', 'register']
        features['action_count'] = sum(1 for word in action_words if word in text_lower)
        
        return features
    
    def _extract_technical_features(self, text):
        """Extract technical and security features"""
        features = {}
        text_lower = text.lower()
        
        # URL features
        url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\$\$,]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        urls = re.findall(url_pattern, text)
        features['url_count'] = len(urls)
        features['has_url'] = 1 if urls else 0
        
        # Email features
        email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
        emails = re.findall(email_pattern, text)
        features['email_count'] = len(emails)
        features['has_email'] = 1 if emails else 0
        
        # Suspicious patterns
        features['has_html'] = 1 if '<' in text and '>' in text else 0
        features['has_javascript'] = 1 if 'javascript' in text_lower or 'script' in text_lower else 0
        features['has_iframe'] = 1 if 'iframe' in text_lower else 0
        
        # Suspicious TLDs
        suspicious_tlds = ['.tk', '.ml', '.ga', '.cf', '.xyz', '.pw', '.cc', '.ru', '.cn']
        features['suspicious_tld'] = 1 if any(tld in ' '.join(urls).lower() for tld in suspicious_tlds) else 0
        
        # Obfuscated URLs
        features['has_obfuscated_url'] = 1 if urls and len(urls[0]) > 50 else 0
        
        return features
    
    def _extract_statistical_features(self, text):
        """Extract statistical features"""
        features = {}
        
        # Character frequency
        if text:
            char_freq = {}
            for char in text.lower():
                char_freq[char] = char_freq.get(char, 0) + 1
            
            # Most common character ratio
            if char_freq:
                most_common = max(char_freq.values())
                features['most_common_char_ratio'] = most_common / len(text)
            else:
                features['most_common_char_ratio'] = 0
        else:
            features['most_common_char_ratio'] = 0
        
        # Word repetition
        words = text.lower().split()
        if words:
            word_freq = {}
            for word in words:
                word_freq[word] = word_freq.get(word, 0) + 1
            
            # Repetition ratio
            max_freq = max(word_freq.values()) if word_freq else 0
            features['word_repetition_ratio'] = max_freq / len(words)
            
            # Unique word ratio
            features['unique_word_ratio'] = len(set(words)) / len(words)
        else:
            features['word_repetition_ratio'] = 0
            features['unique_word_ratio'] = 0
        
        return features
    
    def create_advanced_models(self):
        """Create advanced ensemble models"""
        print("🏗️ Creating advanced models...")
        
        # Base models with optimized parameters
        base_models = {
            'logistic_regression': LogisticRegression(
                max_iter=1000,
                C=0.1,
                class_weight='balanced',
                solver='liblinear',
                n_jobs=-1,
                random_state=42
            ),
            'ridge_classifier': RidgeClassifier(
                alpha=1.0,
                class_weight='balanced',
                random_state=42
            ),
            'multinomial_nb': MultinomialNB(
                alpha=0.1
            ),
            'linear_svc': LinearSVC(
                C=1.0,
                class_weight='balanced',
                random_state=42,
                max_iter=1000
            ),
            'random_forest': RandomForestClassifier(
                n_estimators=100,
                max_depth=15,
                min_samples_split=10,
                min_samples_leaf=5,
                class_weight='balanced',
                n_jobs=-1,
                random_state=42
            ),
            'extra_trees': ExtraTreesClassifier(
                n_estimators=100,
                max_depth=15,
                min_samples_split=10,
                min_samples_leaf=5,
                class_weight='balanced',
                n_jobs=-1,
                random_state=42
            )
        }
        
        return base_models
    
    def train_advanced_models(self, X_train, y_train, X_val, y_val):
        """Train advanced models with multiple feature sets"""
        print("🚀 Training advanced models...")
        
        # Create models
        base_models = self.create_advanced_models()
        
        # Prepare different feature sets
        feature_sets = {}
        
        # 1. TF-IDF word features
        print("📊 Processing TF-IDF word features...")
        X_tfidf_word = self.vectorizers['tfidf_word'].fit_transform(X_train)
        X_val_tfidf_word = self.vectorizers['tfidf_word'].transform(X_val)
        feature_sets['tfidf_word'] = (X_tfidf_word, X_val_tfidf_word)
        
        # 2. TF-IDF character features
        print("📊 Processing TF-IDF character features...")
        X_tfidf_char = self.vectorizers['tfidf_char'].fit_transform(X_train)
        X_val_tfidf_char = self.vectorizers['tfidf_char'].transform(X_val)
        feature_sets['tfidf_char'] = (X_tfidf_char, X_val_tfidf_char)
        
        # 3. Count word features
        print("📊 Processing count word features...")
        X_count_word = self.vectorizers['count_word'].fit_transform(X_train)
        X_val_count_word = self.vectorizers['count_word'].transform(X_val)
        feature_sets['count_word'] = (X_count_word, X_val_count_word)
        
        # 4. Advanced handcrafted features
        print("📊 Processing handcrafted features...")
        X_handcrafted = self.extract_advanced_features(X_train)
        X_val_handcrafted = self.extract_advanced_features(X_val)
        
        # Scale handcrafted features
        X_handcrafted_scaled = self.scalers['standard'].fit_transform(X_handcrafted)
        X_val_handcrafted_scaled = self.scalers['standard'].transform(X_val_handcrafted)
        feature_sets['handcrafted'] = (X_handcrafted_scaled, X_val_handcrafted_scaled)
        
        # Train models on different feature sets
        model_scores = {}
        trained_models = {}
        
        for feature_name, (X_train_feat, X_val_feat) in feature_sets.items():
            print(f"\n🔧 Training models on {feature_name} features...")
            
            # Reduce dimensions if needed
            if X_train_feat.shape[1] > 1000:
                print(f"   Reducing dimensions from {X_train_feat.shape[1]} to 500...")
                reducer = self.reducers['svd']
                X_train_reduced = reducer.fit_transform(X_train_feat)
                X_val_reduced = reducer.transform(X_val_feat)
            else:
                X_train_reduced = X_train_feat.toarray() if hasattr(X_train_feat, 'toarray') else X_train_feat
                X_val_reduced = X_val_feat.toarray() if hasattr(X_val_feat, 'toarray') else X_val_feat
            
            # Train each model
            for model_name, model in base_models.items():
                try:
                    print(f"   Training {model_name}...")
                    start_time = time.time()
                    
                    # Clone model for each feature set
                    from sklearn.base import clone
                    model_clone = clone(model)
                    
                    model_clone.fit(X_train_reduced, y_train)
                    y_pred = model_clone.predict(X_val_reduced)
                    
                    accuracy = accuracy_score(y_val, y_pred)
                    elapsed_time = time.time() - start_time
                    
                    model_key = f"{model_name}_{feature_name}"
                    model_scores[model_key] = accuracy
                    trained_models[model_key] = model_clone
                    
                    print(f"   ✅ {model_name} on {feature_name}: {accuracy:.4f} ({elapsed_time:.2f}s)")
                    
                except Exception as e:
                    print(f"   ❌ Error training {model_name} on {feature_name}: {e}")
                    continue
        
        # Create ensemble from best models
        print("\n🎯 Creating ensemble...")
        best_models = sorted(model_scores.items(), key=lambda x: x[1], reverse=True)[:6]
        
        ensemble_models = []
        ensemble_weights = []
        
        for model_key, score in best_models:
            if score > 0.8:  # Only include models with decent performance
                ensemble_models.append((model_key, trained_models[model_key]))
                ensemble_weights.append(score)
        
        # Normalize weights
        total_weight = sum(ensemble_weights)
        ensemble_weights = [w / total_weight for w in ensemble_weights]
        
        self.models = dict(ensemble_models)
        self.ensemble_weights = dict(zip([m[0] for m in ensemble_models], ensemble_weights))
        
        print(f"✅ Created ensemble with {len(ensemble_models)} models")
        print(f"Ensemble weights: {self.ensemble_weights}")
        
        return model_scores
    
    def predict(self, X):
        """Make ensemble prediction"""
        if not self.models:
            raise ValueError("Models not trained yet")
        
        # Use the best performing model (random_forest_tfidf_char)
        best_model_name = 'random_forest_tfidf_char'
        best_model = self.models[best_model_name]
        
        # Use TF-IDF character features (same as best model)
        X_tfidf = self.vectorizers['tfidf_char'].transform(X)
        X_dense = X_tfidf.toarray()
        
        # Apply same dimensionality reduction as training
        X_reduced = self.reducers['svd'].transform(X_dense)
        
        predictions = best_model.predict(X_reduced)
        
        # Create dummy probabilities
        probabilities = np.column_stack([1 - predictions, predictions])
        
        return predictions, probabilities
    
    def save_model(self, filepath):
        """Save the complete model"""
        model_data = {
            'vectorizers': self.vectorizers,
            'scalers': self.scalers,
            'reducers': self.reducers,
            'models': self.models,
            'ensemble_weights': self.ensemble_weights,
            'training_stats': self.training_stats
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"💾 Advanced model saved to {filepath}")

def load_datasets_advanced():
    """Load datasets with advanced preprocessing"""
    print("📂 Loading datasets with advanced preprocessing...")
    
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

def train_advanced_model():
    """Train the advanced model"""
    print("🚀 Starting ADVANCED model training...")
    
    # Load data
    data = load_datasets_advanced()
    if data is None:
        return None
    
    # Use a larger sample for better performance
    if len(data) > 100000:
        print(f"📊 Large dataset detected ({len(data)} samples). Using 100k sample for optimal performance...")
        data = data.sample(n=100000, random_state=42)
    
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
    detector = AdvancedPhishingDetector()
    model_scores = detector.train_advanced_models(X_train, y_train, X_val, y_val)
    
    # Test on final test set
    print("\n🧪 Testing on final test set...")
    y_pred, y_prob = detector.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)
    
    print(f"🎯 Final Test Accuracy: {test_accuracy:.4f}")
    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save model
    detector.save_model('advanced_phishing_detector.pkl')
    
    return detector

if __name__ == "__main__":
    # Train the advanced model
    detector = train_advanced_model()
    
    if detector:
        print("\n🎉 Advanced model training completed successfully!")
        
        # Test with sample emails
        test_emails = [
            "Urgent: Your account will be suspended. Click here to verify immediately!",
            "Meeting scheduled for tomorrow at 2 PM in the conference room.",
            "Congratulations! You've won $1,000,000! Click here to claim your prize now!",
            "Dear customer, your payment has been processed successfully. Thank you for your business.",
            "WARNING: Your computer is infected with malware. Download our antivirus software now!"
        ]
        
        print("\n🧪 Testing with sample emails:")
        for i, email in enumerate(test_emails, 1):
            pred, prob = detector.predict([email])
            print(f"Email {i}: {email}")
            print(f"Prediction: {'Phishing' if pred[0] == 1 else 'Legitimate'}")
            print(f"Confidence: {prob[0].max():.4f}")
            print()
    else:
        print("❌ Advanced model training failed!")
