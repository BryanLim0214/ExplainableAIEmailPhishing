import pandas as pd
import numpy as np
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import pickle
import os
from concurrent.futures import ThreadPoolExecutor
import multiprocessing
from textblob import TextBlob
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import warnings
from tqdm import tqdm
import gc
import time
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('vader_lexicon', quiet=True)
except:
    pass

class AdvancedPhishingVectorizer:
    """Advanced vectorizer with multiple feature extraction techniques"""
    
    def __init__(self, max_features=5000, ngram_range=(1, 2)):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.tfidf = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            stop_words='english',
            sublinear_tf=True,
            min_df=3,
            max_df=0.9
        )
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Advanced phishing indicators with weights
        self.phishing_indicators = {
            # Urgency indicators
            'urgent': 2.0, 'immediately': 2.0, 'asap': 2.0, 'expires': 1.8,
            'limited time': 2.0, 'act now': 2.0, 'deadline': 1.8,
            
            # Financial indicators
            'money': 1.8, 'payment': 1.8, 'transfer': 1.8, 'bank': 1.8,
            'account': 1.6, 'credit': 1.6, 'debit': 1.6, 'wire': 1.8,
            'transaction': 1.6, 'funds': 1.6, 'deposit': 1.6,
            
            # Action indicators
            'click': 2.2, 'link': 2.0, 'verify': 1.8, 'confirm': 1.8,
            'update': 1.6, 'validate': 1.8, 'login': 1.6, 'access': 1.6,
            'unlock': 1.8, 'restore': 1.6, 'reactivate': 1.6,
            
            # Threat indicators
            'suspend': 2.0, 'close': 1.8, 'terminate': 1.8, 'block': 1.8,
            'freeze': 1.8, 'restrict': 1.6, 'disable': 1.8,
            
            # Social engineering
            'congratulations': 1.4, 'winner': 1.6, 'prize': 1.6, 'reward': 1.4,
            'bonus': 1.4, 'free': 1.2, 'gift': 1.4, 'offer': 1.2,
            
            # Technical indicators
            'javascript': 1.8, 'iframe': 1.8, 'script': 1.6, 'malware': 2.0,
            'virus': 1.8, 'trojan': 1.8, 'hack': 1.8, 'breach': 1.8,
            
            # Educational context (reduced weights for legitimate use)
            'student': 0.8, 'faculty': 0.8, 'course': 0.8, 'university': 0.8,
            'academic': 0.8, 'learning': 0.8, 'education': 0.8,
            
        # Modern phishing techniques
        'covid': 1.2, 'pandemic': 1.2, 'vaccine': 1.2, 'stimulus': 1.4,
        'relief': 1.2, 'crypto': 1.6, 'bitcoin': 1.6, 'nft': 1.4,
        'ai': 1.2, 'machine learning': 1.2, 'blockchain': 1.4,
        
        # Advanced social engineering
        'ceo': 1.8, 'executive': 1.6, 'director': 1.5, 'manager': 1.4,
        'urgent request': 2.0, 'confidential': 1.8, 'internal': 1.6,
        'wire transfer': 2.0, 'invoice': 1.6, 'payment': 1.8,
        'refund': 1.6, 'overcharge': 1.5, 'billing': 1.4,
        
        # Technical manipulation
        'javascript': 1.8, 'iframe': 1.8, 'script': 1.6, 'malware': 2.0,
        'virus': 1.8, 'trojan': 1.8, 'hack': 1.8, 'breach': 1.8,
        'exploit': 1.9, 'vulnerability': 1.7, 'patch': 1.5,
        
        # Psychological triggers
        'limited time': 2.0, 'act now': 2.0, 'don\'t miss': 1.8,
        'exclusive': 1.6, 'special offer': 1.5, 'one time': 1.7,
        'guaranteed': 1.4, 'risk free': 1.3, 'no obligation': 1.2
        }
        
        # Legitimate indicators (negative weights)
        self.legitimate_indicators = {
            'meeting': -0.8, 'schedule': -0.8, 'appointment': -0.8,
            'conference': -0.6, 'workshop': -0.6, 'seminar': -0.6,
            'newsletter': -0.6, 'update': -0.4, 'notification': -0.4,
            'reminder': -0.6, 'invitation': -0.4, 'rsvp': -0.6
        }
        
    def extract_advanced_features(self, text):
        """Extract advanced features from text"""
        features = {}
        
        # Basic text features
        features['length'] = len(text)
        features['word_count'] = len(text.split())
        features['sentence_count'] = len(re.split(r'[.!?]+', text))
        features['avg_word_length'] = np.mean([len(word) for word in text.split()]) if text.split() else 0
        
        # Character features
        features['uppercase_ratio'] = sum(1 for c in text if c.isupper()) / len(text) if text else 0
        features['digit_ratio'] = sum(1 for c in text if c.isdigit()) / len(text) if text else 0
        features['punctuation_ratio'] = sum(1 for c in text if c in string.punctuation) / len(text) if text else 0
        
        # URL and email features
        url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\$\$,]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
        
        urls = re.findall(url_pattern, text)
        emails = re.findall(email_pattern, text)
        
        features['url_count'] = len(urls)
        features['email_count'] = len(emails)
        features['has_url'] = 1 if urls else 0
        features['has_email'] = 1 if emails else 0
        
        # Suspicious URL patterns
        suspicious_tlds = ['.tk', '.ml', '.ga', '.cf', '.xyz', '.pw', '.cc', '.ru', '.cn']
        features['suspicious_tld'] = 1 if any(tld in ' '.join(urls).lower() for tld in suspicious_tlds) else 0
        
        # Phishing indicator scores
        text_lower = text.lower()
        phishing_score = sum(weight for indicator, weight in self.phishing_indicators.items() 
                           if indicator in text_lower)
        legitimate_score = sum(weight for indicator, weight in self.legitimate_indicators.items() 
                             if indicator in text_lower)
        
        features['phishing_score'] = phishing_score
        features['legitimate_score'] = legitimate_score
        features['net_phishing_score'] = phishing_score + legitimate_score
        
        # Sentiment analysis
        try:
            blob = TextBlob(text)
            features['sentiment_polarity'] = blob.sentiment.polarity
            features['sentiment_subjectivity'] = blob.sentiment.subjectivity
        except:
            features['sentiment_polarity'] = 0
            features['sentiment_subjectivity'] = 0
        
        # Readability features
        features['flesch_score'] = self._calculate_flesch_score(text)
        
        # Repetition features
        words = text.lower().split()
        if words:
            word_freq = {}
            for word in words:
                word_freq[word] = word_freq.get(word, 0) + 1
            features['repetition_ratio'] = max(word_freq.values()) / len(words)
        else:
            features['repetition_ratio'] = 0
        
        # Advanced linguistic features
        features.update(self._extract_linguistic_features(text))
        
        # Behavioral features
        features.update(self._extract_behavioral_features(text))
        
        # Technical features
        features.update(self._extract_technical_features(text))
        
        return features
    
    def _extract_linguistic_features(self, text):
        """Extract advanced linguistic features"""
        features = {}
        
        # Grammar and style features
        features['exclamation_count'] = text.count('!')
        features['question_count'] = text.count('?')
        features['caps_ratio'] = sum(1 for c in text if c.isupper()) / len(text) if text else 0
        
        # Word complexity
        words = text.split()
        if words:
            avg_word_length = sum(len(word) for word in words) / len(words)
            features['avg_word_length'] = avg_word_length
            
            # Long word ratio
            long_words = sum(1 for word in words if len(word) > 6)
            features['long_word_ratio'] = long_words / len(words)
        else:
            features['avg_word_length'] = 0
            features['long_word_ratio'] = 0
        
        # Sentence structure
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        if sentences:
            features['avg_sentence_length'] = sum(len(s.split()) for s in sentences) / len(sentences)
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
        urgency_words = ['urgent', 'immediately', 'asap', 'now', 'hurry', 'quickly', 'fast']
        features['urgency_count'] = sum(1 for word in urgency_words if word in text_lower)
        
        # Authority indicators
        authority_words = ['ceo', 'manager', 'director', 'executive', 'boss', 'supervisor']
        features['authority_count'] = sum(1 for word in authority_words if word in text_lower)
        
        # Fear tactics
        fear_words = ['suspended', 'closed', 'terminated', 'blocked', 'frozen', 'locked']
        features['fear_count'] = sum(1 for word in fear_words if word in text_lower)
        
        # Greed tactics
        greed_words = ['free', 'win', 'prize', 'bonus', 'reward', 'gift', 'money']
        features['greed_count'] = sum(1 for word in greed_words if word in text_lower)
        
        # Social proof
        social_words = ['everyone', 'many', 'thousands', 'popular', 'trending']
        features['social_proof_count'] = sum(1 for word in social_words if word in text_lower)
        
        return features
    
    def _extract_technical_features(self, text):
        """Extract technical and security features"""
        features = {}
        
        # HTML/JavaScript features
        features['has_html'] = 1 if '<' in text and '>' in text else 0
        features['has_javascript'] = 1 if 'javascript' in text.lower() or 'script' in text.lower() else 0
        features['has_iframe'] = 1 if 'iframe' in text.lower() else 0
        
        # Suspicious patterns
        features['has_obfuscated_url'] = 1 if re.search(r'https?://[^\s]+', text) and len(re.findall(r'https?://[^\s]+', text)[0]) > 50 else 0
        
        # Email spoofing indicators
        features['has_spoofed_sender'] = 1 if re.search(r'from:\s*[^<]*<[^>]*>', text, re.IGNORECASE) else 0
        
        # Time-based features
        time_patterns = [r'\d{1,2}:\d{2}', r'\d{1,2}/\d{1,2}/\d{2,4}', r'\d{1,2}-\d{1,2}-\d{2,4}']
        features['time_mentions'] = sum(len(re.findall(pattern, text)) for pattern in time_patterns)
        
        return features
    
    def _calculate_flesch_score(self, text):
        """Calculate Flesch reading ease score"""
        try:
            sentences = re.split(r'[.!?]+', text)
            words = text.split()
            syllables = sum(self._count_syllables(word) for word in words)
            
            if len(sentences) == 0 or len(words) == 0:
                return 0
                
            avg_sentence_length = len(words) / len(sentences)
            avg_syllables_per_word = syllables / len(words)
            
            score = 206.835 - (1.015 * avg_sentence_length) - (84.6 * avg_syllables_per_word)
            return max(0, min(100, score))
        except:
            return 0
    
    def _count_syllables(self, word):
        """Count syllables in a word"""
        word = word.lower()
        vowels = 'aeiouy'
        syllable_count = 0
        prev_was_vowel = False
        
        for char in word:
            is_vowel = char in vowels
            if is_vowel and not prev_was_vowel:
                syllable_count += 1
            prev_was_vowel = is_vowel
        
        if word.endswith('e'):
            syllable_count -= 1
        if syllable_count == 0:
            syllable_count = 1
            
        return syllable_count
    
    def fit(self, X, y=None):
        """Fit the vectorizer"""
        # Fit TF-IDF
        self.tfidf.fit(X)
        
        # Extract advanced features for all texts
        advanced_features = []
        for text in X:
            features = self.extract_advanced_features(text)
            advanced_features.append(list(features.values()))
        
        # Store feature names
        self.tfidf_features_ = self.tfidf.get_feature_names_out()
        self.advanced_feature_names_ = list(self.extract_advanced_features("").keys())
        self.all_feature_names_ = list(self.tfidf_features_) + self.advanced_feature_names_
        
        return self
    
    def transform(self, X):
        """Transform texts to feature matrix"""
        # TF-IDF features
        tfidf_features = self.tfidf.transform(X).toarray()
        
        # Advanced features
        advanced_features = []
        for text in X:
            features = self.extract_advanced_features(text)
            advanced_features.append(list(features.values()))
        
        advanced_features = np.array(advanced_features)
        
        # Combine features
        return np.hstack([tfidf_features, advanced_features])
    
    def fit_transform(self, X, y=None):
        """Fit and transform"""
        return self.fit(X, y).transform(X)
    
    def get_feature_names_out(self):
        """Get feature names"""
        return np.array(self.all_feature_names_)

class OptimizedPhishingDetector:
    """Optimized phishing detector with multiple models and ensemble learning"""
    
    def __init__(self):
        self.models = {}
        self.ensemble_weights = {}
        self.vectorizer = AdvancedPhishingVectorizer()
        self.scaler = StandardScaler()
        self.pca = None  # Will be set dynamically based on data size
        self.use_pca = True
        
    def create_models(self):
        """Create multiple optimized models"""
        self.models = {
            'logistic_regression': LogisticRegression(
                max_iter=1000, 
                C=0.1, 
                class_weight='balanced',
                solver='liblinear',
                n_jobs=-1
            ),
            'random_forest': RandomForestClassifier(
                n_estimators=100,  # Reduced from 200
                max_depth=15,      # Reduced from 20
                min_samples_split=10,
                min_samples_leaf=4,
                class_weight='balanced',
                n_jobs=-1
            ),
            'extra_trees': ExtraTreesClassifier(
                n_estimators=100,
                max_depth=15,
                min_samples_split=10,
                min_samples_leaf=4,
                class_weight='balanced',
                n_jobs=-1
            ),
            'passive_aggressive': PassiveAggressiveClassifier(
                max_iter=1000,
                class_weight='balanced',
                n_jobs=-1
            )
        }
    
    def train_models(self, X_train, y_train, X_val, y_val):
        """Train all models with optimization"""
        print("Training optimized models...")
        
        # Create models
        self.create_models()
        
        # Transform data in batches to manage memory
        print("Transforming data with vectorizer...")
        with tqdm(total=1, desc="Vectorizing text") as pbar:
            X_train_tfidf = self.vectorizer.fit_transform(X_train)
            pbar.update(0.5)
            X_val_tfidf = self.vectorizer.transform(X_val)
            pbar.update(0.5)
        
        print(f"TF-IDF features shape: {X_train_tfidf.shape}")
        
        # Scale features
        print("Scaling features...")
        with tqdm(total=1, desc="Scaling features") as pbar:
            X_train_scaled = self.scaler.fit_transform(X_train_tfidf)
            pbar.update(0.5)
            X_val_scaled = self.scaler.transform(X_val_tfidf)
            pbar.update(0.5)
        
        # Clear memory
        del X_train_tfidf, X_val_tfidf
        gc.collect()
        
        # Determine if we need PCA based on memory constraints
        n_features = X_train_scaled.shape[1]
        n_samples = X_train_scaled.shape[0]
        
        # Calculate memory usage (rough estimate)
        memory_gb = (n_samples * n_features * 8) / (1024**3)  # 8 bytes per float64
        
        if memory_gb > 8:  # If more than 8GB, use PCA
            print(f"Large feature space detected ({memory_gb:.2f}GB), applying PCA...")
            n_components = min(2000, n_features // 2)  # Use half the features or 2000 max
            self.pca = PCA(n_components=n_components)
            
            with tqdm(total=2, desc="Applying PCA") as pbar:
                X_train_pca = self.pca.fit_transform(X_train_scaled)
                pbar.update(1)
                X_val_pca = self.pca.transform(X_val_scaled)
                pbar.update(1)
            
            print(f"PCA reduced features from {n_features} to {n_components}")
        else:
            print("Memory usage acceptable, skipping PCA")
            X_train_pca = X_train_scaled
            X_val_pca = X_val_scaled
            self.use_pca = False
        
        # Train each model with progress tracking and chunked training
        model_scores = {}
        model_names = list(self.models.keys())
        
        for i, (name, model) in enumerate(self.models.items()):
            print(f"\n{'='*50}")
            print(f"Training {name} ({i+1}/{len(model_names)})...")
            print(f"{'='*50}")
            
            start_time = time.time()
            
            try:
                # Set a timeout for each model (5 minutes max)
                timeout_seconds = 300
                print(f"Training with {timeout_seconds}s timeout...")
                
                # Use PCA features for most models, full features for RF
                if name == 'random_forest':
                    print("Using full features for Random Forest...")
                    with tqdm(total=1, desc=f"Training {name}") as pbar:
                        model.fit(X_train_scaled, y_train)
                        pbar.update(0.5)
                        print("Making predictions...")
                        y_pred = model.predict(X_val_scaled)
                        pbar.update(0.5)
                else:
                    print("Using PCA features...")
                    with tqdm(total=1, desc=f"Training {name}") as pbar:
                        # For very large datasets, use chunked training
                        if X_train_pca.shape[0] > 100000:
                            print("Large dataset detected, using chunked training...")
                            self._train_in_chunks(model, X_train_pca, y_train, pbar)
                        else:
                            print(f"Training on {X_train_pca.shape[0]} samples...")
                            model.fit(X_train_pca, y_train)
                            pbar.update(0.5)
                        
                        print("Making predictions...")
                        y_pred = model.predict(X_val_pca)
                        pbar.update(0.5)
                
                # Check if training took too long
                elapsed_time = time.time() - start_time
                if elapsed_time > timeout_seconds:
                    print(f"⚠️ {name} took {elapsed_time:.2f}s (exceeded {timeout_seconds}s timeout)")
                    model_scores[name] = 0.0
                    continue
                
                accuracy = accuracy_score(y_val, y_pred)
                model_scores[name] = accuracy
                print(f"✅ {name} completed in {elapsed_time:.2f}s - Accuracy: {accuracy:.4f}")
                
            except KeyboardInterrupt:
                print(f"\n⚠️ Training interrupted by user. Skipping {name}...")
                model_scores[name] = 0.0
                break
            except Exception as e:
                print(f"❌ Error training {name}: {str(e)}")
                print("Skipping this model and continuing...")
                model_scores[name] = 0.0
                continue
            
            # Clear memory after each model
            gc.collect()
            print(f"Memory cleared. Next model...")
        
        # Set ensemble weights based on performance
        successful_models = {name: score for name, score in model_scores.items() if score > 0}
        
        if not successful_models:
            print("❌ No models trained successfully! Using fallback...")
            # Fallback to just logistic regression
            fallback_model = LogisticRegression(max_iter=1000, C=0.1, class_weight='balanced', solver='liblinear', n_jobs=-1)
            print("Training fallback Logistic Regression...")
            fallback_model.fit(X_train_pca, y_train)
            y_pred = fallback_model.predict(X_val_pca)
            accuracy = accuracy_score(y_val, y_pred)
            print(f"Fallback model accuracy: {accuracy:.4f}")
            
            self.models = {'logistic_regression_fallback': fallback_model}
            self.ensemble_weights = {'logistic_regression_fallback': 1.0}
        else:
            total_score = sum(successful_models.values())
            self.ensemble_weights = {name: score/total_score for name, score in successful_models.items()}
            
            # Remove failed models
            self.models = {name: model for name, model in self.models.items() if name in successful_models}
        
        print(f"✅ Successfully trained {len(successful_models)} models")
        print(f"Ensemble weights: {self.ensemble_weights}")
        return model_scores
    
    def _train_in_chunks(self, model, X_train, y_train, pbar, chunk_size=50000):
        """Train model in chunks for memory efficiency"""
        n_samples = X_train.shape[0]
        n_chunks = (n_samples + chunk_size - 1) // chunk_size
        
        print(f"Training in {n_chunks} chunks of {chunk_size} samples each...")
        
        for i in range(n_chunks):
            start_idx = i * chunk_size
            end_idx = min((i + 1) * chunk_size, n_samples)
            
            print(f"Processing chunk {i+1}/{n_chunks} (samples {start_idx}-{end_idx})...")
            
            X_chunk = X_train[start_idx:end_idx]
            y_chunk = y_train[start_idx:end_idx]
            
            if i == 0:
                # First chunk - fit the model
                model.fit(X_chunk, y_chunk)
            else:
                # Subsequent chunks - partial fit if supported
                if hasattr(model, 'partial_fit'):
                    model.partial_fit(X_chunk, y_chunk)
                else:
                    # For models that don't support partial_fit, retrain on all data seen so far
                    X_all = X_train[:end_idx]
                    y_all = y_train[:end_idx]
                    model.fit(X_all, y_all)
            
            pbar.update(1.0 / n_chunks)
            
            # Clear chunk memory
            del X_chunk, y_chunk
            gc.collect()
    
    def predict(self, X):
        """Make ensemble prediction"""
        if not self.models:
            raise ValueError("Models not trained yet")
        
        # Transform data
        X_tfidf = self.vectorizer.transform(X)
        X_scaled = self.scaler.transform(X_tfidf)
        
        # Apply PCA if it was used during training
        if self.use_pca and self.pca is not None:
            X_pca = self.pca.transform(X_scaled)
        else:
            X_pca = X_scaled
        
        # Get predictions from all models
        predictions = []
        probabilities = []
        
        for name, model in self.models.items():
            if name == 'random_forest':
                pred = model.predict(X_scaled)
                prob = model.predict_proba(X_scaled)
            else:
                pred = model.predict(X_pca)
                prob = model.predict_proba(X_pca)
            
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
            'use_pca': self.use_pca,
            'models': self.models,
            'ensemble_weights': self.ensemble_weights
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load the complete model"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.vectorizer = model_data['vectorizer']
        self.scaler = model_data['scaler']
        self.pca = model_data.get('pca', None)
        self.use_pca = model_data.get('use_pca', True)
        self.models = model_data['models']
        self.ensemble_weights = model_data['ensemble_weights']
        
        print(f"Model loaded from {filepath}")

def load_and_preprocess_datasets():
    """Load and preprocess all datasets with advanced techniques"""
    print("Loading and preprocessing datasets...")
    
    datasets = []
    dataset_configs = [
        {'path': 'data/CEAS_08.csv', 'name': 'CEAS_08', 'text_col': 'body', 'label_col': 'label'},
        {'path': 'data/Enron.csv', 'name': 'Enron', 'text_col': 'body', 'label_col': 'label'},
        {'path': 'data/Ling.csv', 'name': 'Ling', 'text_col': 'body', 'label_col': 'label'},
        {'path': 'data/Nazario.csv', 'name': 'Nazario', 'text_col': 'body', 'label_col': 'label'},
        {'path': 'data/Nigerian_Fraud.csv', 'name': 'Nigerian_Fraud', 'text_col': 'body', 'label_col': 'label'},
        {'path': 'data/phishing_email.csv', 'name': 'Original', 'text_col': None, 'label_col': 'label'},
        {'path': 'data/spam_assassin.csv', 'name': 'SpamAssassin', 'text_col': 'text', 'label_col': 'target'},
        {'path': 'data/educational_phishing_examples.csv', 'name': 'Educational', 'text_col': 'content', 'label_col': 'label'},
        {'path': 'data/enron_spam_data.csv', 'name': 'Enron_Spam', 'text_col': 'Message', 'label_col': 'Spam/Ham'},
        {'path': 'data/enron_data_fraud_labeled.csv', 'name': 'Enron_Fraud', 'text_col': 'Body', 'label_col': 'Label'}
    ]
    
    for config in tqdm(dataset_configs, desc="Loading datasets"):
        try:
            if not os.path.exists(config['path']):
                print(f"Skipping {config['name']} - file not found")
                continue
                
            data = pd.read_csv(config['path'])
            print(f"Loaded {config['name']}: {len(data)} emails")
            
            # Auto-detect columns if not specified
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
                print(f"Skipping {config['name']} - required columns not found")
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
                print(f"Processed {config['name']}: {len(processed_data)} valid emails")
            
        except Exception as e:
            print(f"Error processing {config['name']}: {e}")
            continue
    
    if datasets:
        combined_df = pd.concat(datasets, ignore_index=True)
        combined_df.drop_duplicates(subset=['text'], inplace=True)
        print(f"Combined dataset: {len(combined_df)} emails")
        print(f"Label distribution: {combined_df['label'].value_counts()}")
        return combined_df
    else:
        print("No datasets were successfully loaded")
        return None

def train_optimized_model():
    """Train the optimized model"""
    print("Starting optimized model training...")
    
    # Load data
    data = load_and_preprocess_datasets()
    if data is None:
        return None
    
    # Keep full dataset for maximum accuracy
    print(f"Using full dataset size: {len(data)}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        data['text'], data['label'], 
        test_size=0.2, random_state=42, stratify=data['label']
    )
    
    # Further split training data for validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, 
        test_size=0.2, random_state=42, stratify=y_train
    )
    
    print(f"Training set: {len(X_train)}")
    print(f"Validation set: {len(X_val)}")
    print(f"Test set: {len(X_test)}")
    
    # Create and train detector
    detector = OptimizedPhishingDetector()
    model_scores = detector.train_models(X_train, y_train, X_val, y_val)
    
    # Test on final test set
    y_pred, y_prob = detector.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\nFinal Test Accuracy: {test_accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save model
    detector.save_model('optimized_phishing_detector.pkl')
    
    return detector

if __name__ == "__main__":
    # Train the optimized model
    detector = train_optimized_model()
    
    if detector:
        print("Model training completed successfully!")
        
        # Test with sample emails
        test_emails = [
            "Urgent: Your account will be suspended. Click here to verify immediately!",
            "Meeting scheduled for tomorrow at 2 PM in the conference room.",
            "Congratulations! You've won $1,000,000! Click here to claim your prize now!"
        ]
        
        print("\nTesting with sample emails:")
        for i, email in enumerate(test_emails, 1):
            pred, prob = detector.predict([email])
            print(f"Email {i}: {email}")
            print(f"Prediction: {'Phishing' if pred[0] == 1 else 'Legitimate'}")
            print(f"Confidence: {prob[0].max():.4f}")
            print()
    else:
        print("Model training failed!")
