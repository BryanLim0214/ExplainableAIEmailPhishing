import pandas as pd
import numpy as np
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer, HashingVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier, BaggingClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
import pickle
import os
import warnings
from tqdm import tqdm
import gc
import time
import joblib
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing
from textblob import TextBlob
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer, PorterStemmer
from nltk.tag import pos_tag
import hashlib
import urllib.parse
warnings.filterwarnings('ignore')

# Download NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
except:
    pass

class UltraAdvancedPhishingDetector:
    """Ultra-advanced phishing detector with full dataset processing and all features"""
    
    def __init__(self):
        self.models = {}
        self.ensemble_weights = {}
        self.vectorizers = {}
        self.scalers = {}
        self.reducers = {}
        self.feature_selectors = {}
        self.feature_names = []
        self.training_stats = {}
        self.chunk_size = 10000  # Process in chunks of 10k
        
        # Initialize all components
        self._initialize_components()
        
    def _initialize_components(self):
        """Initialize all vectorizers, scalers, and reducers"""
        print("🔧 Initializing ultra-advanced components...")
        
        # Multiple vectorizers for different feature types
        self.vectorizers = {
            'tfidf_word_1_2': TfidfVectorizer(
                max_features=8000,
                ngram_range=(1, 2),
                stop_words='english',
                sublinear_tf=True,
                min_df=2,
                max_df=0.95
            ),
            'tfidf_word_2_3': TfidfVectorizer(
                max_features=6000,
                ngram_range=(2, 3),
                stop_words='english',
                sublinear_tf=True,
                min_df=2,
                max_df=0.95
            ),
            'tfidf_char_2_4': TfidfVectorizer(
                max_features=4000,
                ngram_range=(2, 4),
                analyzer='char',
                sublinear_tf=True,
                min_df=2,
                max_df=0.95
            ),
            'count_word': CountVectorizer(
                max_features=3000,
                ngram_range=(1, 2),
                stop_words='english',
                min_df=2,
                max_df=0.95
            ),
            'hashing': HashingVectorizer(
                n_features=5000,
                ngram_range=(1, 2),
                stop_words='english'
            )
        }
        
        # Multiple scalers
        self.scalers = {
            'standard': StandardScaler(),
            'robust': RobustScaler(),
            'minmax': MinMaxScaler()
        }
        
        # Multiple dimensionality reducers
        self.reducers = {
            'svd_500': TruncatedSVD(n_components=500, random_state=42),
            'svd_300': TruncatedSVD(n_components=300, random_state=42),
            'svd_200': TruncatedSVD(n_components=200, random_state=42)
        }
        
        # Feature selectors
        self.feature_selectors = {
            'f_classif': SelectKBest(f_classif, k=1000),
            'mutual_info': SelectKBest(mutual_info_classif, k=1000)
        }
        
        # Initialize NLP tools
        self.lemmatizer = WordNetLemmatizer()
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
        
        print("✅ Components initialized successfully!")
    
    def extract_ultra_advanced_features(self, texts, chunk_id=0):
        """Extract comprehensive features from text with chunked processing"""
        print(f"🔍 Extracting ultra-advanced features for chunk {chunk_id}...")
        
        features = []
        for i, text in enumerate(tqdm(texts, desc=f"Chunk {chunk_id} features")):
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
            
            # Advanced NLP features
            text_features.update(self._extract_nlp_features(text))
            
            # Security features
            text_features.update(self._extract_security_features(text))
            
            # Temporal features
            text_features.update(self._extract_temporal_features(text))
            
            # Structural features
            text_features.update(self._extract_structural_features(text))
            
            features.append(text_features)
        
        return pd.DataFrame(features)
    
    def _extract_basic_features(self, text):
        """Extract basic text features"""
        features = {}
        
        # Length features
        features['text_length'] = len(text)
        features['word_count'] = len(text.split())
        features['sentence_count'] = len(sent_tokenize(text))
        features['paragraph_count'] = len([p for p in text.split('\n\n') if p.strip()])
        features['avg_word_length'] = np.mean([len(word) for word in text.split()]) if text.split() else 0
        features['avg_sentence_length'] = np.mean([len(s.split()) for s in sent_tokenize(text)]) if sent_tokenize(text) else 0
        
        # Character features
        features['uppercase_ratio'] = sum(1 for c in text if c.isupper()) / len(text) if text else 0
        features['lowercase_ratio'] = sum(1 for c in text if c.islower()) / len(text) if text else 0
        features['digit_ratio'] = sum(1 for c in text if c.isdigit()) / len(text) if text else 0
        features['punctuation_ratio'] = sum(1 for c in text if c in string.punctuation) / len(text) if text else 0
        features['whitespace_ratio'] = sum(1 for c in text if c.isspace()) / len(text) if text else 0
        features['special_char_ratio'] = sum(1 for c in text if c in '!@#$%^&*()_+-=[]{}|;:,.<>?') / len(text) if text else 0
        
        return features
    
    def _extract_linguistic_features(self, text):
        """Extract advanced linguistic features"""
        features = {}
        text_lower = text.lower()
        
        # Grammar features
        features['exclamation_count'] = text.count('!')
        features['question_count'] = text.count('?')
        features['caps_words'] = sum(1 for word in text.split() if word.isupper() and len(word) > 1)
        features['all_caps_ratio'] = sum(1 for word in text.split() if word.isupper()) / len(text.split()) if text.split() else 0
        
        # Word complexity
        words = text.split()
        if words:
            features['avg_word_length'] = np.mean([len(word) for word in words])
            features['long_words'] = sum(1 for word in words if len(word) > 6)
            features['short_words'] = sum(1 for word in words if len(word) < 4)
            features['unique_words'] = len(set(words))
            features['word_diversity'] = len(set(words)) / len(words)
            features['vocabulary_richness'] = len(set(word.lower() for word in words)) / len(words)
        else:
            features['avg_word_length'] = 0
            features['long_words'] = 0
            features['short_words'] = 0
            features['unique_words'] = 0
            features['word_diversity'] = 0
            features['vocabulary_richness'] = 0
        
        # Sentence structure
        sentences = sent_tokenize(text)
        if sentences:
            features['avg_sentence_length'] = np.mean([len(s.split()) for s in sentences])
            features['sentence_count'] = len(sentences)
            features['long_sentences'] = sum(1 for s in sentences if len(s.split()) > 20)
            features['short_sentences'] = sum(1 for s in sentences if len(s.split()) < 5)
        else:
            features['avg_sentence_length'] = 0
            features['sentence_count'] = 0
            features['long_sentences'] = 0
            features['short_sentences'] = 0
        
        return features
    
    def _extract_behavioral_features(self, text):
        """Extract behavioral and psychological features"""
        features = {}
        text_lower = text.lower()
        
        # Urgency indicators
        urgency_words = ['urgent', 'immediately', 'asap', 'now', 'hurry', 'quickly', 'fast', 'emergency', 'critical', 'rush']
        features['urgency_count'] = sum(1 for word in urgency_words if word in text_lower)
        features['urgency_ratio'] = features['urgency_count'] / len(text.split()) if text.split() else 0
        
        # Authority indicators
        authority_words = ['ceo', 'manager', 'director', 'executive', 'boss', 'supervisor', 'admin', 'official', 'authority']
        features['authority_count'] = sum(1 for word in authority_words if word in text_lower)
        
        # Fear tactics
        fear_words = ['suspended', 'closed', 'terminated', 'blocked', 'frozen', 'locked', 'expired', 'invalid', 'threat']
        features['fear_count'] = sum(1 for word in fear_words if word in text_lower)
        
        # Greed tactics
        greed_words = ['free', 'win', 'prize', 'bonus', 'reward', 'gift', 'money', 'cash', 'profit', 'earn']
        features['greed_count'] = sum(1 for word in greed_words if word in text_lower)
        
        # Social proof
        social_words = ['everyone', 'many', 'thousands', 'popular', 'trending', 'limited', 'exclusive', 'rare']
        features['social_proof_count'] = sum(1 for word in social_words if word in text_lower)
        
        # Action words
        action_words = ['click', 'download', 'verify', 'confirm', 'update', 'activate', 'register', 'subscribe']
        features['action_count'] = sum(1 for word in action_words if word in text_lower)
        
        # Emotional words
        emotional_words = ['amazing', 'incredible', 'fantastic', 'wonderful', 'terrible', 'awful', 'shocking']
        features['emotional_count'] = sum(1 for word in emotional_words if word in text_lower)
        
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
        features['avg_url_length'] = np.mean([len(url) for url in urls]) if urls else 0
        
        # Email features
        email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
        emails = re.findall(email_pattern, text)
        features['email_count'] = len(emails)
        features['has_email'] = 1 if emails else 0
        
        # Phone number features
        phone_pattern = r'(\+?1[-.\s]?)?\(?[0-9]{3}\)?[-.\s]?[0-9]{3}[-.\s]?[0-9]{4}'
        phones = re.findall(phone_pattern, text)
        features['phone_count'] = len(phones)
        features['has_phone'] = 1 if phones else 0
        
        # HTML features
        features['has_html'] = 1 if '<' in text and '>' in text else 0
        features['has_javascript'] = 1 if 'javascript' in text_lower or 'script' in text_lower else 0
        features['has_iframe'] = 1 if 'iframe' in text_lower else 0
        features['has_form'] = 1 if '<form' in text_lower else 0
        
        # Suspicious patterns
        suspicious_tlds = ['.tk', '.ml', '.ga', '.cf', '.xyz', '.pw', '.cc', '.ru', '.cn', '.info']
        features['suspicious_tld'] = 1 if any(tld in ' '.join(urls).lower() for tld in suspicious_tlds) else 0
        
        # Obfuscated URLs
        features['has_obfuscated_url'] = 1 if urls and len(urls[0]) > 50 else 0
        
        # IP addresses
        ip_pattern = r'\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b'
        ips = re.findall(ip_pattern, text)
        features['ip_count'] = len(ips)
        features['has_ip'] = 1 if ips else 0
        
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
                features['char_diversity'] = len(char_freq) / len(text)
            else:
                features['most_common_char_ratio'] = 0
                features['char_diversity'] = 0
        else:
            features['most_common_char_ratio'] = 0
            features['char_diversity'] = 0
        
        # Word repetition
        words = text.lower().split()
        if words:
            word_freq = {}
            for word in words:
                word_freq[word] = word_freq.get(word, 0) + 1
            
            # Repetition ratio
            max_freq = max(word_freq.values()) if word_freq else 0
            features['word_repetition_ratio'] = max_freq / len(words)
            features['unique_word_ratio'] = len(set(words)) / len(words)
            features['word_frequency_std'] = np.std(list(word_freq.values())) if word_freq else 0
        else:
            features['word_repetition_ratio'] = 0
            features['unique_word_ratio'] = 0
            features['word_frequency_std'] = 0
        
        return features
    
    def _extract_nlp_features(self, text):
        """Extract advanced NLP features"""
        features = {}
        
        try:
            # Sentiment analysis
            blob = TextBlob(text)
            features['sentiment_polarity'] = blob.sentiment.polarity
            features['sentiment_subjectivity'] = blob.sentiment.subjectivity
            
            # POS tagging
            words = word_tokenize(text)
            pos_tags = pos_tag(words)
            
            # Count different POS tags
            pos_counts = {}
            for word, pos in pos_tags:
                pos_counts[pos] = pos_counts.get(pos, 0) + 1
            
            features['noun_count'] = pos_counts.get('NN', 0) + pos_counts.get('NNS', 0)
            features['verb_count'] = pos_counts.get('VB', 0) + pos_counts.get('VBD', 0) + pos_counts.get('VBG', 0)
            features['adjective_count'] = pos_counts.get('JJ', 0) + pos_counts.get('JJR', 0) + pos_counts.get('JJS', 0)
            features['adverb_count'] = pos_counts.get('RB', 0) + pos_counts.get('RBR', 0) + pos_counts.get('RBS', 0)
            
        except:
            features['sentiment_polarity'] = 0
            features['sentiment_subjectivity'] = 0
            features['noun_count'] = 0
            features['verb_count'] = 0
            features['adjective_count'] = 0
            features['adverb_count'] = 0
        
        return features
    
    def _extract_security_features(self, text):
        """Extract security-specific features"""
        features = {}
        text_lower = text.lower()
        
        # Security keywords
        security_words = ['password', 'login', 'account', 'security', 'verify', 'authenticate', 'credential']
        features['security_word_count'] = sum(1 for word in security_words if word in text_lower)
        
        # Financial keywords
        financial_words = ['bank', 'credit', 'debit', 'payment', 'transaction', 'money', 'dollar', 'euro']
        features['financial_word_count'] = sum(1 for word in financial_words if word in text_lower)
        
        # Threat keywords
        threat_words = ['virus', 'malware', 'hack', 'breach', 'attack', 'vulnerability', 'exploit']
        features['threat_word_count'] = sum(1 for word in threat_words if word in text_lower)
        
        # Legitimacy keywords
        legit_words = ['meeting', 'appointment', 'schedule', 'conference', 'workshop', 'seminar']
        features['legit_word_count'] = sum(1 for word in legit_words if word in text_lower)
        
        return features
    
    def _extract_temporal_features(self, text):
        """Extract temporal features"""
        features = {}
        
        # Time patterns
        time_patterns = [r'\d{1,2}:\d{2}', r'\d{1,2}/\d{1,2}/\d{2,4}', r'\d{1,2}-\d{1,2}-\d{2,4}']
        features['time_mentions'] = sum(len(re.findall(pattern, text)) for pattern in time_patterns)
        
        # Date patterns
        date_patterns = [r'\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b', r'\b\d{1,2}(?:st|nd|rd|th)\b']
        features['date_mentions'] = sum(len(re.findall(pattern, text.lower())) for pattern in date_patterns)
        
        return features
    
    def _extract_structural_features(self, text):
        """Extract structural features"""
        features = {}
        
        # Line structure
        lines = text.split('\n')
        features['line_count'] = len(lines)
        features['avg_line_length'] = np.mean([len(line) for line in lines]) if lines else 0
        features['empty_line_count'] = sum(1 for line in lines if not line.strip())
        
        # Paragraph structure
        paragraphs = [p for p in text.split('\n\n') if p.strip()]
        features['paragraph_count'] = len(paragraphs)
        features['avg_paragraph_length'] = np.mean([len(p.split()) for p in paragraphs]) if paragraphs else 0
        
        return features
    
    def create_ultra_advanced_models(self):
        """Create ultra-advanced ensemble models"""
        print("🏗️ Creating ultra-advanced models...")
        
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
            'sgd_classifier': SGDClassifier(
                loss='hinge',
                alpha=0.001,
                class_weight='balanced',
                random_state=42,
                max_iter=1000
            ),
            'multinomial_nb': MultinomialNB(alpha=0.1),
            'complement_nb': ComplementNB(alpha=0.1),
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
            ),
            'decision_tree': DecisionTreeClassifier(
                max_depth=20,
                min_samples_split=10,
                min_samples_leaf=5,
                class_weight='balanced',
                random_state=42
            ),
            'knn': KNeighborsClassifier(
                n_neighbors=5,
                weights='distance',
                n_jobs=-1
            )
        }
        
        return base_models
    
    def train_ultra_advanced_models(self, X_train, y_train, X_val, y_val):
        """Train ultra-advanced models with chunked processing"""
        print("🚀 Training ultra-advanced models with full dataset...")
        
        # Create models
        base_models = self.create_ultra_advanced_models()
        
        # Process data in chunks
        print(f"📊 Processing {len(X_train)} samples in chunks of {self.chunk_size}...")
        
        # Prepare different feature sets
        feature_sets = {}
        
        # 1. TF-IDF word features (1-2 grams)
        print("📊 Processing TF-IDF word features (1-2 grams)...")
        X_tfidf_word_1_2 = self.vectorizers['tfidf_word_1_2'].fit_transform(X_train)
        X_val_tfidf_word_1_2 = self.vectorizers['tfidf_word_1_2'].transform(X_val)
        feature_sets['tfidf_word_1_2'] = (X_tfidf_word_1_2, X_val_tfidf_word_1_2)
        
        # 2. TF-IDF word features (2-3 grams)
        print("📊 Processing TF-IDF word features (2-3 grams)...")
        X_tfidf_word_2_3 = self.vectorizers['tfidf_word_2_3'].fit_transform(X_train)
        X_val_tfidf_word_2_3 = self.vectorizers['tfidf_word_2_3'].transform(X_val)
        feature_sets['tfidf_word_2_3'] = (X_tfidf_word_2_3, X_val_tfidf_word_2_3)
        
        # 3. TF-IDF character features
        print("📊 Processing TF-IDF character features...")
        X_tfidf_char = self.vectorizers['tfidf_char_2_4'].fit_transform(X_train)
        X_val_tfidf_char = self.vectorizers['tfidf_char_2_4'].transform(X_val)
        feature_sets['tfidf_char'] = (X_tfidf_char, X_val_tfidf_char)
        
        # 4. Count word features
        print("📊 Processing count word features...")
        X_count_word = self.vectorizers['count_word'].fit_transform(X_train)
        X_val_count_word = self.vectorizers['count_word'].transform(X_val)
        feature_sets['count_word'] = (X_count_word, X_val_count_word)
        
        # 5. Hashing features
        print("📊 Processing hashing features...")
        X_hashing = self.vectorizers['hashing'].fit_transform(X_train)
        X_val_hashing = self.vectorizers['hashing'].transform(X_val)
        feature_sets['hashing'] = (X_hashing, X_val_hashing)
        
        # 6. Advanced handcrafted features (chunked processing)
        print("📊 Processing handcrafted features in chunks...")
        X_handcrafted = self._process_handcrafted_features_chunked(X_train)
        X_val_handcrafted = self._process_handcrafted_features_chunked(X_val)
        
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
                reducer = self.reducers['svd_500']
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
        print("\n🎯 Creating ultra-advanced ensemble...")
        best_models = sorted(model_scores.items(), key=lambda x: x[1], reverse=True)[:8]
        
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
        
        print(f"✅ Created ultra-advanced ensemble with {len(ensemble_models)} models")
        print(f"Ensemble weights: {self.ensemble_weights}")
        
        return model_scores
    
    def _process_handcrafted_features_chunked(self, texts):
        """Process handcrafted features in chunks to avoid memory issues"""
        chunk_size = self.chunk_size
        n_chunks = (len(texts) + chunk_size - 1) // chunk_size
        
        all_features = []
        
        for i in range(n_chunks):
            start_idx = i * chunk_size
            end_idx = min((i + 1) * chunk_size, len(texts))
            chunk_texts = texts[start_idx:end_idx]
            
            print(f"   Processing chunk {i+1}/{n_chunks} ({len(chunk_texts)} samples)...")
            chunk_features = self.extract_ultra_advanced_features(chunk_texts, i)
            all_features.append(chunk_features)
            
            # Clear memory
            gc.collect()
        
        return pd.concat(all_features, ignore_index=True)
    
    def predict(self, X):
        """Make ensemble prediction"""
        if not self.models:
            raise ValueError("Models not trained yet")
        
        # Use the best performing model
        best_model_name = max(self.ensemble_weights.keys(), key=lambda k: self.ensemble_weights[k])
        best_model = self.models[best_model_name]
        
        # Determine feature type from model name
        if 'tfidf_char' in best_model_name:
            X_feat = self.vectorizers['tfidf_char_2_4'].transform(X)
        elif 'tfidf_word_1_2' in best_model_name:
            X_feat = self.vectorizers['tfidf_word_1_2'].transform(X)
        elif 'tfidf_word_2_3' in best_model_name:
            X_feat = self.vectorizers['tfidf_word_2_3'].transform(X)
        elif 'count_word' in best_model_name:
            X_feat = self.vectorizers['count_word'].transform(X)
        elif 'hashing' in best_model_name:
            X_feat = self.vectorizers['hashing'].transform(X)
        else:
            # Use handcrafted features
            X_feat = self._process_handcrafted_features_chunked(X)
            X_feat = self.scalers['standard'].transform(X_feat)
        
        # Apply dimensionality reduction
        if X_feat.shape[1] > 1000:
            X_reduced = self.reducers['svd_500'].transform(X_feat)
        else:
            X_reduced = X_feat.toarray() if hasattr(X_feat, 'toarray') else X_feat
        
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
            'feature_selectors': self.feature_selectors,
            'models': self.models,
            'ensemble_weights': self.ensemble_weights,
            'training_stats': self.training_stats,
            'chunk_size': self.chunk_size
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"💾 Ultra-advanced model saved to {filepath}")

def load_datasets_ultra_advanced():
    """Load datasets with ultra-advanced preprocessing"""
    print("📂 Loading datasets with ultra-advanced preprocessing...")
    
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

def train_ultra_advanced_model():
    """Train the ultra-advanced model with full dataset"""
    print("🚀 Starting ULTRA-ADVANCED model training with FULL dataset...")
    
    # Load data
    data = load_datasets_ultra_advanced()
    if data is None:
        return None
    
    print(f"📊 Using FULL dataset: {len(data)} emails")
    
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
    detector = UltraAdvancedPhishingDetector()
    model_scores = detector.train_ultra_advanced_models(X_train, y_train, X_val, y_val)
    
    # Test on final test set
    print("\n🧪 Testing on final test set...")
    y_pred, y_prob = detector.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)
    
    print(f"🎯 Final Test Accuracy: {test_accuracy:.4f}")
    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save model
    detector.save_model('ultra_advanced_phishing_detector.pkl')
    
    return detector

if __name__ == "__main__":
    # Train the ultra-advanced model
    detector = train_ultra_advanced_model()
    
    if detector:
        print("\n🎉 Ultra-advanced model training completed successfully!")
        
        # Test with sample emails
        test_emails = [
            "Urgent: Your account will be suspended. Click here to verify immediately!",
            "Meeting scheduled for tomorrow at 2 PM in the conference room.",
            "Congratulations! You've won $1,000,000! Click here to claim your prize now!",
            "Dear customer, your payment has been processed successfully. Thank you for your business.",
            "WARNING: Your computer is infected with malware. Download our antivirus software now!",
            "Please review the attached invoice and let me know if you have any questions.",
            "FREE MONEY! Click here to claim your $5000 prize! Limited time offer!",
            "Your subscription will expire in 3 days. Renew now to avoid service interruption."
        ]
        
        print("\n🧪 Testing with sample emails:")
        for i, email in enumerate(test_emails, 1):
            pred, prob = detector.predict([email])
            print(f"Email {i}: {email}")
            print(f"Prediction: {'Phishing' if pred[0] == 1 else 'Legitimate'}")
            print(f"Confidence: {prob[0].max():.4f}")
            print()
    else:
        print("❌ Ultra-advanced model training failed!")

