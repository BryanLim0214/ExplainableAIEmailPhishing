from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
import re
import numpy as np


class EnhancedPhishingVectorizer(BaseEstimator, TransformerMixin):
    def __init__(self):
        # Base TF-IDF vectorizer
        self.tfidf = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            stop_words='english'
        )

        # Modern phishing indicators with weights
        # Note the emphasis on educational terms
        self.modern_indicators = {
            # Traditional indicators
            'urgent': 1.5,
            'verify': 1.5,
            'password': 1.5,
            'account': 1.3,
            'security': 1.3,
            'update': 1.3,
            'bank': 1.3,
            'credit': 1.3,

            # New/evolved indicators
            'click': 2.0,  # Highest weight based on your data
            'link': 1.8,
            'confirm': 1.4,
            'validate': 1.4,
            'login': 1.4,
            'access': 1.3,
            'limited': 1.3,

            # Educational-specific indicators
            'student': 1.2,
            'faculty': 1.2,
            'course': 1.2,
            'registration': 1.4,
            'learning': 1.3,
            'educational': 1.3,
            'academic': 1.2,
            'workshop': 1.2,
            'certificate': 1.3,
            'civic': 1.3,  # Specific to your misclassified example
            'grant': 1.3,
            'scholarship': 1.3,
            'conference': 1.2,
            'webinar': 1.2,
            'enrollment': 1.3
        }

        # Initialize attributes for feature names and importances
        self.feature_names_ = None
        self.feature_importances_ = None

    def fit(self, X, y=None):
        # Fit the TF-IDF vectorizer
        self.tfidf.fit(X)

        # Store feature names
        tfidf_features = list(self.tfidf.get_feature_names_out())
        self.feature_names_ = tfidf_features + ['indicator_score']

        # Calculate feature importances if labels are provided
        if y is not None:
            X_transformed = self.transform(X)
            self.feature_importances_ = self._calculate_feature_importances(X_transformed, y)

        return self

    def transform(self, X):
        # Get base TF-IDF features
        X_tfidf = self.tfidf.transform(X).toarray()

        # Initialize indicator scores array
        indicator_scores = np.zeros((len(X), 1))

        # Calculate indicator scores
        for i, text in enumerate(X):
            text_lower = text.lower()
            score = 0
            for indicator, weight in self.modern_indicators.items():
                if indicator in text_lower:
                    score += weight
            indicator_scores[i] = score

        # Combine TF-IDF features with indicator scores
        return np.hstack((X_tfidf, indicator_scores))

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)

    def get_feature_names_out(self):
        """Return feature names"""
        if self.feature_names_ is None:
            raise ValueError("Vectorizer has not been fitted yet.")
        return np.array(self.feature_names_)

    def get_feature_importances(self):
        """Return feature importances as a dictionary"""
        if self.feature_importances_ is None:
            raise ValueError("Feature importances have not been calculated yet.")

        # Convert to dictionary format
        importance_dict = {}
        for name, importance in zip(self.feature_names_, self.feature_importances_):
            importance_dict[name] = float(importance)  # Convert numpy float to Python float

        return importance_dict

    def _calculate_feature_importances(self, X, y):
        """Calculate feature importances based on correlation with labels"""
        importances = []

        for j in range(X.shape[1]):
            # Calculate correlation between feature and labels
            feature_values = X[:, j]
            correlation = np.corrcoef(feature_values, y)[0, 1]
            importances.append(abs(correlation) if not np.isnan(correlation) else 0)

        return np.array(importances)

    def _extract_url_features(self, text):
        """Extract features related to URLs in the text"""
        url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\$\$,]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        urls = re.findall(url_pattern, text)

        features = {
            'url_count': len(urls),
            'has_url': 1 if urls else 0,
            'suspicious_tld': 0
        }

        suspicious_tlds = ['.xyz', '.tk', '.pw', '.cc', '.ru', '.cn']
        for url in urls:
            if any(tld in url.lower() for tld in suspicious_tlds):
                features['suspicious_tld'] = 1
                break

        return features

    def _extract_email_features(self, text):
        """Extract features related to email addresses"""
        email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
        emails = re.findall(email_pattern, text)

        return {
            'email_count': len(emails),
            'has_email': 1 if emails else 0
        }

    def _extract_urgency_features(self, text):
        """Extract features related to urgency and pressure tactics"""
        text_lower = text.lower()
        urgency_count = sum(1 for indicator in self.modern_indicators
                            if 'urgent' in indicator and indicator in text_lower)

        return {
            'urgency_count': urgency_count,
            'has_urgency': 1 if urgency_count > 0 else 0
        }

    def _extract_monetary_features(self, text):
        """Extract features related to monetary terms"""
        money_pattern = r'[\$£€][0-9,.]+'
        money_mentions = re.findall(money_pattern, text)

        money_words = ['money', 'payment', 'transfer', 'bank', 'account',
                       'credit', 'debit', 'cash', 'wire', 'transaction']

        text_lower = text.lower()
        return {
            'money_symbol_count': len(money_mentions),
            'money_word_count': sum(1 for word in money_words if word in text_lower),
            'has_money_mention': 1 if money_mentions or any(word in text_lower for word in money_words) else 0
        }