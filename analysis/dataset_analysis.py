# analysis/dataset_analysis.py

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


class DatasetAnalyzer:
    def __init__(self, feature_mapper):
        self.feature_mapper = feature_mapper

    def analyze_educational_dataset(self, educational_data, model):
        """Detailed analysis of educational dataset"""
        analysis_results = {
            'dataset_statistics': self._get_dataset_statistics(educational_data),
            'content_analysis': self._analyze_content(educational_data),
            'model_performance': self._analyze_model_performance(educational_data, model),
            'feature_analysis': self._analyze_features(educational_data, model)
        }
        return analysis_results

    def _get_dataset_statistics(self, data):
        """Get basic statistics about the dataset"""
        return {
            'total_samples': len(data),
            'class_distribution': data['label'].value_counts().to_dict(),
            'avg_text_length': data['processed_text'].str.len().mean(),
            'text_length_std': data['processed_text'].str.len().std()
        }

    def _analyze_content(self, data):
        """Analyze content patterns in the dataset"""
        content_analysis = {
            'common_patterns': self._extract_common_patterns(data),
            'text_complexity': self._analyze_text_complexity(data)
        }
        return content_analysis

    def _extract_common_patterns(self, data):
        """Extract common patterns from the text"""
        # Example patterns to look for
        patterns = {
            'urls': data['processed_text'].str.contains('http|www').mean(),
            'money_mentions': data['processed_text'].str.contains('money|dollar|payment').mean(),
            'urgency_terms': data['processed_text'].str.contains('urgent|immediate|now').mean(),
            'security_terms': data['processed_text'].str.contains('security|password|account').mean()
        }
        return patterns

    def _analyze_text_complexity(self, data):
        """Analyze text complexity metrics"""
        complexity_metrics = {
            'avg_word_count': data['processed_text'].str.split().str.len().mean(),
            'unique_words_ratio': self._calculate_unique_words_ratio(data)
        }
        return complexity_metrics

    def _calculate_unique_words_ratio(self, data):
        """Calculate ratio of unique words to total words"""
        all_words = ' '.join(data['processed_text']).split()
        unique_words = set(all_words)
        return len(unique_words) / len(all_words) if all_words else 0

    def _analyze_model_performance(self, data, model):
        """Analyze model performance on the dataset"""
        if len(data) < 2:  # Need at least 2 samples for meaningful analysis
            return {
                'warning': 'Insufficient data for performance analysis',
                'sample_size': len(data)
            }

        predictions = model.predict(data['processed_text'])
        probabilities = model.predict_proba(data['processed_text'])

        performance = {
            'accuracy': accuracy_score(data['label'], predictions),
            'confidence_stats': {
                'mean': np.mean(np.max(probabilities, axis=1)),
                'std': np.std(np.max(probabilities, axis=1))
            }
        }

        # Add precision, recall, f1
        precision, recall, f1, _ = precision_recall_fscore_support(
            data['label'],
            predictions,
            average='weighted'
        )

        performance.update({
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        })

        return performance

    def _analyze_features(self, data, model):
        """Analyze feature importance and patterns"""
        try:
            # Get feature names from vectorizer
            vectorizer = model.named_steps['vectorizer']
            feature_names = vectorizer.get_feature_names_out()

            # Get classifier coefficients
            classifier = model.named_steps['classifier']
            coefficients = classifier.coef_[0]

            # Map feature names and get top features
            feature_importance = dict(zip(
                [self.feature_mapper.get_mapped_name(f) for f in feature_names],
                coefficients
            ))

            # Sort by absolute importance
            sorted_features = sorted(
                feature_importance.items(),
                key=lambda x: abs(x[1]),
                reverse=True
            )

            return {
                'top_positive_features': sorted_features[:5],
                'top_negative_features': sorted_features[-5:],
                'feature_stats': {
                    'mean_importance': np.mean(coefficients),
                    'std_importance': np.std(coefficients)
                }
            }
        except Exception as e:
            return {
                'error': f'Feature analysis failed: {str(e)}',
                'feature_stats': None
            }

    def analyze_dataset_source(self, source_data, model, source_name):
        """Analyze a specific dataset source"""
        return {
            'source_name': source_name,
            'statistics': self._get_dataset_statistics(source_data),
            'content_analysis': self._analyze_content(source_data),
            'model_performance': self._analyze_model_performance(source_data, model),
            'feature_analysis': self._analyze_features(source_data, model)
        }