# analysis/error_analysis.py

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


class ErrorAnalyzer:
    def __init__(self, model, feature_mapper):
        self.model = model
        self.feature_mapper = feature_mapper

    def analyze_errors(self, X_test, y_test, dataset_name):
        """Analyze prediction errors for a dataset"""
        # Convert to numpy array if needed
        y_pred = self.model.predict(X_test)

        # Get indices of false positives and false negatives
        y_test_array = np.array(y_test)
        fp_mask = (y_pred == 1) & (y_test_array == 0)
        fn_mask = (y_pred == 0) & (y_test_array == 1)

        # Convert X_test to list if it's a pandas Series
        X_test_list = X_test.tolist() if isinstance(X_test, pd.Series) else X_test

        # Get examples of false positives and false negatives
        fp_examples = [x for i, x in enumerate(X_test_list) if fp_mask[i]]
        fn_examples = [x for i, x in enumerate(X_test_list) if fn_mask[i]]

        # Calculate error rates
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()

        total = len(y_test)
        fp_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
        fn_rate = fn / (fn + tp) if (fn + tp) > 0 else 0

        error_analysis = {
            'dataset_name': dataset_name,
            'total_samples': total,
            'false_positives': {
                'count': int(fp),
                'rate': float(fp_rate),
                'examples': fp_examples[:5] if fp_examples else []  # First 5 examples
            },
            'false_negatives': {
                'count': int(fn),
                'rate': float(fn_rate),
                'examples': fn_examples[:5] if fn_examples else []  # First 5 examples
            },
            'confusion_matrix': {
                'true_negatives': int(tn),
                'false_positives': int(fp),
                'false_negatives': int(fn),
                'true_positives': int(tp)
            }
        }

        # Add feature importance analysis for errors if possible
        try:
            if hasattr(self.model, 'named_steps') and 'vectorizer' in self.model.named_steps:
                vectorizer = self.model.named_steps['vectorizer']
                classifier = self.model.named_steps['classifier']

                # Get feature names
                feature_names = vectorizer.get_feature_names_out()

                # Transform error examples
                if fp_examples:
                    fp_features = vectorizer.transform(fp_examples[:5])
                    fp_importance = self._analyze_feature_importance(
                        fp_features, feature_names, classifier
                    )
                    error_analysis['false_positives']['key_features'] = fp_importance

                if fn_examples:
                    fn_features = vectorizer.transform(fn_examples[:5])
                    fn_importance = self._analyze_feature_importance(
                        fn_features, feature_names, classifier
                    )
                    error_analysis['false_negatives']['key_features'] = fn_importance
        except Exception as e:
            print(f"Warning: Could not analyze feature importance for errors: {e}")

        return error_analysis

    def _analyze_feature_importance(self, features, feature_names, classifier, top_n=5):
        """Analyze feature importance for error cases"""
        try:
            # Get feature importance scores
            importance = classifier.coef_[0]

            # Get non-zero features
            if hasattr(features, 'toarray'):
                features = features.toarray()

            active_features = features.sum(axis=0) > 0

            # Get importance scores for active features
            feature_scores = []
            for i in range(len(feature_names)):
                if active_features[i]:
                    mapped_name = self.feature_mapper.get_mapped_name(feature_names[i])
                    score = importance[i]
                    feature_scores.append((mapped_name, float(score)))

            # Sort by absolute importance and get top features
            feature_scores.sort(key=lambda x: abs(x[1]), reverse=True)
            return feature_scores[:top_n]

        except Exception as e:
            print(f"Warning: Error in feature importance analysis: {e}")
            return []