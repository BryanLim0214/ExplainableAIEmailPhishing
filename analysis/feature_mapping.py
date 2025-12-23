# analysis/feature_mapping.py

class FeatureMapper:
    def __init__(self):
        self.feature_mapping = {
            'feature_26': 'urgency_keywords',
            'feature_728': 'suspicious_links',
            'feature_731': 'email_authentication',
            'feature_1074': 'grammar_errors',
            'feature_2587': 'request_patterns',
            'feature_5000': 'sender_credibility',
            'feature_3234': 'monetary_terms',
            'feature_4718': 'link_mismatch',
            # Add more mappings
        }

    def get_mapped_name(self, feature_id):
        """Convert feature_id to meaningful name"""
        return self.feature_mapping.get(feature_id, feature_id)

    def map_feature_importance(self, importance_dict):
        """Map all feature importances to meaningful names"""
        return {
            self.get_mapped_name(feat): importance
            for feat, importance in importance_dict.items()
        }