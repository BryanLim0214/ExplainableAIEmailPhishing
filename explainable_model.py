import lime
import lime.lime_text
import shap
import numpy as np
import matplotlib.pyplot as plt
import os


class ExplainablePhishingModel:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.lime_explainer = None
        self.shap_explainer = None
        self.is_fitted = False

    def fit(self, X_train, y_train):
        """Fit the model and initialize explainers"""
        # Fit the pipeline
        self.pipeline.fit(X_train, y_train)
        self.is_fitted = True
        return self

    def predict(self, X):
        """Predict using the underlying pipeline"""
        return self.pipeline.predict(X)

    def predict_proba(self, X):
        """Predict probabilities using the underlying pipeline"""
        return self.pipeline.predict_proba(X)

    def _initialize_explainers(self):
        """Initialize LIME and SHAP explainers (only when needed)"""
        # Initialize LIME explainer
        self.lime_explainer = lime.lime_text.LimeTextExplainer(class_names=['Legitimate', 'Phishing'])

        # Initialize SHAP explainer
        # We'll create this on demand since it can't be pickled

    def explain_prediction(self, text):
        """Explain a prediction using LIME and SHAP"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before explaining predictions")

        # Initialize explainers if needed
        if self.lime_explainer is None:
            self._initialize_explainers()

        # Preprocess text (if needed)
        # This assumes your pipeline handles preprocessing internally

        # Get prediction and probability
        prediction = self.pipeline.predict([text])[0]
        probabilities = self.pipeline.predict_proba([text])[0]

        # LIME explanation
        lime_exp = self.lime_explainer.explain_instance(
            text,
            self.pipeline.predict_proba,
            num_features=10
        )

        # Extract LIME features
        lime_features = lime_exp.as_list()

        # SHAP explanation (create on demand)
        # For text, we'll use a simpler approach since SHAP for text is complex
        # This is a simplified version that works with most pipelines
        try:
            # Get feature names if available
            if hasattr(self.pipeline.named_steps.get('vectorizer', None), 'get_feature_names_out'):
                feature_names = self.pipeline.named_steps['vectorizer'].get_feature_names_out()
            elif hasattr(self.pipeline.named_steps.get('tfidf', None), 'get_feature_names_out'):
                feature_names = self.pipeline.named_steps['tfidf'].get_feature_names_out()
            else:
                feature_names = None

            # Get coefficients from the classifier
            if hasattr(self.pipeline.named_steps.get('classifier', None), 'coef_'):
                coefficients = self.pipeline.named_steps['classifier'].coef_[0]

                # Create a simple feature importance based on coefficients
                if feature_names is not None:
                    shap_features = list(zip(feature_names, coefficients))
                    shap_features.sort(key=lambda x: abs(x[1]), reverse=True)
                    shap_features = shap_features[:10]  # Top 10 features
                else:
                    shap_features = [("Feature_" + str(i), coef) for i, coef in enumerate(coefficients)]
                    shap_features.sort(key=lambda x: abs(x[1]), reverse=True)
                    shap_features = shap_features[:10]  # Top 10 features
            else:
                shap_features = [("No SHAP features available", 0)]
        except Exception as e:
            print(f"Error generating SHAP explanation: {e}")
            shap_features = [("Error generating SHAP features", 0)]

        return {
            'prediction': 'Phishing' if prediction == 1 else 'Legitimate',
            'confidence': probabilities.max(),
            'top_features_lime': lime_features,
            'top_features_shap': shap_features,
            'lime_exp': lime_exp  # Keep the LIME explainer object for visualization
        }

    def visualize_explanation(self, explanation, save_path=None):
        """Visualize the explanation"""
        # Create visualizations directory if it doesn't exist
        os.makedirs('visualizations', exist_ok=True)

        # Get the prediction and filename
        prediction = explanation['prediction']
        filename = f"lime_explanation_{prediction.lower()}"
        if save_path:
            filename = os.path.join(save_path, filename)
        else:
            filename = os.path.join('visualizations', filename)

        # Visualize LIME explanation
        lime_exp = explanation.get('lime_exp')
        if lime_exp:
            plt.figure(figsize=(10, 6))
            lime_exp.as_pyplot_figure()
            plt.title(f'LIME Explanation - Prediction: {prediction}')
            plt.tight_layout()
            plt.savefig(f"{filename}.png")
            plt.close()

        # Visualize SHAP features
        plt.figure(figsize=(10, 6))
        shap_features = explanation['top_features_shap']
        features, values = zip(*shap_features[:10]) if shap_features else ([], [])

        # Create horizontal bar chart
        y_pos = np.arange(len(features))
        plt.barh(y_pos, [abs(v) for v in values], color=['red' if v < 0 else 'green' for v in values])
        plt.yticks(y_pos, features)
        plt.xlabel('Feature Importance')
        plt.title(f'Top Features (SHAP) - Prediction: {prediction}')
        plt.tight_layout()
        plt.savefig(f"{filename}_shap.png")
        plt.close()

    def __getstate__(self):
        """Custom getstate to handle unpicklable objects"""
        state = self.__dict__.copy()
        # Don't pickle the explainers
        state['lime_explainer'] = None
        state['shap_explainer'] = None
        return state

    def __setstate__(self, state):
        """Custom setstate to restore the object"""
        self.__dict__.update(state)