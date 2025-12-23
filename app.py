import os
from flask import Flask, request, jsonify
import joblib
import re
import string

app = Flask(__name__)

# Use a relative path to the model file
model_path = os.path.join(os.path.dirname(__file__), 'explainable_phishing_model.pkl')

if os.path.exists(model_path):
    explainable_model = joblib.load(model_path)
    print("Explainable model loaded successfully!")
else:
    raise FileNotFoundError(f"Model file '{model_path}' not found.")

def preprocess_text(text):
    """Preprocess text by lowercasing, removing punctuation, numbers, and extra whitespace."""
    if isinstance(text, str):
        text = text.lower()
        text = ''.join([char for char in text if char not in string.punctuation])
        text = re.sub(r'\d+', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    return ""

@app.route('/analyze', methods=['POST'])
def analyze_email():
    data = request.get_json()
    email_content = data.get('emailContent', '')

    # Preprocess the email content
    processed_content = preprocess_text(email_content)

    # Make a prediction using the model
    prediction = explainable_model.predict([processed_content])[0]
    prediction_proba = explainable_model.predict_proba([processed_content])[0]

    # Get the confidence score for the predicted class
    confidence = prediction_proba[1] if prediction == 1 else prediction_proba[0]

    # Get explanation for the prediction
    explanation = explainable_model.explain_prediction(processed_content)

    # Convert explanation to a JSON-serializable format
    explanation_dict = {
        'feature_importances': explanation.feature_importances.tolist(),  # Example: convert to list if it's a numpy array
        'predicted_class': prediction,
        'confidence': confidence
    }

    return jsonify({
        'prediction': 'Phishing' if prediction == 1 else 'Legitimate',
        'confidence': confidence,
        'explanation': explanation_dict
    })

if __name__ == '__main__':
    app.run(debug=True)