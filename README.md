# Explainable AI Email Phishing Detection

A machine learning-based email analysis tool that detects phishing attempts and explains why an email is flagged as suspicious or legitimate.

## What This Does

This project uses machine learning to analyze email text and determine if it's a phishing attempt. Unlike basic spam filters, it provides explanations for its decisions using LIME and SHAP, two techniques that help understand what parts of the email influenced the classification.

## Features

- Analyzes email text for phishing indicators
- Shows which words and phrases contributed to the decision
- Provides confidence scores for predictions
- Includes both a desktop GUI and web interface
- Supports optional AI-powered analysis via Google Gemini

## Project Structure

```
.
├── main.py                     # Train and evaluate models
├── explainable_model.py        # Model with explanation capabilities
├── enhanced_features.py        # Feature extraction for emails
├── demo_phishing.py            # Desktop GUI application
├── explicateGUI.py             # Advanced GUI with LLM integration
├── app.py                      # Simple Flask API
├── web_app/                    # Full-featured web application
│   ├── app.py                  # Web API server
│   └── requirements.txt        # Web app dependencies
├── analysis/                   # Analysis utilities
│   ├── feature_mapping.py
│   ├── dataset_analysis.py
│   ├── error_analysis.py
│   └── visualization.py
└── data/                       # Training datasets
```

## Setup

1. Clone this repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. (Optional) Set up API keys for enhanced features:
```bash
cp .env.example .env
```
Then edit `.env` and add your API keys:
- `GEMINI_API_KEY`: For Google Gemini AI analysis
- `DEEPSEEK_API_KEY`: For DeepSeek LLM features

## Training the Model

The model is trained on multiple phishing email datasets including:
- CEAS 2008 dataset
- Enron email corpus
- Nigerian fraud emails
- SpamAssassin corpus
- Other publicly available phishing datasets

To train a new model:

```bash
python main.py
```

This will:
1. Load and combine all datasets from the `data/` folder
2. Train a logistic regression model with enhanced features
3. Save the trained model as `explainable_phishing_model.pkl`
4. Generate visualizations in the `visualizations/` folder
5. Create a report in `reports/phishing_detection_report.txt`

## Usage

### Desktop GUI

```bash
python demo_phishing.py
```

Features:
- Load emails from text or .eml files
- View prediction and confidence score
- See LIME and SHAP explanations
- Visualize feature importance

### Advanced GUI (with LLM)

```bash
python explicateGUI.py
```

Requires `DEEPSEEK_API_KEY` in environment variables. Adds:
- Natural language explanations
- Educational tips about phishing
- More detailed threat analysis

### Web Interface

```bash
cd web_app
python app.py
```

Access at `http://localhost:5000`. Features:
- Browser-based interface
- REST API endpoints
- Optional Gemini AI integration
- Analysis history

### Simple API

```bash
python app.py
```

Then send POST requests to `http://localhost:5000/analyze`:

```python
import requests

response = requests.post('http://localhost:5000/analyze', json={
    'emailContent': 'Your email text here'
})

result = response.json()
print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']}")
```

## How It Works

1. **Text Processing**: Email text is cleaned and preprocessed
2. **Feature Extraction**: Creates both TF-IDF features and custom phishing indicators
3. **Prediction**: Logistic regression model classifies the email
4. **Explanation**: LIME and SHAP identify which words influenced the decision

### Phishing Indicators

The model looks for patterns common in phishing emails:
- Urgency keywords (urgent, immediate, expire)
- Security terms (password, verify, account)
- Action requests (click, confirm, update)
- Financial terms (bank, credit, payment)

## Model Performance

The model achieves:
- Accuracy: ~95% on test data
- Precision: ~94%
- Recall: ~96%

Note: Performance varies based on the specific datasets used for training. Always manually review flagged emails.

## Limitations

- Works best with English text
- May have false positives on legitimate security alerts
- Requires retraining to adapt to new phishing techniques
- Does not analyze email headers, links, or attachments
- Cannot detect image-based phishing

## API Keys (Optional)

### Google Gemini API

Used in the web app for advanced AI analysis. Get a key at:
https://makersuite.google.com/app/apikey

### DeepSeek API

Used in the advanced GUI for natural language explanations. Get a key at:
https://platform.deepseek.com/

## Files Generated

During training and analysis:
- `*.pkl`: Trained model files
- `visualizations/*.png`: Charts and graphs
- `reports/*.txt`: Analysis reports
- `*.csv`: Feature importance and results

## Contributing

This is a research project. Feel free to use it for educational purposes or as a starting point for your own phishing detection system.

## License

MIT License - See LICENSE file for details

## Disclaimer

This tool is for educational and research purposes. Do not rely solely on automated classification for security decisions. Always verify suspicious emails through proper security channels.
