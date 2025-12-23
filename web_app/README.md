# VeriPhish AI - Advanced Phishing Detection Web Application

## 🚀 Overview

VeriPhish AI is a next-generation phishing detection web application powered by **dual AI engines**: traditional Machine Learning models and **Google's Gemini 2.0 Flash**. This comprehensive solution provides explainable insights, feature comparisons, and advanced visualizations for email phishing analysis.

## ✨ Features

### 🤖 Dual AI Analysis
- **Machine Learning Engine**: Uses trained explainable phishing detection models (LIME & SHAP)
- **Gemini AI Engine**: Leverages Google's latest Gemini 2.0 Flash model for natural language insights
- **Combined Verdict**: Aggregates results from both engines for maximum accuracy

### 📊 Comprehensive Analysis
- Real-time email phishing detection
- Confidence scores from both ML and AI models
- Risk level assessment (Low, Medium, High, Critical)
- Key phishing indicators extraction
- Linguistic pattern analysis
- URL safety analysis
- Sender credibility assessment
- Urgency and personalization scoring

### 🔄 Feature Comparison
- Side-by-side email comparison
- Feature-level diff analysis
- Confidence difference metrics
- Risk differential calculation

### 📈 Analytics Dashboard
- Real-time detection statistics
- Risk score distribution charts
- Detection breakdown (Phishing vs Legitimate)
- Top phishing indicators visualization
- Analysis history tracking
- Active model information

### 🎨 Modern UI/UX
- Cyber-security themed dark mode design
- Animated particle.js background
- Smooth transitions and animations
- Responsive layout for all devices
- Interactive charts with Chart.js
- Glowing effects and gradients

## 🛠️ Technology Stack

### Backend
- **Flask**: Python web framework
- **Gemini API**: Google's generative AI (gemini-2.0-flash-exp)
- **Scikit-learn**: Machine learning models
- **LIME & SHAP**: Explainable AI techniques

### Frontend
- **HTML5 & CSS3**: Modern web standards
- **JavaScript (ES6+)**: Interactive functionality
- **Chart.js**: Data visualization
- **Particles.js**: Animated background
- **Font Awesome**: Icons

## 📦 Installation

### Prerequisites
- Python 3.8+
- pip package manager

### Setup Steps

1. **Clone the repository**
```bash
cd ExplainableAIResearch/web_app
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Ensure models are available**
Make sure the following model files exist in the parent directory:
- `explainable_phishing_model.pkl`
- `enhanced_phishing_model.pkl`
- `optimized_phishing_detector.pkl`

4. **Configure Gemini API**
The Gemini API key is already configured in `app.py`. For production, use environment variables:
```bash
export GEMINI_API_KEY="your-api-key-here"
```

5. **Run the application**
```bash
python app.py
```

6. **Access the web app**
Open your browser and navigate to:
```
http://localhost:5000
```

## 🎯 Usage Guide

### Analyzing an Email

1. **Navigate to the Analyze section**
2. **Choose input method**:
   - Text Input: Paste email content directly
   - File Upload: Upload .eml, .txt, or .html files
   - URL Check: Enter a suspicious URL
3. **Click "Analyze with Dual AI"**
4. **View comprehensive results**:
   - Combined verdict and risk score
   - ML model prediction and confidence
   - Gemini AI analysis with detailed insights
   - Key indicators and recommendations

### Comparing Emails

1. **Navigate to the Compare section**
2. **Enter two emails** in the side-by-side text areas
3. **Click "Compare Emails"**
4. **Review the comparison**:
   - Individual predictions for each email
   - Confidence scores
   - Difference metrics
   - Same/different prediction indicator

### Viewing Analytics

1. **Navigate to the Dashboard section**
2. **Explore real-time statistics**:
   - Total emails analyzed
   - Phishing vs Legitimate breakdown
   - Average risk scores
   - Detection distribution charts
3. **Check Recent Analysis** for history
4. **View Active Models** to see loaded ML models and Gemini AI

## 🔑 Key Features in Detail

### Dual Engine Analysis

#### Machine Learning Engine
- **Model Type**: Explainable Phishing Model
- **Techniques**: LIME (Local Interpretable Model-agnostic Explanations) & SHAP (SHapley Additive exPlanations)
- **Output**: 
  - Binary prediction (Phishing/Legitimate)
  - Confidence score (0-100%)
  - Top contributing features with weights
  - Probability distribution

#### Gemini AI Engine
- **Model**: gemini-2.0-flash-exp (Latest Google AI)
- **Analysis**:
  - Natural language prediction
  - Confidence assessment
  - Risk level classification
  - Phishing indicators extraction
  - Linguistic pattern recognition
  - URL and sender analysis
  - Urgency and personalization metrics
  - Actionable recommendations

### Risk Scoring Algorithm

The overall risk score (0-100) is calculated using:
```
Risk Score = (ML_Confidence × 0.4) + (Gemini_Confidence × 0.4) + (Urgency_Score × 0.2)
```

### Combined Verdict Logic

- **High Confidence Phishing**: Both engines agree it's phishing
- **Likely Phishing**: One engine detects phishing
- **High Confidence Legitimate**: Both engines agree it's safe
- **Uncertain**: Models disagree, manual review recommended

## 📊 API Endpoints

### POST `/api/analyze`
Analyze an email with dual AI engines

**Request:**
```json
{
  "text": "Email content here..."
}
```

**Response:**
```json
{
  "timestamp": "2024-01-01T12:00:00",
  "text_length": 500,
  "word_count": 100,
  "ml_analysis": {
    "prediction": "Phishing",
    "confidence": 0.95,
    "features": [...]
  },
  "gemini_analysis": {
    "prediction": "Phishing",
    "confidence": 92,
    "risk_level": "High",
    "indicators": [...],
    "recommendations": [...]
  },
  "combined_verdict": "High Confidence Phishing - Both models agree",
  "risk_score": 93.5
}
```

### POST `/api/compare`
Compare two emails

**Request:**
```json
{
  "text1": "First email...",
  "text2": "Second email..."
}
```

### GET `/api/stats`
Get analysis statistics

### GET `/api/models`
Get loaded model information

### GET `/api/history`
Get recent analysis history

## 🎨 Customization

### Styling
Edit `styles.css` to customize:
- Color scheme (CSS variables in `:root`)
- Animations and transitions
- Layout and spacing
- Component styles

### Particle Background
Modify `script.js` in the `initializeParticles()` function to customize:
- Particle count
- Colors
- Movement speed
- Interaction modes

### Charts
Update chart configurations in `script.js`:
- `createRiskDistributionChart()`
- `createDetectionBreakdownChart()`
- `createFeatureImportanceChart()`

## 🔒 Security Considerations

- **Data Privacy**: Emails are analyzed in real-time and **not stored**
- **API Key Protection**: Store Gemini API key in environment variables for production
- **HTTPS**: Use HTTPS in production environments
- **CORS**: Configure CORS settings appropriately for your domain

## 🚀 Deployment

### Local Development
```bash
python app.py
```

### Production (with Gunicorn)
```bash
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

### Docker (Optional)
Create a `Dockerfile`:
```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["gunicorn", "-w", "4", "-b", "0.0.0.0:5000", "app:app"]
```

## 📝 Environment Variables

For production deployment:
```bash
GEMINI_API_KEY=your-api-key
FLASK_ENV=production
PORT=5000
```

## 🐛 Troubleshooting

### Models Not Loading
- Ensure model files are in the parent directory (`../`)
- Check file permissions
- Verify pickle compatibility

### Gemini API Errors
- Verify API key is correct
- Check internet connectivity
- Review API quota limits

### Frontend Not Loading
- Clear browser cache
- Check browser console for errors
- Verify static file paths

## 📄 License

This project is part of the Explainable AI Research initiative.

## 🤝 Contributing

Contributions are welcome! Please ensure:
- Code follows existing style
- All features are tested
- Documentation is updated

## 📧 Support

For issues or questions, please check:
- Browser console for JavaScript errors
- Flask logs for backend errors
- API response status codes

## 🎉 Acknowledgments

- **Google Gemini AI** for advanced language understanding
- **LIME & SHAP** for explainable AI techniques
- **Particles.js** for beautiful animations
- **Chart.js** for interactive visualizations

---

**Built with ❤️ using Dual AI Engines: ML + Gemini 2.0 Flash**