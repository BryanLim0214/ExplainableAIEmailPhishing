# VeriPhish Debugging Guide

## 🔧 Comprehensive Debugging & Testing Guide

This guide helps you diagnose and fix any issues with the VeriPhish web application.

---

## ✅ Pre-Flight Checklist

### 1. **Check Model Files**

The app needs at least one of these model files in the parent directory:

```bash
cd ExplainableAIResearch
ls -la *.pkl
```

Required files (at least ONE):
- ✅ `explainable_phishing_model.pkl` (BEST - has explain_prediction)
- ✅ `enhanced_phishing_model.pkl` (Good)
- ✅ `enhanced_model.pkl` (Fallback)

### 2. **Install Dependencies**

```bash
cd ExplainableAIResearch/web_app
pip install -r requirements.txt
```

Required packages:
- Flask==3.0.0
- flask-cors==4.0.0
- numpy
- scikit-learn
- google-generativeai (for Gemini AI)

### 3. **Verify Python Path**

```python
# In Python console
import sys
print(sys.path)

# Should include the parent directory
```

---

## 🚀 Starting the Server

### Method 1: Direct Python

```bash
cd ExplainableAIResearch/web_app
python app.py
```

### Method 2: With Environment Variables

```bash
export FLASK_ENV=development
export PORT=5000
python app.py
```

### Expected Console Output:

```
✅ Loaded model from ../explainable_phishing_model.pkl
Model type: ExplainablePhishingModel
Has explain_prediction: True
✅ Gemini API configured successfully
✅ Gemini AI model initialized
✅ ML Model: ExplainablePhishingModel
✅ Has explain_prediction: True
✅ Gemini AI: Ready
🚀 Starting VeriPhish API on port 5000
```

---

## 🔍 Common Issues & Solutions

### Issue 1: "Analysis Failed" Error

**Symptom:** Button click shows "Analysis failed" notification

**Debugging Steps:**

1. **Open Browser Console (F12)**
   - Look for red error messages
   - Check the network tab for failed requests

2. **Check Server Logs**
   - Look for stack traces in terminal
   - Note any "❌" error messages

3. **Test the Health Endpoint**

   ```bash
   curl http://localhost:5000/api/health
   ```

   Expected response:
   ```json
   {
     "status": "healthy",
     "ml_model_loaded": true,
     "gemini_available": true,
     "has_explain_method": true
   }
   ```

4. **Common Causes:**

   a) **Model not loaded**
   ```
   Solution: Verify model file exists and is not corrupted
   ```

   b) **Model has no explain_prediction**
   ```
   Solution: Model will work but without LIME/SHAP features
   ```

   c) **Gemini API error**
   ```
   Solution: Check API key or disable Gemini temporarily
   ```

---

### Issue 2: Model Loads But Analysis Fails

**Debugging:**

```python
# Test model manually in Python
import pickle

# Load model
with open('../explainable_phishing_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Test it
text = "Test email content here"

# Check if it has explain_prediction
if hasattr(model, 'explain_prediction'):
    result = model.explain_prediction(text)
    print("✅ Result:", result)
else:
    # Try standard predict
    prediction = model.predict([text])
    print("✅ Prediction:", prediction)
```

---

### Issue 3: CORS Errors

**Symptom:** Browser console shows "CORS policy" errors

**Solution:**

1. Verify flask-cors is installed:
   ```bash
   pip install flask-cors
   ```

2. Check app.py has:
   ```python
   from flask_cors import CORS
   CORS(app)
   ```

3. If still failing, add:
   ```python
   CORS(app, resources={r"/api/*": {"origins": "*"}})
   ```

---

### Issue 4: Gemini API Errors

**Symptoms:**
- "Gemini AI not available" warning
- Analysis only shows ML results

**Solutions:**

1. **Check API Key**
   ```python
   import google.generativeai as genai
   genai.configure(api_key="YOUR_KEY_HERE")
   
   # Test it
   model = genai.GenerativeModel('gemini-2.0-flash-exp')
   response = model.generate_content("Test")
   print(response.text)
   ```

2. **Verify Package**
   ```bash
   pip install --upgrade google-generativeai
   ```

3. **Disable Gemini (Temporary)**
   - App will work with ML model only
   - Set `GEMINI_AVAILABLE = False` in app.py

---

### Issue 5: Empty/Blank Results

**Cause:** JavaScript display error

**Solution:**

1. Check browser console for JavaScript errors

2. Verify result structure:
   ```javascript
   console.log('Result:', result);
   // Should have ml_analysis and gemini_analysis
   ```

3. Test with simple email:
   ```
   "This is a test email with urgent verification needed click here"
   ```

---

## 🧪 Testing Endpoints

### Test 1: Health Check

```bash
curl http://localhost:5000/api/health
```

### Test 2: Analyze Endpoint

```bash
curl -X POST http://localhost:5000/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "Urgent: verify your account now!"}'
```

### Test 3: Models Info

```bash
curl http://localhost:5000/api/models
```

### Test 4: Stats

```bash
curl http://localhost:5000/api/stats
```

---

## 📊 Test Cases

### Test Case 1: Phishing Email

```
Subject: URGENT: Account Suspended

Dear Customer,

Your account has been suspended due to suspicious activity. 
Click here immediately to verify your identity:
http://secure-bank-login.com/verify

Failure to act within 24 hours will result in permanent closure.

Security Team
```

**Expected:** 
- Prediction: Phishing
- High confidence (>70%)
- Indicators: urgency, suspicious link, generic greeting

### Test Case 2: Legitimate Email

```
Subject: Team Meeting Tomorrow

Hi Sarah,

Just a reminder about our project meeting tomorrow at 2 PM in Conference Room B.

Please bring your status updates and any blockers you're facing.

Thanks,
John Smith
Project Manager
```

**Expected:**
- Prediction: Legitimate  
- High confidence (>70%)
- No phishing indicators

---

## 🐛 Advanced Debugging

### Enable Debug Logging

In `app.py`, add:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Check Request/Response

```python
@app.before_request
def log_request():
    logger.debug(f"Request: {request.method} {request.path}")
    logger.debug(f"Data: {request.get_json()}")

@app.after_request
def log_response(response):
    logger.debug(f"Response: {response.status}")
    return response
```

### Monitor Model Loading

```python
def load_models(self):
    logger.debug("🔍 Searching for models...")
    for model_path in model_paths:
        logger.debug(f"Checking: {model_path}")
        logger.debug(f"Exists: {os.path.exists(model_path)}")
```

---

## 📝 Error Messages Reference

| Error | Meaning | Solution |
|-------|---------|----------|
| `Model not loaded` | No .pkl file found | Check model file path |
| `No text provided` | Empty request | Send {"text": "..."} |
| `Model has no prediction method` | Incompatible model | Retrain model |
| `Gemini API request failed` | API issue | Check API key/quota |
| `CORS policy` | Cross-origin issue | Install flask-cors |
| `Internal server error` | Python exception | Check server logs |

---

## 🔧 Quick Fixes

### Fix 1: Reset Everything

```bash
cd ExplainableAIResearch/web_app
rm -rf __pycache__
pip uninstall -y flask flask-cors
pip install -r requirements.txt
python app.py
```

### Fix 2: Test in Isolation

```python
# test_model.py
import pickle
import sys
sys.path.append('..')

with open('../explainable_phishing_model.pkl', 'rb') as f:
    model = pickle.load(f)

text = "Test email"
if hasattr(model, 'explain_prediction'):
    print(model.explain_prediction(text))
else:
    print(model.predict([text]))
```

### Fix 3: Minimal Working Version

Create `test_server.py`:

```python
from flask import Flask, jsonify
app = Flask(__name__)

@app.route('/api/health')
def health():
    return jsonify({'status': 'ok'})

if __name__ == '__main__':
    app.run(debug=True)
```

Test: `curl http://localhost:5000/api/health`

---

## 📞 Support Checklist

When reporting issues, provide:

1. ✅ Console output (first 50 lines)
2. ✅ Browser console errors (F12)
3. ✅ Model file name and size
4. ✅ Python version (`python --version`)
5. ✅ Package versions (`pip list`)
6. ✅ Operating system
7. ✅ Test email that fails
8. ✅ `/api/health` response

---

## 🎯 Success Indicators

Your app is working correctly when:

1. ✅ Server starts with "✅" messages
2. ✅ Health endpoint returns `{"status": "healthy"}`
3. ✅ Model info shows `ml_model_loaded: true`
4. ✅ Sample emails return predictions
5. ✅ LIME/SHAP features appear (if explainable model)
6. ✅ Gemini analysis shows (if API configured)
7. ✅ No errors in browser console
8. ✅ Dashboard shows statistics

---

## 🚨 Emergency Bypass

If nothing works, use **ML-only mode**:

1. In `app.py`, change:
   ```python
   GEMINI_AVAILABLE = False  # Force disable
   ```

2. Use simplified analysis:
   ```python
   def analyze_text_simple(self, text):
       if self.model:
           pred = self.model.predict([text])[0]
           return {'prediction': 'Phishing' if pred == 1 else 'Legitimate'}
       return {'error': 'No model'}
   ```

3. Basic working version guaranteed!

---

**Last Updated:** 2024-01-01
**Version:** 1.0.0
**Status:** Comprehensive Debugging Guide
