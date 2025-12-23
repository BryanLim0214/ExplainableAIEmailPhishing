from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pickle
import numpy as np
import os
import sys
import json
from datetime import datetime
import logging
import traceback

# Add parent directory to path to import our models
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Configure logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# Try to import Gemini
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
    GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY')
    if GEMINI_API_KEY:
        genai.configure(api_key=GEMINI_API_KEY)
        logger.info("✅ Gemini API configured successfully")
    else:
        GEMINI_AVAILABLE = False
        logger.warning("⚠️ GEMINI_API_KEY not found in environment variables")
except Exception as e:
    GEMINI_AVAILABLE = False
    logger.warning(f"⚠️ Gemini API not available: {e}")

# Try to import LIME and SHAP
try:
    import lime
    import lime.lime_text
    LIME_AVAILABLE = True
    logger.info("✅ LIME available")
except Exception as e:
    LIME_AVAILABLE = False
    logger.warning(f"⚠️ LIME not available: {e}")

try:
    import shap
    SHAP_AVAILABLE = True
    logger.info("✅ SHAP available")
except Exception as e:
    SHAP_AVAILABLE = False
    logger.warning(f"⚠️ SHAP not available: {e}")

app = Flask(__name__, static_folder='.', static_url_path='')
CORS(app)

class PhishingDetectionAPI:
    def __init__(self):
        self.model = None
        self.gemini_model = None
        self.analysis_history = []
        self.load_models()
        
    def load_models(self):
        """Load the explainable phishing model - matching GUI implementation"""
        model_paths = [
            os.path.join('..', 'explainable_phishing_model.pkl'),
            os.path.join('..', 'enhanced_phishing_model.pkl'),
            os.path.join('..', 'enhanced_model.pkl'),
            'explainable_phishing_model.pkl',
            'enhanced_phishing_model.pkl'
        ]
        
        for model_path in model_paths:
            try:
                if os.path.exists(model_path):
                    with open(model_path, 'rb') as f:
                        self.model = pickle.load(f)
                    logger.info(f"✅ Loaded model from {model_path}")
                    logger.info(f"Model type: {type(self.model).__name__}")
                    logger.info(f"Has explain_prediction: {hasattr(self.model, 'explain_prediction')}")
                    
                    # If it's a standard pipeline, wrap it to add explain_prediction
                    if not hasattr(self.model, 'explain_prediction') and hasattr(self.model, 'predict'):
                        logger.info("🔧 Wrapping standard model with explainable features")
                        self.model = self._wrap_standard_model(self.model)
                    
                    break
            except Exception as e:
                logger.error(f"❌ Error loading model from {model_path}: {e}")
                continue
        
        if self.model is None:
            logger.error("❌ No model could be loaded!")
        
        # Initialize Gemini if available - using most advanced model
        if GEMINI_AVAILABLE:
            try:
                # Try Gemini 2.5 Pro first, fallback to 2.0 Flash
                try:
                    self.gemini_model = genai.GenerativeModel('gemini-2.5-pro')
                    logger.info("✅ Gemini 2.5 Pro model initialized")
                except:
                    self.gemini_model = genai.GenerativeModel('gemini-2.0-flash-exp')
                    logger.info("✅ Gemini 2.0 Flash model initialized")
            except Exception as e:
                logger.error(f"❌ Error initializing Gemini: {e}")
                self.gemini_model = None
    
    def _wrap_standard_model(self, model):
        """Wrap a standard sklearn model to add explain_prediction method"""
        class ExplainableWrapper:
            def __init__(self, model):
                self.model = model
                self.lime_explainer = None
                self._init_lime()
            
            def _init_lime(self):
                if LIME_AVAILABLE:
                    try:
                        self.lime_explainer = lime.lime_text.LimeTextExplainer(class_names=['Legitimate', 'Phishing'])
                    except Exception as e:
                        logger.warning(f"Could not initialize LIME: {e}")
            
            def predict(self, X):
                return self.model.predict(X)
            
            def predict_proba(self, X):
                if hasattr(self.model, 'predict_proba'):
                    return self.model.predict_proba(X)
                else:
                    # Fallback: convert predictions to probabilities
                    preds = self.model.predict(X)
                    return np.array([[1-p, p] for p in preds])
            
            def explain_prediction(self, text):
                """Explain a prediction using LIME and basic feature analysis"""
                try:
                    # Get prediction
                    prediction = self.model.predict([text])[0]
                    
                    # Get probabilities
                    if hasattr(self.model, 'predict_proba'):
                        probabilities = self.model.predict_proba([text])[0]
                        confidence = float(probabilities.max())
                    else:
                        confidence = 0.8
                    
                    # LIME explanation
                    lime_features = []
                    if self.lime_explainer and LIME_AVAILABLE:
                        try:
                            lime_exp = self.lime_explainer.explain_instance(
                                text, self.predict_proba, num_features=10
                            )
                            lime_features = lime_exp.as_list()
                        except Exception as e:
                            logger.warning(f"LIME explanation failed: {e}")
                    
                    # Basic SHAP-like features (simplified)
                    shap_features = self._get_basic_features(text)
                    
                    return {
                        'prediction': 'Phishing' if prediction == 1 else 'Legitimate',
                        'confidence': confidence,
                        'top_features_lime': lime_features,
                        'top_features_shap': shap_features
                    }
                except Exception as e:
                    logger.error(f"Error in explain_prediction: {e}")
                    return {
                        'prediction': 'Unknown',
                        'confidence': 0,
                        'top_features_lime': [],
                        'top_features_shap': []
                    }
            
            def _get_basic_features(self, text):
                """Get basic feature importance based on common phishing indicators"""
                text_lower = text.lower()
                features = []
                
                # Common phishing indicators
                indicators = {
                    'urgent': 2.0,
                    'verify': 1.8,
                    'account': 1.5,
                    'password': 1.8,
                    'click': 2.2,
                    'link': 1.6,
                    'confirm': 1.4,
                    'security': 1.3,
                    'update': 1.3,
                    'bank': 1.7,
                    'credit': 1.6,
                    'suspended': 2.1,
                    'immediately': 1.9,
                    'expire': 1.8,
                    'limited': 1.4
                }
                
                for word, weight in indicators.items():
                    if word in text_lower:
                        count = text_lower.count(word)
                        features.append((word, weight * count))
                
                # Sort by importance
                features.sort(key=lambda x: abs(x[1]), reverse=True)
                return features[:10]
        
        return ExplainableWrapper(model)
    
    def perform_xai_analysis(self, text):
        """Perform XAI analysis - matching GUI implementation exactly"""
        try:
            if self.model is None:
                return {
                    'error': 'Model not loaded',
                    'prediction': 'Unknown',
                    'confidence': 0,
                    'top_features_lime': [],
                    'top_features_shap': []
                }
            
            # Check if we have the explainable model
            if hasattr(self.model, 'explain_prediction'):
                # We have the explainable model - use it
                logger.debug("Using explainable model explain_prediction method")
                explanation = self.model.explain_prediction(text)
            
                return {
                    'prediction': explanation['prediction'],
                    'confidence': float(explanation['confidence']),
                    'top_features_lime': explanation.get('top_features_lime', []),
                    'top_features_shap': explanation.get('top_features_shap', []),
                    'model_type': 'explainable'
                }
            elif hasattr(self.model, 'predict'):
                # Fallback: use standard predict methods
                logger.debug("Using standard model predict method")
                prediction = self.model.predict([text])[0]
                
                if hasattr(self.model, 'predict_proba'):
                    probabilities = self.model.predict_proba([text])[0]
                    confidence = float(probabilities.max())
                else:
                    confidence = 0.8
            
                return {
                    'prediction': 'Phishing' if prediction == 1 else 'Legitimate',
                    'confidence': confidence,
                    'top_features_lime': [],
                    'top_features_shap': [],
                    'model_type': 'standard'
                }
            else:
                logger.error("Model has no predict method")
                return {
                    'error': 'Model has no prediction method',
                    'prediction': 'Unknown',
                    'confidence': 0
                }
                
        except Exception as e:
            logger.error(f"❌ Error in XAI analysis: {e}")
            logger.error(traceback.format_exc())
            return {
                'error': str(e),
                'prediction': 'Unknown',
                'confidence': 0,
                'traceback': traceback.format_exc()
            }
    
    def perform_gemini_analysis(self, text, analysis_mode='comprehensive'):
        """Perform advanced Gemini AI analysis with multiple analysis modes"""
        if not GEMINI_AVAILABLE or self.gemini_model is None:
            return {
                'error': 'Gemini AI not available',
                'prediction': 'Unknown',
                'confidence': 0
            }
        
        try:
            # Enhanced prompt based on analysis mode
            if analysis_mode == 'comprehensive':
                prompt = self._get_comprehensive_prompt(text)
            elif analysis_mode == 'deep_scan':
                prompt = self._get_deep_scan_prompt(text)
            else:
                prompt = self._get_standard_prompt(text)
            
            logger.debug(f"🔍 Sending Gemini request with mode: {analysis_mode}")
            response = self.gemini_model.generate_content(prompt)
            response_text = response.text.strip()
            
            # Clean up response
            response_text = self._clean_gemini_response(response_text)
            
            # Parse JSON
            gemini_data = json.loads(response_text)
            
            # Enhance with additional analysis
            enhanced_data = self._enhance_gemini_analysis(gemini_data, text)
            
            logger.debug(f"✅ Gemini analysis completed: {enhanced_data.get('prediction')}")
            return enhanced_data
            
        except json.JSONDecodeError as e:
            logger.error(f"JSON parse error: {e}")
            logger.error(f"Response text: {response_text}")
            return self._fallback_gemini_parse(response_text)
        except Exception as e:
            logger.error(f"❌ Gemini API error: {e}")
            logger.error(traceback.format_exc())
            return {
                'error': str(e),
                'prediction': 'Unknown',
                'confidence': 0
            }
    
    def _get_comprehensive_prompt(self, text):
        """Generate comprehensive analysis prompt"""
        return f"""You are an expert cybersecurity analyst specializing in phishing detection. Analyze this email with maximum detail and provide a comprehensive security assessment.

EMAIL TO ANALYZE:
{text}

Provide a detailed JSON response with the following structure:

{{
    "prediction": "Phishing" or "Legitimate",
    "confidence": 0-100,
    "risk_level": "Low", "Medium", "High", or "Critical",
    "threat_category": "Spear Phishing", "Whaling", "Clone Phishing", "Vishing", "Smishing", "Legitimate", or "Unknown",
    "indicators": [
        "List of specific phishing indicators found"
    ],
    "linguistic_patterns": [
        "Suspicious language patterns and techniques"
    ],
    "social_engineering_tactics": [
        "Psychological manipulation techniques used"
    ],
    "technical_indicators": [
        "Technical red flags and suspicious elements"
    ],
    "url_analysis": {{
        "urls_found": ["list of URLs"],
        "suspicious_domains": ["suspicious domains"],
        "redirect_chains": ["potential redirect chains"],
        "domain_age": "analysis of domain age",
        "ssl_certificate": "SSL certificate analysis"
    }},
    "sender_analysis": {{
        "sender_credibility": "High/Medium/Low",
        "spoofing_indicators": ["signs of email spoofing"],
        "reputation_analysis": "sender reputation assessment"
    }},
    "content_analysis": {{
        "urgency_score": 0-100,
        "personalization_score": 0-100,
        "grammar_quality": "High/Medium/Low",
        "professional_tone": true/false,
        "emotional_triggers": ["fear", "greed", "curiosity", "authority"]
    }},
    "recommendations": [
        "Specific security recommendations for this email"
    ],
    "educational_insights": [
        "Educational points about this type of attack"
    ],
    "false_positive_indicators": [
        "Signs this might be legitimate despite suspicious elements"
    ],
    "severity_breakdown": {{
        "immediate_threat": 0-100,
        "data_risk": 0-100,
        "financial_risk": 0-100,
        "reputation_risk": 0-100
    }}
}}

Focus on:
1. Advanced social engineering techniques
2. Technical indicators and URL analysis
3. Linguistic patterns and psychological triggers
4. Sender credibility and spoofing detection
5. Context-aware threat assessment
6. Educational value for users

Return ONLY valid JSON, no markdown formatting or additional text."""

    def _get_deep_scan_prompt(self, text):
        """Generate deep scan analysis prompt"""
        return f"""Perform an ultra-deep security analysis of this email using advanced threat intelligence and behavioral analysis.

EMAIL:
{text}

Provide an exhaustive JSON analysis:

{{
    "prediction": "Phishing" or "Legitimate",
    "confidence": 0-100,
    "threat_intelligence": {{
        "known_attack_patterns": ["matching known attack patterns"],
        "ioc_indicators": ["indicators of compromise"],
        "tactics_techniques_procedures": ["TTPs identified"],
        "attack_attribution": "potential threat actor group or campaign"
    }},
    "behavioral_analysis": {{
        "writing_style_analysis": "analysis of writing patterns",
        "psychological_profiling": "psychological manipulation techniques",
        "cultural_indicators": "cultural or regional indicators",
        "temporal_analysis": "time-based attack patterns"
    }},
    "advanced_indicators": {{
        "metadata_analysis": "email metadata analysis",
        "header_anomalies": ["suspicious email headers"],
        "encoding_analysis": "character encoding analysis",
        "attachment_analysis": "attachment threat assessment"
    }},
    "risk_assessment": {{
        "business_impact": "High/Medium/Low",
        "target_audience": "who this attack targets",
        "attack_sophistication": "High/Medium/Low",
        "evasion_techniques": ["techniques used to evade detection"]
    }},
    "mitigation_strategies": [
        "specific mitigation strategies for this threat"
    ],
    "forensic_evidence": [
        "forensic evidence of malicious intent"
    ]
}}

Return ONLY valid JSON."""

    def _get_standard_prompt(self, text):
        """Generate standard analysis prompt"""
        return f"""Analyze this email for phishing indicators:

{text}

Return JSON:
{{
    "prediction": "Phishing" or "Legitimate",
    "confidence": 0-100,
    "risk_level": "Low/Medium/High/Critical",
    "indicators": ["key indicators"],
    "recommendations": ["recommendations"]
}}"""

    def _clean_gemini_response(self, response_text):
        """Clean and normalize Gemini response"""
        # Remove markdown formatting
        if response_text.startswith('```json'):
            response_text = response_text[7:]
        if response_text.startswith('```'):
            response_text = response_text[3:]
        if response_text.endswith('```'):
            response_text = response_text[:-3]
        
        # Remove any leading/trailing whitespace
        response_text = response_text.strip()
        
        # Try to find JSON object boundaries
        start_idx = response_text.find('{')
        end_idx = response_text.rfind('}')
        
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            response_text = response_text[start_idx:end_idx + 1]
        
        return response_text

    def _enhance_gemini_analysis(self, data, original_text):
        """Enhance Gemini analysis with additional processing"""
        enhanced = data.copy()
        
        # Add model type
        enhanced['model_type'] = 'gemini'
        
        # Enhance confidence scoring
        if 'confidence' in enhanced:
            enhanced['confidence'] = min(100, max(0, enhanced['confidence']))
        
        # Add text analysis metrics
        enhanced['text_metrics'] = {
            'length': len(original_text),
            'word_count': len(original_text.split()),
            'sentence_count': len(original_text.split('.')),
            'has_attachments': 'attachment' in original_text.lower(),
            'has_links': 'http' in original_text.lower(),
            'has_phone': any(char.isdigit() for char in original_text),
            'has_urgency_words': any(word in original_text.lower() for word in ['urgent', 'immediate', 'asap', 'critical'])
        }
        
        # Add timestamp
        enhanced['analysis_timestamp'] = datetime.now().isoformat()
        
        # Add analysis metadata
        enhanced['analysis_metadata'] = {
            'gemini_model': 'gemini-2.5-pro',
            'analysis_version': '2.5',
            'processing_time': 'real-time'
        }
        
        return enhanced
    
    def _fallback_gemini_parse(self, text):
        """Fallback parsing for Gemini response"""
        result = {
            'prediction': 'Unknown',
            'confidence': 50,
            'risk_level': 'Medium',
            'indicators': [],
            'recommendations': [],
            'model_type': 'gemini'
        }
        
        lines = text.split('\n')
        for line in lines:
            lower_line = line.lower()
            if 'phishing' in lower_line and 'prediction' in lower_line:
                result['prediction'] = 'Phishing'
            elif 'legitimate' in lower_line and 'prediction' in lower_line:
                result['prediction'] = 'Legitimate'
            elif 'confidence' in lower_line:
                import re
                match = re.search(r'(\d+)', line)
                if match:
                    result['confidence'] = int(match.group(1))
            elif line.strip().startswith('-') or line.strip().startswith('•'):
                result['indicators'].append(line.strip()[1:].strip())
        
        return result
    
    def analyze_text_comprehensive(self, text, analysis_options=None):
        """Comprehensive analysis combining XAI and Gemini with advanced options"""
        logger.info(f"📧 Analyzing email (length: {len(text)} chars)")
        
        # Parse analysis options
        if analysis_options is None:
            analysis_options = {}
        
        enable_gemini = analysis_options.get('enableGemini', True)
        enable_xai = analysis_options.get('enableXAI', True)
        enable_deep_scan = analysis_options.get('enableDeepScan', False)
        analysis_mode = analysis_options.get('analysisMode', 'comprehensive')
        
        results = {
            'timestamp': datetime.now().isoformat(),
            'text_length': len(text),
            'word_count': len(text.split()),
            'analysis_options': analysis_options,
            'ml_analysis': {},
            'gemini_analysis': {},
            'combined_verdict': '',
            'risk_score': 0,
            'threat_level': 'Unknown',
            'analysis_metadata': {
                'processing_time': datetime.now().isoformat(),
                'analysis_version': '2.0',
                'features_enabled': {
                    'gemini': enable_gemini,
                    'xai': enable_xai,
                    'deep_scan': enable_deep_scan
                }
            }
        }
        
        # ML Model Analysis
        if enable_xai:
            logger.debug("Performing XAI analysis...")
            ml_result = self.perform_xai_analysis(text)
            results['ml_analysis'] = ml_result
        else:
            results['ml_analysis'] = {'skipped': 'XAI analysis disabled'}
        
        # Gemini AI Analysis
        if enable_gemini and GEMINI_AVAILABLE:
            logger.debug(f"Performing Gemini analysis (mode: {analysis_mode})...")
            gemini_mode = 'deep_scan' if enable_deep_scan else analysis_mode
            gemini_result = self.perform_gemini_analysis(text, gemini_mode)
            results['gemini_analysis'] = gemini_result
        else:
            results['gemini_analysis'] = {'error': 'Gemini not available or disabled'}
        
        # Advanced threat assessment
        results['threat_assessment'] = self._perform_threat_assessment(results)
        
        # Combined verdict
        results['combined_verdict'] = self._calculate_combined_verdict(results)
        results['risk_score'] = self._calculate_risk_score(results)
        results['threat_level'] = self._calculate_threat_level(results['risk_score'])
        
        # Add security recommendations
        results['security_recommendations'] = self._generate_security_recommendations(results)
        
        # Add to history
        self.analysis_history.append(results)
        if len(self.analysis_history) > 100:
            self.analysis_history.pop(0)
        
        logger.info(f"✅ Analysis complete: {results['combined_verdict']} (Risk: {results['risk_score']}%)")
        return results
    
    def _perform_threat_assessment(self, results):
        """Perform advanced threat assessment"""
        assessment = {
            'overall_risk': 'Low',
            'confidence_level': 'Medium',
            'threat_indicators': [],
            'mitigation_priority': 'Low'
        }
        
        # Analyze ML results
        ml_analysis = results.get('ml_analysis', {})
        if ml_analysis.get('prediction') == 'Phishing':
            assessment['threat_indicators'].append('ML model detected phishing')
            assessment['overall_risk'] = 'High'
        
        # Analyze Gemini results
        gemini_analysis = results.get('gemini_analysis', {})
        if gemini_analysis.get('prediction') == 'Phishing':
            assessment['threat_indicators'].append('Gemini AI detected phishing')
            if assessment['overall_risk'] == 'High':
                assessment['overall_risk'] = 'Critical'
            else:
                assessment['overall_risk'] = 'High'
        
        # Check for high confidence
        ml_conf = ml_analysis.get('confidence', 0)
        gemini_conf = gemini_analysis.get('confidence', 0)
        if ml_conf > 0.8 or gemini_conf > 80:
            assessment['confidence_level'] = 'High'
        
        # Set mitigation priority
        if assessment['overall_risk'] == 'Critical':
            assessment['mitigation_priority'] = 'Immediate'
        elif assessment['overall_risk'] == 'High':
            assessment['mitigation_priority'] = 'High'
        elif assessment['overall_risk'] == 'Medium':
            assessment['mitigation_priority'] = 'Medium'
        
        return assessment
    
    def _calculate_threat_level(self, risk_score):
        """Calculate threat level based on risk score"""
        if risk_score >= 80:
            return 'Critical'
        elif risk_score >= 60:
            return 'High'
        elif risk_score >= 40:
            return 'Medium'
        else:
            return 'Low'
    
    def _generate_security_recommendations(self, results):
        """Generate security recommendations based on analysis"""
        recommendations = []
        
        risk_score = results.get('risk_score', 0)
        threat_level = results.get('threat_level', 'Low')
        
        if threat_level in ['High', 'Critical']:
            recommendations.append("Immediately quarantine this email and alert security team")
            recommendations.append("Do not click any links or download attachments")
            recommendations.append("Report this email to your IT security department")
        
        if risk_score > 50:
            recommendations.append("Verify sender identity through alternative communication channels")
            recommendations.append("Check for similar emails in your organization")
        
        # Add Gemini-specific recommendations
        gemini_analysis = results.get('gemini_analysis', {})
        if gemini_analysis.get('recommendations'):
            recommendations.extend(gemini_analysis['recommendations'][:3])
        
        # Add general recommendations
        recommendations.extend([
            "Enable multi-factor authentication on all accounts",
            "Regularly update security awareness training",
            "Use email security solutions with advanced threat protection"
        ])
        
        return recommendations[:5]  # Limit to top 5 recommendations
    
    def _calculate_combined_verdict(self, results):
        """Calculate combined verdict from ML and Gemini"""
        ml_pred = results['ml_analysis'].get('prediction', 'Unknown')
        gemini_pred = results['gemini_analysis'].get('prediction', 'Unknown')
        
        if ml_pred == 'Phishing' and gemini_pred == 'Phishing':
            return 'High Confidence Phishing - Both models agree'
        elif ml_pred == 'Phishing' or gemini_pred == 'Phishing':
            return 'Likely Phishing - One model detected threats'
        elif ml_pred == 'Legitimate' and gemini_pred == 'Legitimate':
            return 'High Confidence Legitimate - Both models agree'
        elif 'error' in results['ml_analysis']:
            return 'ML Model Error - Using Gemini analysis only'
        elif 'error' in results['gemini_analysis']:
            return 'Using ML Model analysis only'
        else:
            return 'Uncertain - Models disagree, manual review recommended'
    
    def _calculate_risk_score(self, results):
        """Calculate overall risk score 0-100"""
        score = 0
        
        # ML confidence
        ml_conf = results['ml_analysis'].get('confidence', 0)
        ml_pred = results['ml_analysis'].get('prediction', '')
        if ml_pred == 'Phishing':
            score += ml_conf * 40
        
        # Gemini confidence
        gemini_conf = results['gemini_analysis'].get('confidence', 0) / 100
        gemini_pred = results['gemini_analysis'].get('prediction', '')
        if gemini_pred == 'Phishing':
            score += gemini_conf * 100 * 40
        
        # Urgency score
        urgency = results['gemini_analysis'].get('urgency_score', 0) / 100
        score += urgency * 20
        
        return min(100, max(0, score))
    
    def compare_features(self, text1, text2):
        """Compare features between two emails"""
        logger.info("🔄 Comparing two emails...")
        
        result1 = self.perform_xai_analysis(text1)
        result2 = self.perform_xai_analysis(text2)
        
        return {
            'email1': result1,
            'email2': result2,
            'comparison': {
                'confidence_diff': abs(result1.get('confidence', 0) - result2.get('confidence', 0)),
                'same_prediction': result1.get('prediction') == result2.get('prediction'),
                'risk_diff': abs(
                    (result1.get('confidence', 0) if result1.get('prediction') == 'Phishing' else 0) -
                    (result2.get('confidence', 0) if result2.get('prediction') == 'Phishing' else 0)
                )
            }
        }

# Initialize API
api = PhishingDetectionAPI()

@app.route('/')
def index():
    """Serve the main page"""
    return send_from_directory('.', 'index.html')

@app.route('/api/analyze', methods=['POST'])
def analyze():
    """Advanced email analysis with configurable options"""
    try:
        data = request.get_json()
        logger.debug(f"Received analysis request: {data}")
        
        if not data or 'text' not in data:
            return jsonify({'error': 'No text provided'}), 400
        
        text = data['text'].strip()
        if not text:
            return jsonify({'error': 'Empty text provided'}), 400
        
        # Extract analysis options
        analysis_options = {
            'enableGemini': data.get('enableGemini', True),
            'enableXAI': data.get('enableXAI', True),
            'enableDeepScan': data.get('enableDeepScan', False),
            'analysisMode': data.get('analysisMode', 'comprehensive')
        }
        
        logger.info(f"Analysis options: {analysis_options}")
        
        # Perform comprehensive analysis with options
        result = api.analyze_text_comprehensive(text, analysis_options)
        
        # Add response metadata
        result['response_metadata'] = {
            'api_version': '2.0',
            'processing_time': datetime.now().isoformat(),
            'request_id': f"req_{int(datetime.now().timestamp())}"
        }
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"❌ Error in analyze endpoint: {e}")
        logger.error(traceback.format_exc())
        return jsonify({
            'error': 'Internal server error',
            'details': str(e),
            'traceback': traceback.format_exc()
        }), 500

@app.route('/api/compare', methods=['POST'])
def compare():
    """Compare two emails"""
    try:
        data = request.get_json()
        
        if not data or 'text1' not in data or 'text2' not in data:
            return jsonify({'error': 'Two emails required for comparison'}), 400
        
        text1 = data['text1'].strip()
        text2 = data['text2'].strip()
        
        if not text1 or not text2:
            return jsonify({'error': 'Empty text provided'}), 400
        
        result = api.compare_features(text1, text2)
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"❌ Error in compare endpoint: {e}")
        logger.error(traceback.format_exc())
        return jsonify({
            'error': 'Internal server error',
            'details': str(e)
        }), 500

@app.route('/api/models', methods=['GET'])
def get_models():
    """Get information about loaded models"""
    try:
        model_info = {
            'ml_model': {
                'loaded': api.model is not None,
                'type': type(api.model).__name__ if api.model else 'None',
                'has_explain': hasattr(api.model, 'explain_prediction') if api.model else False
            },
            'gemini_model': {
                'loaded': api.gemini_model is not None,
                'type': 'gemini-2.0-flash-exp' if api.gemini_model else 'None'
            }
        }
        
        return jsonify(model_info)
        
    except Exception as e:
        logger.error(f"❌ Error getting models info: {e}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/api/history', methods=['GET'])
def get_history():
    """Get analysis history"""
    try:
        return jsonify({
            'history': api.analysis_history[-20:],
            'total': len(api.analysis_history)
        })
    except Exception as e:
        logger.error(f"❌ Error getting history: {e}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get analysis statistics"""
    try:
        total = len(api.analysis_history)
        phishing = sum(1 for h in api.analysis_history 
                      if h.get('ml_analysis', {}).get('prediction') == 'Phishing')
        legitimate = total - phishing
        
        avg_risk = sum(h.get('risk_score', 0) for h in api.analysis_history) / max(total, 1)
        
        return jsonify({
            'total_analyzed': total,
            'phishing_detected': phishing,
            'legitimate_detected': legitimate,
            'average_risk_score': avg_risk,
            'last_updated': datetime.now().isoformat()
        })
    except Exception as e:
        logger.error(f"❌ Error getting stats: {e}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'ml_model_loaded': api.model is not None,
        'gemini_available': GEMINI_AVAILABLE,
        'has_explain_method': hasattr(api.model, 'explain_prediction') if api.model else False
    })

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    # Check model status
    if api.model is None:
        logger.warning("⚠️ No ML model loaded!")
    else:
        logger.info(f"✅ ML Model: {type(api.model).__name__}")
        logger.info(f"✅ Has explain_prediction: {hasattr(api.model, 'explain_prediction')}")
    
    if api.gemini_model is None:
        logger.warning("⚠️ Gemini AI not available!")
    else:
        logger.info("✅ Gemini AI: Ready")
    
    # Run the Flask app
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_ENV', 'development') == 'development'
    
    logger.info(f"🚀 Starting VeriPhish API on port {port}")
    logger.info(f"🔧 Debug mode: {debug}")
    
    app.run(host='0.0.0.0', port=port, debug=debug)