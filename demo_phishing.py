import tkinter as tk
from tkinter import filedialog, messagebox, ttk, scrolledtext
import email
from email import policy
import pickle
import os
import numpy as np
from PIL import Image, ImageTk

class ExplainablePhishingDetectorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Explainable Phishing Email Detector")
        self.root.geometry("1000x800")

        # Set style
        self.style = ttk.Style()
        self.style.configure("TButton", font=("Arial", 10))
        self.style.configure("TLabel", font=("Arial", 10))
        self.style.configure("Header.TLabel", font=("Arial", 12, "bold"))

        # Load model
        try:
            with open('explainable_phishing_model.pkl', 'rb') as f:
                self.model = pickle.load(f)
            print("Explainable model loaded successfully!")
        except Exception as e:
            print(f"Error loading explainable model: {e}")
            try:
                with open('enhanced_phishing_model.pkl', 'rb') as f:
                    self.model = pickle.load(f)
                print("Enhanced model loaded as fallback!")
            except Exception as e:
                print(f"Error loading enhanced model: {e}")
                self.model = None
                messagebox.showerror("Error", "Failed to load any model. Please ensure model files exist.")

        self.create_widgets()

    def create_widgets(self):
        # Create main frame
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill='both', expand=True, padx=10, pady=10)

        # Create notebook for tabs
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.pack(expand=True, fill='both', padx=5, pady=5)

        # Create tabs
        self.text_tab = ttk.Frame(self.notebook)
        self.file_tab = ttk.Frame(self.notebook)
        self.explanation_tab = ttk.Frame(self.notebook)
        self.visualization_tab = ttk.Frame(self.notebook)

        self.notebook.add(self.text_tab, text='Text Input')
        self.notebook.add(self.file_tab, text='File Upload')
        self.notebook.add(self.explanation_tab, text='Explanation')
        self.notebook.add(self.visualization_tab, text='Visualization')

        # Text Input Tab
        self.create_text_tab()

        # File Upload Tab
        self.create_file_tab()

        # Explanation Tab
        self.create_explanation_tab()

        # Visualization Tab
        self.create_visualization_tab()

        # Results Frame (Common to both tabs)
        self.results_frame = ttk.LabelFrame(main_frame, text="Analysis Results")
        self.results_frame.pack(fill='both', expand=True, padx=5, pady=5)

        # Create a frame for the prediction result
        prediction_frame = ttk.Frame(self.results_frame)
        prediction_frame.pack(fill='x', padx=5, pady=5)

        self.prediction_label = ttk.Label(prediction_frame, text="Prediction: ", font=("Arial", 12))
        self.prediction_label.pack(side=tk.LEFT, padx=5)

        self.prediction_result = ttk.Label(prediction_frame, text="Not analyzed yet", font=("Arial", 12, "bold"))
        self.prediction_result.pack(side=tk.LEFT, padx=5)

        self.confidence_label = ttk.Label(prediction_frame, text="Confidence: ", font=("Arial", 12))
        self.confidence_label.pack(side=tk.LEFT, padx=20)

        self.confidence_result = ttk.Label(prediction_frame, text="N/A", font=("Arial", 12, "bold"))
        self.confidence_result.pack(side=tk.LEFT, padx=5)

        # Create a frame for the feature importance
        features_frame = ttk.LabelFrame(self.results_frame, text="Top Contributing Features")
        features_frame.pack(fill='both', expand=True, padx=5, pady=5)

        # Create two columns for LIME and SHAP features
        lime_frame = ttk.LabelFrame(features_frame, text="LIME Features")
        lime_frame.pack(side=tk.LEFT, fill='both', expand=True, padx=5, pady=5)

        shap_frame = ttk.LabelFrame(features_frame, text="SHAP Features")
        shap_frame.pack(side=tk.LEFT, fill='both', expand=True, padx=5, pady=5)

        # LIME features text
        self.lime_text = scrolledtext.ScrolledText(lime_frame, height=10, width=40)
        self.lime_text.pack(padx=5, pady=5, fill='both', expand=True)

        # SHAP features text
        self.shap_text = scrolledtext.ScrolledText(shap_frame, height=10, width=40)
        self.shap_text.pack(padx=5, pady=5, fill='both', expand=True)

    def create_text_tab(self):
        # Sample buttons frame
        samples_frame = ttk.LabelFrame(self.text_tab, text="Sample Emails")
        samples_frame.pack(fill='x', padx=10, pady=5)

        sample_phish_btn = ttk.Button(samples_frame, text="Load Sample Phishing Email",
                                       command=self.load_sample_phishing)
        sample_phish_btn.pack(side=tk.LEFT, padx=5, pady=5)

        sample_legit_btn = ttk.Button(samples_frame, text="Load Sample Legitimate Email",
                                       command=self.load_sample_legitimate)
        sample_legit_btn.pack(side=tk.LEFT, padx=5, pady=5)

        # Input frame
        input_frame = ttk.LabelFrame(self.text_tab, text="Enter Email Text")
        input_frame.pack(fill='both', expand=True, padx=10, pady=5)

        self.text_input = scrolledtext.ScrolledText(input_frame, height=15, width=80)
        self.text_input.pack(padx=5, pady=5, fill='both', expand=True)

        analyze_btn = ttk.Button(input_frame, text="Analyze Text", command=self.analyze_text)
        analyze_btn.pack(pady=5)

    def create_file_tab(self):
        # File upload frame
        upload_frame = ttk.LabelFrame(self.file_tab, text="Upload Email File")
        upload_frame.pack(fill='x', padx=10, pady=5)

        self.file_path_var = tk.StringVar()
        file_path_entry = ttk.Entry(upload_frame, textvariable=self.file_path_var, width=70)
        file_path_entry.pack(side=tk.LEFT, padx=5, pady=5)

        browse_btn = ttk.Button(upload_frame, text="Browse", command=self.browse_file)
        browse_btn.pack(side=tk.LEFT, padx=5, pady=5)

        # File content frame
        file_content_frame = ttk.LabelFrame(self.file_tab, text="Email Content")
        file_content_frame.pack(fill='both', expand=True, padx=10, pady=5)

        self.file_content_text = scrolledtext.ScrolledText(file_content_frame, height=15, width=80)
        self.file_content_text.pack(padx=5, pady=5, fill='both', expand=True)

        analyze_file_btn = ttk.Button(file_content_frame, text="Analyze File", command=self.analyze_file)
        analyze_file_btn.pack(pady=5)

    def create_explanation_tab(self):
        # Explanation frame
        explanation_frame = ttk.LabelFrame(self.explanation_tab, text="What Makes This Email Suspicious?")
        explanation_frame.pack(fill='both', expand=True, padx=10, pady=5)

        self.explanation_text = scrolledtext.ScrolledText(explanation_frame, height=25, width=80)
        self.explanation_text.pack(padx=5, pady=5, fill='both', expand=True)

        # Set initial explanation text
        self.explanation_text.insert(tk.END, "Analyze an email to see the explanation here.\n\n"
                                             "The explanation will show you:\n"
                                             "• Why the email was classified as phishing or legitimate\n"
                                             "• Which words or phrases contributed to the decision\n"
                                             "• Common phishing indicators detected in the email\n"
                                             "• Confidence level of the prediction")

    def create_visualization_tab(self):
        # Visualization frame
        visualization_frame = ttk.LabelFrame(self.visualization_tab, text="Visual Explanation")
        visualization_frame.pack(fill='both', expand=True, padx=10, pady=5)

        # Canvas for LIME visualization
        self.lime_canvas_frame = ttk.LabelFrame(visualization_frame, text="LIME Explanation")
        self.lime_canvas_frame.pack(fill='both', expand=True, padx=5, pady=5)

        self.lime_canvas = tk.Canvas(self.lime_canvas_frame, bg="white")
        self.lime_canvas.pack(fill='both', expand=True, padx=5, pady=5)

        # Canvas for SHAP visualization
        self.shap_canvas_frame = ttk.LabelFrame(visualization_frame, text="SHAP Feature Importance")
        self.shap_canvas_frame.pack(fill='both', expand=True, padx=5, pady=5)

        self.shap_canvas = tk.Canvas(self.shap_canvas_frame, bg="white")
        self.shap_canvas.pack(fill='both', expand=True, padx=5, pady=5)

    def load_sample_phishing(self):
        sample_text = """
        URGENT: Your account has been compromised!

        Dear Valued Customer,

        We have detected suspicious activity on your account. Your account will be suspended within 24 hours unless you verify your information immediately.

        Please click on the link below to verify your account:
        http://secure-account-verification.com/login.php

        You will need to enter your:
        - Full name
        - Account number
        - Password
        - Credit card details for verification purposes

        This is urgent and requires your immediate attention!

        Security Team
        """
        self.text_input.delete(1.0, tk.END)
        self.text_input.insert(tk.END, sample_text.strip())

    def load_sample_legitimate(self):
        sample_text = """
        Weekly Team Update - Project Phoenix

        Hi Team,

        I hope you all had a productive week. Here's a summary of our progress on Project Phoenix:

        1. Development team completed the API integration
        2. QA team identified 3 minor bugs that will be fixed by Monday
        3. Design team finalized the new dashboard layout

        Our next team meeting is scheduled for Tuesday at 10:00 AM in Conference Room B. Please review the attached documents before the meeting.

        Let me know if you have any questions or concerns.

        Best regards,
        Sarah Johnson
        Project Manager
        """
        self.text_input.delete(1.0, tk.END)
        self.text_input.insert(tk.END, sample_text.strip())

    def browse_file(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Email files", "*.eml"), ("Text files", "*.txt"), ("All files", "*.*")]
        )
        if file_path:
            self.file_path_var.set(file_path)
            email_text = self.parse_eml_file(file_path)
            if email_text:
                self.file_content_text.delete(1.0, tk.END)
                self.file_content_text.insert(tk.END, email_text)

    def parse_eml_file(self, file_path):
        try:
            if file_path.lower().endswith('.eml'):
                with open(file_path, 'rb') as f:
                    msg = email.message_from_binary_file(f, policy=policy.default)

                # Extract text from email
                text_content = []
                if msg.is_multipart():
                    for part in msg.walk():
                        if part.get_content_type() == "text/plain":
                            text_content.append(part.get_content())
                else:
                    text_content.append(msg.get_content())

                return "\n".join(text_content)
            else:
                # Assume it's a text file
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    return f.read()
        except Exception as e:
            messagebox.showerror("Error", f"Error parsing file: {str(e)}")
            return None

    def analyze_text(self):
        if self.model is None:
            messagebox.showerror("Error", "Model not loaded")
            return

        text = self.text_input.get("1.0", tk.END).strip()
        if not text:
            messagebox.showwarning("Input Error", "Please enter email text.")
            return
        self.perform_analysis(text)

    def analyze_file(self):
        if self.model is None:
            messagebox.showerror("Error", "Model not loaded")
            return

        text = self.file_content_text.get("1.0", tk.END).strip()
        if not text:
            messagebox.showwarning("Input Error", "Please load an email file.")
            return
        self.perform_analysis(text)

    def perform_analysis(self, text):
        try:
            # Check if we have the explainable model or just the enhanced model
            if hasattr(self.model, 'explain_prediction'):
                # We have the explainable model
                explanation = self.model.explain_prediction(text)

                # Update prediction and confidence
                prediction = explanation['prediction']
                confidence = explanation['confidence']

                # Update UI with prediction
                self.prediction_result.config(
                    text=prediction,
                    foreground="red" if prediction == "Phishing" else "green"
                )
                self.confidence_result.config(text=f"{confidence:.2%}")

                # Update LIME features
                self.lime_text.delete(1.0, tk.END)
                for feature, importance in explanation['top_features_lime']:
                    color = "red" if importance < 0 else "green"
                    self.lime_text.insert(tk.END, f"{feature}: ", "feature")
                    self.lime_text.insert(tk.END, f"{importance:.4f}\n", color)

                # Update SHAP features
                self.shap_text.delete(1.0, tk.END)
                for feature, importance in explanation['top_features_shap']:
                    color = "red" if importance < 0 else "green"
                    self.shap_text.insert(tk.END, f"{feature}: ", "feature")
                    self.shap_text.insert(tk.END, f"{importance:.4f}\n", color)

                # Generate explanation text
                self.generate_explanation_text(explanation)

                # Display visualizations
                self.display_visualizations(explanation)

                # Switch to explanation tab
                self.notebook.select(2)  # Index 2 is the explanation tab

            else:
                # We have the enhanced model (not explainable)
                # Make prediction using the pipeline
                prediction = self.model.predict([text])[0]
                probability = self.model.predict_proba([text])[0]

                # Determine prediction label
                prediction_label = "Phishing" if prediction == 1 else "Legitimate"
                confidence = max(probability)

                # Update UI with prediction
                self.prediction_result.config(
                    text=prediction_label,
                    foreground="red" if prediction == 1 else "green"
                )
                self.confidence_result.config(text=f"{confidence:.2%}")

                # Get feature importance if available
                try:
                    # Get vectorizer and classifier
                    vectorizer = self.model.named_steps['vectorizer']
                    classifier = self.model.named_steps['classifier']

                    # Transform the text
                    features = vectorizer.transform([text])

                    # Get feature names
                    feature_names = vectorizer.get_feature_names_out()

                    # Get coefficients
                    coefficients = classifier.coef_[0]

                    # Create feature importance dictionary
                    feature_importance = dict(zip(feature_names, coefficients))

                    # Sort features by absolute importance
                    top_features = sorted(feature_importance.items(),
                                          key=lambda x: abs(x[1]),
                                          reverse=True)[:10]

                    # Update LIME features (using as a substitute)
                    self.lime_text.delete(1.0, tk.END)
                    for feature, importance in top_features:
                        color = "red" if importance < 0 else "green"
                        self.lime_text.insert(tk.END, f"{feature}: ", "feature")
                        self.lime_text.insert(tk.END, f"{importance:.4f}\n", color)

                    # Create a basic explanation
                    self.explanation_text.delete(1.0, tk.END)
                    self.explanation_text.insert(tk.END, f"Email Classification: {prediction_label}\n", "header")
                    self.explanation_text.insert(tk.END, f"Confidence: {confidence:.2%}\n\n", "confidence")

                    if prediction_label == "Phishing":
                        self.explanation_text.insert(tk.END,
                                                     "This email was classified as PHISHING based on the following features:\n\n",
                                                     "phishing_header")
                    else:
                        self.explanation_text.insert(tk.END,
                                                     "This email was classified as LEGITIMATE based on the following features:\n\n",
                                                     "legitimate_header")

                    for feature, importance in top_features:
                        if (prediction_label == "Phishing" and importance > 0) or (
                                prediction_label == "Legitimate" and importance < 0):
                            self.explanation_text.insert(tk.END,
                                                         f"• '{feature}' contributes to the {prediction_label.lower()} classification (score: {importance:.4f})\n",
                                                         "positive_feature")

                    # Configure tags for text styling
                    self.explanation_text.tag_configure("header", font=("Arial", 14, "bold"))
                    self.explanation_text.tag_configure("confidence", font=("Arial", 12))
                    self.explanation_text.tag_configure("phishing_header", font=("Arial", 12, "bold"), foreground="red")
                    self.explanation_text.tag_configure("legitimate_header", font=("Arial", 12, "bold"),
                                                        foreground="green")
                    self.explanation_text.tag_configure("positive_feature",
                                                        foreground="red" if prediction_label == "Phishing" else "green")

                    # Switch to explanation tab
                    self.notebook.select(2)  # Index 2 is the explanation tab

                except Exception as e:
                    print(f"Error generating feature importance: {e}")
                    messagebox.showwarning("Limited Explanation",
                                           f"Basic prediction: {prediction_label} (Confidence: {confidence:.2%})\n\n"
                                           "Detailed explanation not available with this model.")

        except Exception as e:
            messagebox.showerror("Analysis Error", f"Error analyzing text: {str(e)}")
            print(f"Analysis error: {e}")

    def generate_explanation_text(self, explanation):
        """Generate a detailed human-readable explanation"""
        prediction = explanation['prediction']
        confidence = explanation['confidence']

        self.explanation_text.delete(1.0, tk.END)

        # Add header
        self.explanation_text.insert(tk.END, f"Email Classification: {prediction}\n", "header")
        self.explanation_text.insert(tk.END, f"Confidence: {confidence:.2%}\n\n", "confidence")

        # Add explanation based on prediction
        if prediction == "Phishing":
            self.explanation_text.insert(tk.END, "This email was classified as PHISHING because:\n\n",
                                         "phishing_header")

            # Add positive indicators
            self.explanation_text.insert(tk.END, "Suspicious elements detected:\n", "section_header")
            positive_features = [f for f, i in explanation['top_features_lime'] if i > 0]
            for i, feature in enumerate(positive_features[:5], 1):
                self.explanation_text.insert(tk.END, f"{i}. Contains '{feature}', which is common in phishing emails\n",
                                             "positive_feature")

            # Add educational content
            self.explanation_text.insert(tk.END, "\nPhishing Indicators Explained:\n", "section_header")
            self.add_phishing_explanations(positive_features)

            # Add safety tips
            self.explanation_text.insert(tk.END, "\nSafety Tips:\n", "section_header")
            self.explanation_text.insert(tk.END, "• Never click on suspicious links\n", "tip")
            self.explanation_text.insert(tk.END, "• Don't provide personal information in response to emails\n", "tip")
            self.explanation_text.insert(tk.END, "• Check the sender's email address carefully\n", "tip")
            self.explanation_text.insert(tk.END, "• Look for spelling and grammar errors\n", "tip")
            self.explanation_text.insert(tk.END, "• Be wary of urgent requests or threats\n", "tip")
        else:
            self.explanation_text.insert(tk.END, "This email was classified as LEGITIMATE because:\n\n",
                                         "legitimate_header")

            # Add negative indicators (against phishing)
            self.explanation_text.insert(tk.END, "Legitimate elements detected:\n", "section_header")
            negative_features = [f for f, i in explanation['top_features_lime'] if i < 0]
            for i, feature in enumerate(negative_features[:5], 1):
                self.explanation_text.insert(tk.END,
                                             f"{i}. Contains '{feature}', which is common in legitimate emails\n",
                                             "negative_feature")

            # Add educational content
            self.explanation_text.insert(tk.END, "\nLegitimate Email Characteristics:\n", "section_header")
            self.add_legitimate_explanations(negative_features)

        # Add technical details
        self.explanation_text.insert(tk.END, "\nTechnical Details:\n", "section_header")
        self.explanation_text.insert(tk.END, f"• Model: Explainable Phishing Detection Model\n", "technical")
        self.explanation_text.insert(tk.END, f"• Explanation method: LIME and SHAP\n", "technical")
        self.explanation_text.insert(tk.END,
                                     f"• Number of features analyzed: {len(explanation['top_features_lime'])}\n",
                                     "technical")

        # Configure tags for text styling
        self.explanation_text.tag_configure("header", font=("Arial", 14, "bold"))
        self.explanation_text.tag_configure("confidence", font=("Arial", 12))
        self.explanation_text.tag_configure("phishing_header", font=("Arial", 12, "bold"), foreground="red")
        self.explanation_text.tag_configure("legitimate_header", font=("Arial", 12, "bold"), foreground="green")
        self.explanation_text.tag_configure("section_header", font=("Arial", 11, "bold"))
        self.explanation_text.tag_configure("positive_feature", foreground="red")
        self.explanation_text.tag_configure("negative_feature", foreground="green")
        self.explanation_text.tag_configure("tip", font=("Arial", 10))
        self.explanation_text.tag_configure("technical", font=("Arial", 10, "italic"))

    def add_phishing_explanations(self, features):
        """Add explanations for phishing indicators"""
        phishing_explanations = {
            "account": "Phishing emails often mention 'account' problems to create urgency.",
            "click": "Encouraging users to 'click' on links is a common phishing tactic.",
            "verify": "Asking to 'verify' account details is a frequent phishing strategy.",
            "urgent": "Creating a sense of 'urgency' is a manipulation tactic in phishing.",
            "password": "Phishing emails often try to steal your 'password'.",
            "bank": "Impersonating 'banks' is a common phishing approach.",
            "credit": "Mentioning 'credit' cards often indicates attempts to steal financial information.",
            "security": "False 'security' alerts are common in phishing emails.",
            "suspended": "Threats of accounts being 'suspended' create fear and urgency.",
            "confirm": "Requests to 'confirm' personal details are suspicious.",
            "update": "Fake requests to 'update' account information are common.",
            "information": "Phishing emails often seek personal 'information'.",
            "link": "Suspicious 'links' are a primary method of phishing attacks.",
            "login": "Fake 'login' pages steal credentials.",
            "prize": "Promises of 'prizes' or rewards are often too good to be true.",
            "won": "Claims that you've 'won' something unexpected are suspicious.",
            "claim": "Requests to 'claim' prizes often lead to scams.",
            "$": "Dollar signs and mentions of money can indicate scams."
        }

        for feature in features:
            for key, explanation in phishing_explanations.items():
                if key in feature.lower():
                    self.explanation_text.insert(tk.END, f"• {explanation}\n", "tip")
                    break

    def add_legitimate_explanations(self, features):
        """Add explanations for legitimate email indicators"""
        legitimate_explanations = {
            "meeting": "'Meeting' discussions are common in legitimate business emails.",
            "report": "'Reports' are typical content in workplace communications.",
            "project": "Discussion of 'projects' indicates normal business activity.",
            "team": "'Team' communications are standard in workplace emails.",
            "regards": "Formal closings like 'regards' are common in professional emails.",
            "conference": "'Conference' details are typical in business communications.",
            "schedule": "'Schedule' information is normal in legitimate emails.",
            "document": "Sharing 'documents' is common in business contexts.",
            "presentation": "'Presentations' are typical business content.",
            "agenda": "An 'agenda' is normal content for meeting planning.",
            "minutes": "Meeting 'minutes' indicate legitimate business communication.",
            "tomorrow": "Time references like 'tomorrow' are common in planning emails.",
            "discussion": "'Discussions' about work topics are normal.",
            "review": "Requests for 'review' are common in collaborative work.",
            "update": "Providing 'updates' on projects is standard business practice.",
            "attached": "Mentioning 'attached' files is normal in business emails.",
            "please": "Polite requests using 'please' are common in professional communication."
        }

        for feature in features:
            for key, explanation in legitimate_explanations.items():
                if key in feature.lower():
                    self.explanation_text.insert(tk.END, f"• {explanation}\n", "tip")
                    break

    def display_visualizations(self, explanation):
        """Display LIME and SHAP visualizations"""
        # Clear existing visualizations
        self.lime_canvas.delete("all")
        self.shap_canvas.delete("all")

        # Check if we have visualization files
        lime_path = "visualizations/lime_explanation_phishing.png" if explanation[
                                                                          'prediction'] == "Phishing" else "visualizations/lime_explanation_legitimate.png"
        shap_path = "visualizations/lime_explanation_phishing_shap.png" if explanation[
                                                                               'prediction'] == "Phishing" else "visualizations/lime_explanation_legitimate_shap.png"

        # Try to load and display LIME visualization
        try:
            if os.path.exists(lime_path):
                self.display_image_on_canvas(lime_path, self.lime_canvas)
            else:
                # Create a simple visualization
                self.create_lime_visualization(explanation, self.lime_canvas)
        except Exception as e:
            print(f"Error displaying LIME visualization: {e}")
            self.lime_canvas.create_text(200, 100, text="LIME visualization not available", fill="red")

        # Try to load and display SHAP visualization
        try:
            if os.path.exists(shap_path):
                self.display_image_on_canvas(shap_path, self.shap_canvas)
            else:
                # Create a simple visualization
                self.create_shap_visualization(explanation, self.shap_canvas)
        except Exception as e:
            print(f"Error displaying SHAP visualization: {e}")
            self.shap_canvas.create_text(200, 100, text="SHAP visualization not available", fill="red")

    def display_image_on_canvas(self, image_path, canvas):
        """Display an image on a canvas"""
        try:
            # Load the image
            img = Image.open(image_path)

            # Resize to fit canvas
            canvas_width = canvas.winfo_width()
            canvas_height = canvas.winfo_height()

            # Ensure canvas has a size (wait for it to be drawn)
            if canvas_width <= 1:
                canvas.update()
                canvas_width = canvas.winfo_width()
                canvas_height = canvas.winfo_height()

            # Resize image proportionally
            img_width, img_height = img.size
            ratio = min(canvas_width / img_width, canvas_height / img_height)
            new_width = int(img_width * ratio)
            new_height = int(img_height * ratio)

            img = img.resize((new_width, new_height), Image.LANCZOS)

            # Convert to PhotoImage
            photo = ImageTk.PhotoImage(img)

            # Keep a reference to prevent garbage collection
            canvas.image = photo

            # Display on canvas
            canvas.create_image(canvas_width // 2, canvas_height // 2, image=photo)
        except Exception as e:
            print(f"Error displaying image: {e}")
            canvas.create_text(canvas_width // 2, canvas_height // 2,
                               text=f"Error displaying image: {e}", fill="red")

    def create_lime_visualization(self, explanation, canvas):
        """Create a simple LIME visualization on the canvas"""
        # Get canvas dimensions
        canvas_width = canvas.winfo_width()
        canvas_height = canvas.winfo_height()

        # Ensure canvas has a size
        if canvas_width <= 1:
            canvas.update()
            canvas_width = canvas.winfo_width()
            canvas_height = canvas.winfo_height()

        # Clear canvas
        canvas.delete("all")

        # Draw title
        canvas.create_text(canvas_width // 2, 20,
                           text=f"LIME Explanation - {explanation['prediction']}",
                           font=("Arial", 14, "bold"))

        # Get top features
        features = explanation['top_features_lime'][:10]

        # Calculate bar dimensions
        bar_height = 30
        max_bar_width = canvas_width - 200
        max_importance = max([abs(imp) for _, imp in features]) if features else 1

        # Draw features
        y_pos = 60
        for feature, importance in features:
            # Normalize importance
            norm_importance = importance / max_importance
            bar_width = abs(norm_importance) * max_bar_width

            # Determine color
            color = "red" if importance < 0 else "green"

            # Draw feature text
            canvas.create_text(100, y_pos + bar_height // 2,
                               text=feature, anchor="e", font=("Arial", 10))

            # Draw bar
            if importance < 0:
                # Negative bar (starts from center and goes left)
                canvas.create_rectangle(canvas_width // 2, y_pos,
                                        canvas_width // 2 - bar_width, y_pos + bar_height,
                                        fill=color)
            else:
                # Positive bar (starts from center and goes right)
                canvas.create_rectangle(canvas_width // 2, y_pos,
                                        canvas_width // 2 + bar_width, y_pos + bar_height,
                                        fill=color)

            # Draw importance value
            canvas.create_text(canvas_width // 2 + (bar_width + 10) * (1 if importance > 0 else -1),
                               y_pos + bar_height // 2,
                               text=f"{importance:.4f}", anchor="w" if importance > 0 else "e",
                               font=("Arial", 9))

            y_pos += bar_height + 10

        # Draw legend
        legend_y = y_pos + 20
        canvas.create_rectangle(canvas_width // 2 - 100, legend_y,
                                canvas_width // 2 - 80, legend_y + 20, fill="green")
        canvas.create_text(canvas_width // 2 - 70, legend_y + 10,
                           text="Supports prediction", anchor="w")

        canvas.create_rectangle(canvas_width // 2 + 20, legend_y,
                                canvas_width // 2 + 40, legend_y + 20, fill="red")
        canvas.create_text(canvas_width // 2 + 50, legend_y + 10,
                           text="Contradicts prediction", anchor="w")

    def create_shap_visualization(self, explanation, canvas):
        """Create a simple SHAP visualization on the canvas"""
        # Similar to LIME visualization but for SHAP values
        # Get canvas dimensions
        canvas_width = canvas.winfo_width()
        canvas_height = canvas.winfo_height()

        # Ensure canvas has a size
        if canvas_width <= 1:
            canvas.update()
            canvas_width = canvas.winfo_width()
            canvas_height = canvas.winfo_height()

        # Clear canvas
        canvas.delete("all")

        # Draw title
        canvas.create_text(canvas_width // 2, 20,
                           text=f"SHAP Feature Importance - {explanation['prediction']}",
                           font=("Arial", 14, "bold"))

        # Get top features
        features = explanation['top_features_shap'][:10]

        # Calculate bar dimensions
        bar_height = 30
        max_bar_width = canvas_width - 200
        max_importance = max([abs(imp) for _, imp in features]) if features else 1

        # Draw features
        y_pos = 60
        for feature, importance in features:
            # Normalize importance
            norm_importance = importance / max_importance
            bar_width = abs(norm_importance) * max_bar_width

            # Determine color
            color = "red" if importance < 0 else "green"

            # Draw feature text
            canvas.create_text(100, y_pos + bar_height // 2,
                               text=feature, anchor="e", font=("Arial", 10))

            # Draw bar
            if importance < 0:
                # Negative bar (starts from center and goes left)
                canvas.create_rectangle(canvas_width // 2, y_pos,
                                        canvas_width // 2 - bar_width, y_pos + bar_height,
                                        fill=color)
            else:
                # Positive bar (starts from center and goes right)
                canvas.create_rectangle(canvas_width // 2, y_pos,
                                        canvas_width // 2 + bar_width, y_pos + bar_height,
                                        fill=color)

            # Draw importance value
            canvas.create_text(canvas_width // 2 + (bar_width + 10) * (1 if importance > 0 else -1),
                               y_pos + bar_height // 2,
                               text=f"{importance:.4f}", anchor="w" if importance > 0 else "e",
                               font=("Arial", 9))

            y_pos += bar_height + 10

        # Draw legend
        legend_y = y_pos + 20
        canvas.create_rectangle(canvas_width // 2 - 100, legend_y,
                                canvas_width // 2 - 80, legend_y + 20, fill="green")
        canvas.create_text(canvas_width // 2 - 70, legend_y + 10,
                           text="Supports prediction", anchor="w")

        canvas.create_rectangle(canvas_width // 2 + 20, legend_y,
                                canvas_width // 2 + 40, legend_y + 20, fill="red")
        canvas.create_text(canvas_width // 2 + 50, legend_y + 10,
                           text="Contradicts prediction", anchor="w")

def main():
    root = tk.Tk()
    app = ExplainablePhishingDetectorGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()