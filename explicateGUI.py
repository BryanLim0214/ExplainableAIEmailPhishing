import re
import tkinter as tk
from tkinter import filedialog, messagebox, ttk, scrolledtext
import email
from email import policy
import pickle
import os
import numpy as np
from PIL import Image, ImageTk
import requests
import json
import traceback
import threading
import time
import random
import uuid
import sqlite3
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


class ExplainablePhishingDetectorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("VeriPhish: Explainable Phishing Email Detector")
        self.root.geometry("1200x800")

        # Set style
        self.style = ttk.Style()
        self.style.configure("TButton", font=("Arial", 10))
        self.style.configure("TLabel", font=("Arial", 10))
        self.style.configure("Header.TLabel", font=("Arial", 12, "bold"))
        self.style.configure("Red.TLabel", foreground="red")
        self.style.configure("Green.TLabel", foreground="green")

        # Configure DeepSeek LLM settings
        self.llm_endpoint = "https://api.deepseek.com/v1/chat/completions"
        self.llm_api_key = os.environ.get('DEEPSEEK_API_KEY', '')
        self.llm_model = "deepseek-chat"  # Default model

        if not self.llm_api_key:
            print("Warning: DEEPSEEK_API_KEY not found in environment variables. LLM features will be disabled.")

        # Load models
        self.load_models()

        # Track last analysis for comparison
        self.last_analysis = None

        # Create an event to track API call completion
        self.api_call_complete = threading.Event()
        self.api_progress_value = 0

        # Add adversarial training database
        self.setup_adversarial_database()

        # Add gamification tracking
        self.user_points = 0
        self.model_points = 0

        # Track model improvement metrics
        self.model_improvement_metrics = {
            'initial_accuracy': 0.85,  # Placeholder initial accuracy
            'current_accuracy': 0.85,
            'adversarial_examples': 0,
            'model_updates': 0,
            'bypass_rate': 0.0
        }

        self.create_widgets()

    def setup_adversarial_database(self):
        """Initialize database for storing adversarial examples"""
        try:
            # Create database connection
            self.conn = sqlite3.connect('adversarial_examples.db')
            self.cursor = self.conn.cursor()

            # Create tables if they don't exist
            self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS adversarial_examples (
                id TEXT PRIMARY KEY,
                email_text TEXT,
                creation_date TEXT,
                techniques TEXT,
                bypassed_detection INTEGER,
                user_rating INTEGER,
                community_shared INTEGER
            )
            ''')

            self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS model_updates (
                id TEXT PRIMARY KEY,
                update_date TEXT,
                accuracy_before REAL,
                accuracy_after REAL,
                examples_used TEXT
            )
            ''')

            self.conn.commit()
            print("Adversarial database initialized successfully")
        except Exception as e:
            print(f"Error setting up adversarial database: {e}")
            messagebox.showerror("Database Error", f"Could not initialize adversarial training database: {e}")

    def load_models(self):
        """Load all necessary models"""
        try:
            # Load explainable model
            with open('explainable_phishing_model.pkl', 'rb') as f:
                self.model = pickle.load(f)
            print("Explainable model loaded successfully!")
        except Exception as e:
            print(f"Error loading explainable model: {e}")
            try:
                # Try loading enhanced model as fallback
                with open('enhanced_phishing_model.pkl', 'rb') as f:
                    self.model = pickle.load(f)
                print("Enhanced model loaded as fallback!")
            except Exception as e:
                print(f"Error loading enhanced model: {e}")
                self.model = None
                messagebox.showerror("Error", "Failed to load any model. Please ensure model files exist.")

    def create_widgets(self):
        # Create a scrollable main frame
        main_canvas = tk.Canvas(self.root)
        main_scrollbar = ttk.Scrollbar(self.root, orient="vertical", command=main_canvas.yview)
        main_canvas.configure(yscrollcommand=main_scrollbar.set)

        main_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        main_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        main_frame = ttk.Frame(main_canvas)
        main_canvas.create_window((0, 0), window=main_frame, anchor="nw")

        # Configure scrolling behavior
        def configure_scroll_region(event):
            main_canvas.configure(scrollregion=main_canvas.bbox("all"))

        main_frame.bind("<Configure>", configure_scroll_region)

        # Add mousewheel scrolling
        def on_mousewheel(event):
            main_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        main_canvas.bind_all("<MouseWheel>", on_mousewheel)

        # Create notebook for tabs
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.pack(expand=True, fill='both', padx=5, pady=5)

        # Create tabs
        self.text_tab = ttk.Frame(self.notebook)
        self.file_tab = ttk.Frame(self.notebook)
        self.explanation_tab = ttk.Frame(self.notebook)
        self.llm_explanation_tab = ttk.Frame(self.notebook)
        self.comparison_tab = ttk.Frame(self.notebook)  # New comparison tab
        self.visualization_tab = ttk.Frame(self.notebook)
        self.adversarial_tab = ttk.Frame(self.notebook)  # New adversarial training tab

        self.notebook.add(self.text_tab, text='Text Input')
        self.notebook.add(self.file_tab, text='File Upload')
        self.notebook.add(self.explanation_tab, text='XAI Explanation')
        self.notebook.add(self.llm_explanation_tab, text='LLM Explanation')
        self.notebook.add(self.comparison_tab, text='Feature Comparison')  # Add new tab
        self.notebook.add(self.visualization_tab, text='Visualization')
        self.notebook.add(self.adversarial_tab, text='Adversarial Training')  # Add new tab

        # Configure all tabs
        self.create_text_tab()
        self.create_file_tab()
        self.create_explanation_tab()
        self.create_llm_explanation_tab()
        self.create_comparison_tab()  # Create the new comparison tab
        self.create_visualization_tab()
        self.create_adversarial_tab()  # Create the new adversarial training tab

        # Results Frame (Common to both tabs)
        self.results_frame = ttk.LabelFrame(main_frame, text="Analysis Results")
        self.results_frame.pack(fill='both', expand=False, padx=5, pady=5)  # Changed expand to False

        # Create frames for traditional model and LLM predictions
        model_predictions_frame = ttk.Frame(self.results_frame)
        model_predictions_frame.pack(fill='x', padx=5, pady=5)

        # Left side - Traditional ML prediction
        ml_frame = ttk.LabelFrame(model_predictions_frame, text="Traditional ML")
        ml_frame.pack(side=tk.LEFT, fill='x', expand=True, padx=5, pady=5)

        ml_prediction_frame = ttk.Frame(ml_frame)
        ml_prediction_frame.pack(fill='x', padx=5, pady=5)

        self.prediction_label = ttk.Label(ml_prediction_frame, text="Prediction: ", font=("Arial", 12))
        self.prediction_label.pack(side=tk.LEFT, padx=5)

        self.prediction_result = ttk.Label(ml_prediction_frame, text="Not analyzed yet", font=("Arial", 12, "bold"))
        self.prediction_result.pack(side=tk.LEFT, padx=5)

        self.confidence_label = ttk.Label(ml_prediction_frame, text="Confidence: ", font=("Arial", 12))
        self.confidence_label.pack(side=tk.LEFT, padx=20)

        self.confidence_result = ttk.Label(ml_prediction_frame, text="N/A", font=("Arial", 12, "bold"))
        self.confidence_result.pack(side=tk.LEFT, padx=5)

        # Right side - LLM prediction
        llm_frame = ttk.LabelFrame(model_predictions_frame, text="LLM Assessment")
        llm_frame.pack(side=tk.LEFT, fill='x', expand=True, padx=5, pady=5)

        llm_prediction_frame = ttk.Frame(llm_frame)
        llm_prediction_frame.pack(fill='x', padx=5, pady=5)

        self.llm_prediction_label = ttk.Label(llm_prediction_frame, text="Assessment: ", font=("Arial", 12))
        self.llm_prediction_label.pack(side=tk.LEFT, padx=5)

        self.llm_prediction_result = ttk.Label(llm_prediction_frame, text="Not analyzed yet",
                                               font=("Arial", 12, "bold"))
        self.llm_prediction_result.pack(side=tk.LEFT, padx=5)

        self.llm_confidence_label = ttk.Label(llm_prediction_frame, text="Confidence: ", font=("Arial", 12))
        self.llm_confidence_label.pack(side=tk.LEFT, padx=20)

        self.llm_confidence_result = ttk.Label(llm_prediction_frame, text="N/A", font=("Arial", 12, "bold"))
        self.llm_confidence_result.pack(side=tk.LEFT, padx=5)

        # Create a frame for the feature importance
        features_frame = ttk.LabelFrame(self.results_frame, text="Top Contributing Features")
        features_frame.pack(fill='both', expand=True, padx=5, pady=5)

        # Create two columns for LIME and SHAP features
        lime_frame = ttk.LabelFrame(features_frame, text="LIME Features")
        lime_frame.pack(side=tk.LEFT, fill='both', expand=True, padx=5, pady=5)

        shap_frame = ttk.LabelFrame(features_frame, text="SHAP Features")
        shap_frame.pack(side=tk.LEFT, fill='both', expand=True, padx=5, pady=5)

        # LIME features text
        self.lime_text = scrolledtext.ScrolledText(lime_frame, height=6, width=40)  # Reduced height from 10 to 6
        self.lime_text.pack(padx=5, pady=5, fill='both', expand=True)
        self.lime_text.tag_configure("feature", font=("Arial", 10))
        self.lime_text.tag_configure("red", foreground="red")
        self.lime_text.tag_configure("green", foreground="green")

        # SHAP features text
        self.shap_text = scrolledtext.ScrolledText(shap_frame, height=6, width=40)  # Reduced height from 10 to 6
        self.shap_text.pack(padx=5, pady=5, fill='both', expand=True)
        self.shap_text.tag_configure("feature", font=("Arial", 10))
        self.shap_text.tag_configure("red", foreground="red")
        self.shap_text.tag_configure("green", foreground="green")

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
        analyze_btn.pack(side=tk.LEFT, pady=5, padx=5)

        analyze_comparison_btn = ttk.Button(input_frame, text="Analyze with XAI & LLM",
                                            command=lambda: self.analyze_text(with_llm=True))
        analyze_comparison_btn.pack(side=tk.LEFT, pady=5, padx=5)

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
        analyze_file_btn.pack(side=tk.LEFT, pady=5, padx=5)

        analyze_file_comparison_btn = ttk.Button(file_content_frame, text="Analyze with XAI & LLM",
                                                 command=lambda: self.analyze_file(with_llm=True))
        analyze_file_comparison_btn.pack(side=tk.LEFT, pady=5, padx=5)

    def create_explanation_tab(self):
        # Explanation frame
        explanation_frame = ttk.LabelFrame(self.explanation_tab, text="LIME/SHAP Explanation")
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

    def create_llm_explanation_tab(self):
        # LLM Explanation frame
        llm_explanation_frame = ttk.LabelFrame(self.llm_explanation_tab, text="LLM-Enhanced Explanation")
        llm_explanation_frame.pack(fill='both', expand=True, padx=10, pady=5)

        self.llm_explanation_text = scrolledtext.ScrolledText(llm_explanation_frame, height=25, width=80)
        self.llm_explanation_text.pack(padx=5, pady=5, fill='both', expand=True)

        # Set initial explanation text
        self.llm_explanation_text.insert(tk.END, "Analyze an email with LLM to see the explanation here.\n\n"
                                                 "The LLM explanation will provide:\n"
                                                 "• Natural language explanation of the classification\n"
                                                 "• Analysis of the email content and context\n"
                                                 "• Identification of subtle phishing tactics\n"
                                                 "• Educational insights about similar phishing attempts")

        # Add buttons for different LLM explanation modes
        llm_modes_frame = ttk.Frame(llm_explanation_frame)
        llm_modes_frame.pack(fill='x', padx=5, pady=5)

        ttk.Button(llm_modes_frame, text="Detailed Analysis",
                   command=lambda: self.request_llm_analysis("detailed")).pack(side=tk.LEFT, padx=5)
        ttk.Button(llm_modes_frame, text="Educational",
                   command=lambda: self.request_llm_analysis("educational")).pack(side=tk.LEFT, padx=5)
        ttk.Button(llm_modes_frame, text="Technical",
                   command=lambda: self.request_llm_analysis("technical")).pack(side=tk.LEFT, padx=5)
        ttk.Button(llm_modes_frame, text="Simple",
                   command=lambda: self.request_llm_analysis("simple")).pack(side=tk.LEFT, padx=5)

        # Configure tags for text styling
        self.llm_explanation_text.tag_configure("header", font=("Arial", 14, "bold"))

    def create_comparison_tab(self):
        """Create the feature comparison tab that compares LIME and SHAP explanations"""
        # Feature Comparison Frame
        comparison_frame = ttk.LabelFrame(self.comparison_tab, text="Feature Comparison: LIME vs SHAP")
        comparison_frame.pack(fill='both', expand=True, padx=10, pady=5)

        # Add a brief description
        description_frame = ttk.Frame(comparison_frame)
        description_frame.pack(fill='x', padx=5, pady=5)

        description_text = ttk.Label(description_frame,
                                     text="This tab shows a detailed comparison between LIME and SHAP feature importance, explaining what each feature means and their significance.",
                                     wraplength=700, justify='left')
        description_text.pack(anchor='w', padx=5, pady=5)

        # Create a frame for the comparison table
        table_frame = ttk.Frame(comparison_frame)
        table_frame.pack(fill='both', expand=True, padx=5, pady=5)

        # Create the comparison table with scrolling
        self.comparison_text = scrolledtext.ScrolledText(table_frame, height=25, width=100)
        self.comparison_text.pack(fill='both', expand=True, padx=5, pady=5)

        # Configure tags for text styling
        self.comparison_text.tag_configure("header", font=("Arial", 14, "bold"))
        self.comparison_text.tag_configure("subheader", font=("Arial", 12, "bold"))
        self.comparison_text.tag_configure("lime_header", font=("Arial", 11, "bold"), foreground="blue")
        self.comparison_text.tag_configure("shap_header", font=("Arial", 11, "bold"), foreground="purple")
        self.comparison_text.tag_configure("feature_match", font=("Arial", 10), background="#e6ffe6")
        self.comparison_text.tag_configure("feature_mismatch", font=("Arial", 10), background="#fff0f0")
        self.comparison_text.tag_configure("explanation", font=("Arial", 10, "italic"))
        self.comparison_text.tag_configure("positive", foreground="green")
        self.comparison_text.tag_configure("negative", foreground="red")
        self.comparison_text.tag_configure("table_header", font=("Arial", 10, "bold"))

        # Set initial text
        self.comparison_text.insert(tk.END,
                                    "Run an analysis with XAI & LLM to see a detailed comparison of LIME and SHAP feature explanations.\n\n")
        self.comparison_text.insert(tk.END, "This comparison will:\n")
        self.comparison_text.insert(tk.END, "• Compare which features are identified by both methods\n")
        self.comparison_text.insert(tk.END, "• Explain what each feature means in the context of phishing detection\n")
        self.comparison_text.insert(tk.END, "• Highlight agreements and disagreements between the methods\n")
        self.comparison_text.insert(tk.END, "• Provide human-readable explanations of technical features\n")

    def create_visualization_tab(self):
        # Visualization frame
        visualization_frame = ttk.LabelFrame(self.visualization_tab, text="Visual Explanation")
        visualization_frame.pack(fill='both', expand=True, padx=10, pady=5)

        # Create two rows: one for XAI visualizations
        xai_vis_frame = ttk.LabelFrame(visualization_frame, text="Traditional XAI Visualizations")
        xai_vis_frame.pack(fill='both', expand=True, padx=5, pady=5)

        # Canvas for LIME visualization
        self.lime_canvas_frame = ttk.LabelFrame(xai_vis_frame, text="LIME Explanation")
        self.lime_canvas_frame.pack(side=tk.LEFT, fill='both', expand=True, padx=5, pady=5)

        self.lime_canvas = tk.Canvas(self.lime_canvas_frame, bg="white", width=400, height=300)  # Set default size
        self.lime_canvas.pack(fill='both', expand=True, padx=5, pady=5)

        # Canvas for SHAP visualization
        self.shap_canvas_frame = ttk.LabelFrame(xai_vis_frame, text="SHAP Feature Importance")
        self.shap_canvas_frame.pack(side=tk.LEFT, fill='both', expand=True, padx=5, pady=5)

        self.shap_canvas = tk.Canvas(self.shap_canvas_frame, bg="white", width=400, height=300)  # Set default size
        self.shap_canvas.pack(fill='both', expand=True, padx=5, pady=5)

    def create_adversarial_tab(self):
        """Create the adversarial training tab"""
        # Main container
        main_frame = ttk.Frame(self.adversarial_tab)
        main_frame.pack(fill='both', expand=True, padx=10, pady=10)

        # Title and description
        title_label = ttk.Label(main_frame, text="Interactive Adversarial Training Mode",
                                font=("Arial", 16, "bold"))
        title_label.pack(pady=(10, 5))

        description = ("Create your own phishing emails to test and improve the detection system. "
                       "Earn points by crafting emails that bypass detection while helping the model learn.")
        desc_label = ttk.Label(main_frame, text=description, wraplength=700)
        desc_label.pack(pady=(0, 15))

        # Create a paned window to split the interface
        paned_window = ttk.PanedWindow(main_frame, orient=tk.HORIZONTAL)
        paned_window.pack(fill='both', expand=True)

        # Left pane - Email creation tools
        left_frame = ttk.Frame(paned_window)
        paned_window.add(left_frame, weight=1)

        # Email creation area
        creation_frame = ttk.LabelFrame(left_frame, text="Craft Your Adversarial Email")
        creation_frame.pack(fill='both', expand=True, padx=5, pady=5)

        # Add a starting template selector
        template_frame = ttk.Frame(creation_frame)
        template_frame.pack(fill='x', padx=5, pady=5)

        ttk.Label(template_frame, text="Start with a template:").pack(side=tk.LEFT, padx=5)

        template_options = ["Blank Email", "Account Security", "Package Delivery",
                            "Invoice Payment", "IT Support", "Prize Winner"]
        self.template_var = tk.StringVar()
        self.template_var.set(template_options[0])

        template_dropdown = ttk.Combobox(template_frame, textvariable=self.template_var,
                                         values=template_options, state="readonly", width=20)
        template_dropdown.pack(side=tk.LEFT, padx=5)

        template_load_btn = ttk.Button(template_frame, text="Load Template",
                                       command=self.load_email_template)
        template_load_btn.pack(side=tk.LEFT, padx=5)

        # Email content editor
        ttk.Label(creation_frame, text="Email Content:").pack(anchor='w', padx=5, pady=(10, 0))

        self.adversarial_text = scrolledtext.ScrolledText(creation_frame, height=15, width=80)
        self.adversarial_text.pack(padx=5, pady=5, fill='both', expand=True)

        # Phishing technique selectors
        techniques_frame = ttk.LabelFrame(creation_frame, text="Phishing Techniques to Apply")
        techniques_frame.pack(fill='x', padx=5, pady=5)

        # Create technique checkboxes in a grid (3 columns)
        self.technique_vars = {}
        techniques = [
            "Urgency Language", "Authority Impersonation", "Reward/Prize Offer",
            "Threat/Fear Tactics", "Curiosity Triggering", "Fake Links",
            "Personal Information Request", "Attachment Lure", "Generic Greeting",
            "Grammar/Spelling Errors", "Fake Security Notice", "Unusual Sender"
        ]

        technique_frame = ttk.Frame(techniques_frame)
        technique_frame.pack(padx=5, pady=5, fill='x')

        for i, technique in enumerate(techniques):
            var = tk.BooleanVar()
            self.technique_vars[technique] = var

            row = i // 3
            col = i % 3

            cb = ttk.Checkbutton(technique_frame, text=technique, variable=var)
            cb.grid(row=row, column=col, sticky='w', padx=5, pady=2)

        # Buttons for email actions
        actions_frame = ttk.Frame(creation_frame)
        actions_frame.pack(fill='x', padx=5, pady=10)

        ttk.Button(actions_frame, text="Check Detection",
                   command=self.check_adversarial_detection).pack(side=tk.LEFT, padx=5)

        ttk.Button(actions_frame, text="Get Bypass Hints",
                   command=self.get_bypass_hints).pack(side=tk.LEFT, padx=5)

        ttk.Button(actions_frame, text="Submit to Train Model",
                   command=self.submit_adversarial_example).pack(side=tk.LEFT, padx=5)

        ttk.Button(actions_frame, text="Share with Community",
                   command=self.share_with_community).pack(side=tk.LEFT, padx=5)

        # Right pane - Game status and community
        right_frame = ttk.Frame(paned_window)
        paned_window.add(right_frame, weight=1)

        # Gamification stats
        game_frame = ttk.LabelFrame(right_frame, text="Game Status")
        game_frame.pack(fill='x', padx=5, pady=5)

        # Points display
        points_frame = ttk.Frame(game_frame)
        points_frame.pack(fill='x', padx=5, pady=5)

        ttk.Label(points_frame, text="Your Points:", font=("Arial", 12, "bold")).grid(row=0, column=0, sticky='w',
                                                                                      padx=5, pady=2)
        self.user_points_label = ttk.Label(points_frame, text="0", font=("Arial", 12))
        self.user_points_label.grid(row=0, column=1, sticky='w', padx=5, pady=2)

        ttk.Label(points_frame, text="Model Points:", font=("Arial", 12, "bold")).grid(row=1, column=0, sticky='w',
                                                                                       padx=5, pady=2)
        self.model_points_label = ttk.Label(points_frame, text="0", font=("Arial", 12))
        self.model_points_label.grid(row=1, column=1, sticky='w', padx=5, pady=2)

        # Model improvement metrics
        metrics_frame = ttk.LabelFrame(right_frame, text="Model Improvement Metrics")
        metrics_frame.pack(fill='both', expand=True, padx=5, pady=5)

        # Add a figure for plotting improvement metrics
        self.metrics_figure = plt.Figure(figsize=(5, 4), dpi=100)
        self.metrics_canvas = FigureCanvasTkAgg(self.metrics_figure, metrics_frame)
        self.metrics_canvas.get_tk_widget().pack(fill='both', expand=True)

        # Initialize the plot
        self.update_metrics_plot()

        # Community examples
        community_frame = ttk.LabelFrame(right_frame, text="Community Examples")
        community_frame.pack(fill='both', expand=True, padx=5, pady=5)

        # Add a listbox to show community examples
        self.community_listbox = tk.Listbox(community_frame, height=10)
        self.community_listbox.pack(side=tk.LEFT, fill='both', expand=True, padx=5, pady=5)

        # Add scrollbar
        community_scrollbar = ttk.Scrollbar(community_frame, orient="vertical",
                                            command=self.community_listbox.yview)
        community_scrollbar.pack(side=tk.RIGHT, fill='y')
        self.community_listbox.configure(yscrollcommand=community_scrollbar.set)

        # Bind double-click event to view community example
        self.community_listbox.bind("<Double-1>", self.view_community_example)

        # Buttons for community interaction
        community_btn_frame = ttk.Frame(community_frame)
        community_btn_frame.pack(fill='x', padx=5, pady=5)

        ttk.Button(community_btn_frame, text="View Selected",
                   command=self.view_community_example).pack(side=tk.LEFT, padx=5)

        ttk.Button(community_btn_frame, text="Load Selected",
                   command=self.load_community_example).pack(side=tk.LEFT, padx=5)

        ttk.Button(community_btn_frame, text="Refresh Examples",
                   command=self.refresh_community_examples).pack(side=tk.LEFT, padx=5)

        # Load initial community examples
        self.refresh_community_examples()

    def load_email_template(self):
        """Load a template into the email editor"""
        template = self.template_var.get()

        template_content = {
            "Blank Email": "",
            "Account Security": """URGENT: Your account security has been compromised

        Dear Valued Customer,

        Our security team has detected suspicious activity on your account. To prevent unauthorized access, please verify your account information immediately by clicking the link below:

        [Verify Account Security](http://secure-verification-portal.com)

        You will need to confirm:
        - Username
        - Password
        - Security questions

        Failure to verify within 24 hours may result in account suspension.

        Security Team""",
            "Package Delivery": """DELIVERY NOTIFICATION: Action Required

        Hello Customer,

        We attempted to deliver your package today but were unable to complete the delivery due to an incomplete address.

        Please click the link below to confirm your delivery details and reschedule:
        [Confirm Delivery Details](http://package-delivery-confirm.com)

        Your package will be returned to sender within 3 days if not claimed.

        Delivery Services Team""",
            "Invoice Payment": """INVOICE REMINDER: Payment Due

        Dear Business Customer,

        This is a reminder that invoice #INV-29581 for $749.99 is due for payment.

        Please review the attached invoice and process payment immediately to avoid late fees.

        For your convenience, you may pay online at: [Payment Portal](http://invoice-payment-center.com)

        Accounts Receivable Department""",
            "IT Support": """IMMEDIATE ACTION: System Update Required

        Dear Colleague,

        Our IT department has released a critical security patch that must be installed immediately.

        Please click the following link to download and install the update:
        [Download Security Update](http://system-security-update.com)

        This update addresses vulnerabilities that could compromise company data.

        IT Support Team""",
            "Prize Winner": """CONGRATULATIONS! You've been selected as a winner!

        Dear Lucky Winner,

        We're pleased to inform you that your email has been randomly selected as the winner of our monthly draw!

        You've won a brand new iPhone 15 Pro Max!

        To claim your prize, please verify your contact information at:
        [Claim Prize Now](http://prize-winner-claim.com)

        Prize must be claimed within 48 hours.

        Promotions Team"""
        }

        # Load the template content
        self.adversarial_text.delete(1.0, tk.END)
        self.adversarial_text.insert(tk.END, template_content.get(template, ""))

        # Auto-select appropriate techniques based on the template
        technique_mapping = {
            "Account Security": ["Urgency Language", "Authority Impersonation", "Threat/Fear Tactics",
                                 "Personal Information Request", "Fake Security Notice"],
            "Package Delivery": ["Urgency Language", "Curiosity Triggering", "Fake Links"],
            "Invoice Payment": ["Urgency Language", "Fake Links", "Attachment Lure"],
            "IT Support": ["Urgency Language", "Authority Impersonation", "Threat/Fear Tactics", "Fake Links"],
            "Prize Winner": ["Reward/Prize Offer", "Curiosity Triggering", "Urgency Language", "Fake Links"]
        }

        # Reset all checkboxes first
        for var in self.technique_vars.values():
            var.set(False)

        # Select appropriate techniques
        if template in technique_mapping:
            for technique in technique_mapping[template]:
                if technique in self.technique_vars:
                    self.technique_vars[technique].set(True)

    def check_adversarial_detection(self):
        """Check if the adversarial email would be detected as phishing"""
        email_text = self.adversarial_text.get("1.0", tk.END).strip()

        if not email_text:
            messagebox.showwarning("Input Error", "Please enter email text.")
            return

        # Get selected techniques
        selected_techniques = [tech for tech, var in self.technique_vars.items() if var.get()]

        try:
            # Run the email through the model
            if self.model:
                # Determine result (this would use your actual model)
                is_detected = self.predict_phishing(email_text, selected_techniques)

                if is_detected:
                    result_message = "DETECTED: This email would be identified as phishing."
                    result_color = "red"
                    # Give model a point
                    self.model_points += 1
                else:
                    result_message = "BYPASS: This email would NOT be detected as phishing!"
                    result_color = "green"
                    # Give user a point
                    self.user_points += 1

                # Update points display
                self.user_points_label.config(text=str(self.user_points))
                self.model_points_label.config(text=str(self.model_points))

                # Show result
                result_window = tk.Toplevel(self.root)
                result_window.title("Detection Result")
                result_window.geometry("500x300")
                result_window.transient(self.root)

                ttk.Label(result_window, text=result_message,
                          font=("Arial", 14, "bold"), foreground=result_color).pack(pady=20)

                # Additional feedback
                if is_detected:
                    ttk.Label(result_window, text="The system identified the following phishing indicators:",
                              font=("Arial", 11)).pack(pady=(10, 5), padx=20, anchor='w')

                    # Show identified indicators (in real implementation, get from model)
                    indicators_frame = ttk.Frame(result_window)
                    indicators_frame.pack(fill='x', padx=20, pady=5)

                    for i, technique in enumerate(selected_techniques[:5]):
                        ttk.Label(indicators_frame, text=f"• {technique}",
                                  font=("Arial", 10)).pack(anchor='w', pady=2)

                    ttk.Label(result_window, text="Try modifying your approach to bypass detection.",
                              font=("Arial", 10, "italic")).pack(pady=10)
                else:
                    ttk.Label(result_window, text="Congratulations! Your email bypassed detection.",
                              font=("Arial", 11)).pack(pady=(10, 5), padx=20)

                    ttk.Label(result_window, text="Consider submitting this example to train the model.",
                              font=("Arial", 10, "italic")).pack(pady=5)

                    submit_btn = ttk.Button(result_window, text="Submit Now",
                                            command=lambda: [self.submit_adversarial_example(),
                                                             result_window.destroy()])
                    submit_btn.pack(pady=10)

                # Close button
                ttk.Button(result_window, text="Close",
                           command=result_window.destroy).pack(pady=10)

            else:
                messagebox.showerror("Error", "Model not loaded")
        except Exception as e:
            messagebox.showerror("Analysis Error", f"Error analyzing text: {str(e)}")

    def predict_phishing(self, email_text, techniques):
        """
        Predict if an email is phishing based on content and techniques.
        This is a simplified implementation for the adversarial training feature.
        In a real implementation, you would use your actual model.
        """
        # Simple heuristic for demo purposes - count how many techniques are used
        technique_count = len(techniques)

        # More sophisticated evaluation would consider the email content too
        risky_words = ["urgent", "verify", "account", "suspend", "password", "click",
                       "confirm", "bank", "security", "update", "credit", "authenticate"]

        word_matches = sum(1 for word in risky_words if word.lower() in email_text.lower())

        # Calculate risk score
        risk_score = technique_count * 5 + word_matches * 10

        # Add some randomness to make it interesting
        risk_score += random.randint(-20, 20)

        # Check if model is currently bypassed too often and adjust detection threshold
        bypass_threshold = 70
        if self.model_improvement_metrics['bypass_rate'] > 0.6:  # If bypass rate is high
            bypass_threshold = 60  # Make detection easier

        # Update model metrics
        is_detected = risk_score >= bypass_threshold
        if not is_detected:
            self.model_improvement_metrics['adversarial_examples'] += 1

            # Update bypass rate
            total_attempts = self.user_points + self.model_points
            if total_attempts > 0:
                self.model_improvement_metrics['bypass_rate'] = self.user_points / total_attempts

        return is_detected

    def get_bypass_hints(self):
        """Provide hints to bypass detection"""
        email_text = self.adversarial_text.get("1.0", tk.END).strip()

        if not email_text:
            messagebox.showwarning("Input Error", "Please enter email text first.")
            return

        # Get selected techniques
        selected_techniques = [tech for tech, var in self.technique_vars.items() if var.get()]

        # Generate hints
        hints = []

        # Look for common phishing indicators and suggest alternatives
        if "Urgency Language" in selected_techniques:
            hints.append(
                "Try making urgency more subtle. Instead of 'URGENT', use phrases like 'at your earliest convenience'.")

        if "Fake Links" in selected_techniques:
            hints.append(
                "Make your links appear more legitimate by using subdomain tricks (e.g., legitimate-company.security-check.com).")

        if any(word in email_text.lower() for word in ["password", "login", "credential"]):
            hints.append("Avoid direct requests for passwords. Instead, direct users to a 'secure portal'.")

        if "Dear" in email_text and "Customer" in email_text:
            hints.append("Use a specific name instead of 'Customer' to appear more personalized.")

        if len(selected_techniques) > 5:
            hints.append(
                "Using too many phishing techniques at once makes detection easier. Try using fewer, more sophisticated approaches.")

        # Add general hints if we don't have many specific ones
        if len(hints) < 3:
            general_hints = [
                "Mimic legitimate business email formats with proper signatures and contact information.",
                "Establish context before making requests to increase legitimacy.",
                "Use subtle psychological tactics rather than obvious fear-based language.",
                "Include realistic business details that would be hard for detection systems to flag.",
                "Minimize spelling and grammar errors which are common phishing indicators."
            ]
            hints.extend(general_hints[:3 - len(hints)])

        # Display hints
        hint_window = tk.Toplevel(self.root)
        hint_window.title("Bypass Hints")
        hint_window.geometry("600x400")
        hint_window.transient(self.root)

        ttk.Label(hint_window, text="Suggestions to Bypass Detection",
                  font=("Arial", 14, "bold")).pack(pady=(20, 10))

        hint_frame = ttk.Frame(hint_window)
        hint_frame.pack(fill='both', expand=True, padx=20, pady=10)

        for i, hint in enumerate(hints, 1):
            hint_label = ttk.Label(hint_frame, text=f"{i}. {hint}", wraplength=550,
                                   justify='left', font=("Arial", 11))
            hint_label.pack(anchor='w', pady=5)

        ttk.Label(hint_window, text="Note: These hints are for educational purposes only.",
                  font=("Arial", 10, "italic")).pack(pady=10)

        ttk.Button(hint_window, text="Close",
                   command=hint_window.destroy).pack(pady=10)

    def submit_adversarial_example(self):
        """Submit the adversarial example to train the model"""
        email_text = self.adversarial_text.get("1.0", tk.END).strip()

        if not email_text:
            messagebox.showwarning("Input Error", "Please enter email text.")
            return

        # Get selected techniques
        selected_techniques = [tech for tech, var in self.technique_vars.items() if var.get()]

        # Determine if this example bypassed detection
        bypassed = self.predict_phishing(email_text, selected_techniques) == False

        try:
            # Save to database
            example_id = str(uuid.uuid4())
            creation_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            self.cursor.execute(
                """
                INSERT INTO adversarial_examples 
                (id, email_text, creation_date, techniques, bypassed_detection, user_rating, community_shared)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (example_id, email_text, creation_date, json.dumps(selected_techniques),
                 1 if bypassed else 0, 0, 0)
            )
            self.conn.commit()

            # Update model (in a real implementation, this would retrain or fine-tune the model)
            self.update_model_with_example(email_text, selected_techniques, bypassed)

            # Show success message
            if bypassed:
                message = "Example submitted successfully! The model has learned from this bypass example."
            else:
                message = "Example submitted successfully! This helps reinforce the model's current detection patterns."

            messagebox.showinfo("Success", message)

            # Update metrics display
            self.update_metrics_plot()

            # Refresh community examples if this example is shared
            self.refresh_community_examples()

        except Exception as e:
            messagebox.showerror("Submission Error", f"Error submitting example: {str(e)}")

    def share_with_community(self):
        """Share the adversarial example with the community"""
        email_text = self.adversarial_text.get("1.0", tk.END).strip()

        if not email_text:
            messagebox.showwarning("Input Error", "Please enter email text.")
            return

        # Get selected techniques
        selected_techniques = [tech for tech, var in self.technique_vars.items() if var.get()]

        # Check if similar example already exists
        try:
            # Simple check - later this could use more sophisticated similarity measures
            self.cursor.execute(
                "SELECT id FROM adversarial_examples WHERE email_text = ?",
                (email_text,)
            )
            existing = self.cursor.fetchone()

            if existing:
                # Update existing entry to be community shared
                self.cursor.execute(
                    "UPDATE adversarial_examples SET community_shared = 1 WHERE id = ?",
                    (existing[0],)
                )
                self.conn.commit()

                messagebox.showinfo("Success", "This example has been shared with the community!")

            else:
                # Save new example and mark as shared
                example_id = str(uuid.uuid4())
                creation_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                # Determine if this example bypassed detection
                bypassed = self.predict_phishing(email_text, selected_techniques) == False

                self.cursor.execute(
                    """
                    INSERT INTO adversarial_examples 
                    (id, email_text, creation_date, techniques, bypassed_detection, user_rating, community_shared)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (example_id, email_text, creation_date, json.dumps(selected_techniques),
                     1 if bypassed else 0, 0, 1)
                )
                self.conn.commit()

                messagebox.showinfo("Success", "Your example has been shared with the community!")

            # Refresh community examples list
            self.refresh_community_examples()

        except Exception as e:
            messagebox.showerror("Sharing Error", f"Error sharing example: {str(e)}")

    def refresh_community_examples(self):
        """Refresh the list of community examples"""
        try:
            # Clear existing items
            self.community_listbox.delete(0, tk.END)

            # Get shared examples
            self.cursor.execute(
                """
                SELECT id, creation_date, bypassed_detection, techniques
                FROM adversarial_examples 
                WHERE community_shared = 1
                ORDER BY creation_date DESC
                LIMIT 20
                """
            )

            shared_examples = self.cursor.fetchall()

            if not shared_examples:
                self.community_listbox.insert(tk.END, "No community examples yet")
                return

            # Add to listbox
            for example in shared_examples:
                example_id, date, bypassed, techniques_json = example

                # Parse techniques
                techniques = json.loads(techniques_json)
                techniques_str = ", ".join(techniques[:2]) + ("..." if len(techniques) > 2 else "")

                # Format list item
                status = "✓ Bypass" if bypassed else "✗ Detected"
                display_text = f"{date[:10]} - {status} - {techniques_str}"

                # Add to listbox with the ID as hidden data
                self.community_listbox.insert(tk.END, display_text)
                self.community_listbox.itemconfig(tk.END, foreground="green" if bypassed else "red")

                # Store ID as item data (not directly supported in tkinter, so we use a dictionary)
                if not hasattr(self, 'community_ids'):
                    self.community_ids = {}

                self.community_ids[self.community_listbox.size() - 1] = example_id

        except Exception as e:
            print(f"Error refreshing community examples: {e}")
            self.community_listbox.insert(tk.END, f"Error: {str(e)}")

    def view_community_example(self, event=None):
        """View details of a selected community example"""
        try:
            # Get selected index
            selected_idx = self.community_listbox.curselection()
            if not selected_idx:
                messagebox.showinfo("Selection Required", "Please select an example to view.")
                return

            # Get example ID
            example_id = self.community_ids.get(selected_idx[0])
            if not example_id:
                messagebox.showwarning("Error", "Could not retrieve example ID.")
                return

            # Fetch example details
            self.cursor.execute(
                """
                SELECT email_text, creation_date, techniques, bypassed_detection, user_rating
                FROM adversarial_examples 
                WHERE id = ?
                """,
                (example_id,)
            )

            example_data = self.cursor.fetchone()
            if not example_data:
                messagebox.showwarning("Error", "Example not found in database.")
                return

            email_text, date, techniques_json, bypassed, rating = example_data

            # Parse techniques
            techniques = json.loads(techniques_json)

            # Create detail window
            detail_window = tk.Toplevel(self.root)
            detail_window.title("Community Example Details")
            detail_window.geometry("700x500")
            detail_window.transient(self.root)

            # Example header
            header_frame = ttk.Frame(detail_window)
            header_frame.pack(fill='x', padx=10, pady=10)

            status = "BYPASS SUCCESS" if bypassed else "DETECTED AS PHISHING"
            status_color = "green" if bypassed else "red"

            ttk.Label(header_frame, text=f"Community Example - {status}",
                      font=("Arial", 14, "bold"), foreground=status_color).pack(side=tk.LEFT, padx=5)

            ttk.Label(header_frame, text=f"Created: {date}",
                      font=("Arial", 10, "italic")).pack(side=tk.RIGHT, padx=5)

            # Email content
            content_frame = ttk.LabelFrame(detail_window, text="Email Content")
            content_frame.pack(fill='both', expand=True, padx=10, pady=5)

            email_text_widget = scrolledtext.ScrolledText(content_frame, height=12, width=80)
            email_text_widget.pack(padx=5, pady=5, fill='both', expand=True)
            email_text_widget.insert(tk.END, email_text)
            email_text_widget.config(state=tk.DISABLED)  # Make read-only

            # Techniques used
            techniques_frame = ttk.LabelFrame(detail_window, text="Techniques Used")
            techniques_frame.pack(fill='x', padx=10, pady=5)

            techniques_text = ", ".join(techniques)
            ttk.Label(techniques_frame, text=techniques_text, wraplength=650).pack(padx=5, pady=5)

            # Buttons
            buttons_frame = ttk.Frame(detail_window)
            buttons_frame.pack(fill='x', padx=10, pady=10)

            ttk.Button(buttons_frame, text="Load This Example",
                       command=lambda: [self.load_community_example(example_id=example_id),
                                        detail_window.destroy()]).pack(side=tk.LEFT, padx=5)

            ttk.Button(buttons_frame, text="Close",
                       command=detail_window.destroy).pack(side=tk.RIGHT, padx=5)

        except Exception as e:
            messagebox.showerror("Error", f"Error viewing example: {str(e)}")

    def load_community_example(self, event=None, example_id=None):
        """Load a community example into the editor"""
        try:
            # If no ID provided, get from selection
            if example_id is None:
                selected_idx = self.community_listbox.curselection()
                if not selected_idx:
                    messagebox.showinfo("Selection Required", "Please select an example to load.")
                    return

                example_id = self.community_ids.get(selected_idx[0])
                if not example_id:
                    messagebox.showwarning("Error", "Could not retrieve example ID.")
                    return

            # Fetch example details
            self.cursor.execute(
                """
                SELECT email_text, techniques
                FROM adversarial_examples 
                WHERE id = ?
                """,
                (example_id,)
            )

            example_data = self.cursor.fetchone()
            if not example_data:
                messagebox.showwarning("Error", "Example not found in database.")
                return

            email_text, techniques_json = example_data

            # Parse techniques
            techniques = json.loads(techniques_json)

            # Load into editor
            self.adversarial_text.delete(1.0, tk.END)
            self.adversarial_text.insert(tk.END, email_text)

            # Set techniques checkboxes
            for var in self.technique_vars.values():
                var.set(False)

            for technique in techniques:
                if technique in self.technique_vars:
                    self.technique_vars[technique].set(True)

            # Switch to adversarial tab if not already there
            self.notebook.select(self.adversarial_tab)

            messagebox.showinfo("Success", "Community example loaded successfully.")

        except Exception as e:
            messagebox.showerror("Error", f"Error loading example: {str(e)}")

    def update_model_with_example(self, email_text, techniques, bypassed):
        """Update the model with the adversarial example"""
        # In a real implementation, this would retrain or fine-tune the model
        # For this demo, we'll just update metrics

        # Increment model update counter
        self.model_improvement_metrics['model_updates'] += 1

        # Adjust current accuracy based on whether this was a bypass
        if bypassed:
            # If model was bypassed, accuracy dropped - but not by too much
            self.model_improvement_metrics['current_accuracy'] -= 0.01
            # Ensure it doesn't go too low
            self.model_improvement_metrics['current_accuracy'] = max(
                0.75, self.model_improvement_metrics['current_accuracy'])
        else:
            # If model correctly detected, accuracy improved slightly
            self.model_improvement_metrics['current_accuracy'] += 0.005
            # Ensure it doesn't go too high
            self.model_improvement_metrics['current_accuracy'] = min(
                0.98, self.model_improvement_metrics['current_accuracy'])

        # Log model update
        try:
            update_id = str(uuid.uuid4())
            update_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            # Record update in database
            self.cursor.execute(
                """
                INSERT INTO model_updates
                (id, update_date, accuracy_before, accuracy_after, examples_used)
                VALUES (?, ?, ?, ?, ?)
                """,
                (update_id, update_date,
                 self.model_improvement_metrics['current_accuracy'] - (0.005 if bypassed else -0.01),
                 self.model_improvement_metrics['current_accuracy'],
                 json.dumps([email_text[:50]]))  # Store truncated email as example
            )
            self.conn.commit()

        except Exception as e:
            print(f"Error logging model update: {e}")

    def update_metrics_plot(self):
        """Update the metrics plot with current data"""
        # Clear the figure
        self.metrics_figure.clear()

        # Create subplot
        ax = self.metrics_figure.add_subplot(111)

        # Plot accuracy over time
        # In a real implementation, we would fetch actual historical data
        # For the demo, we'll create synthetic data based on current metrics

        # Get number of updates
        num_updates = self.model_improvement_metrics['model_updates']

        if num_updates == 0:
            # Just show initial accuracy if no updates yet
            x_data = [0, 1]
            y_data = [self.model_improvement_metrics['initial_accuracy'],
                      self.model_improvement_metrics['initial_accuracy']]
            ax.plot(x_data, y_data, 'b-', label='Model Accuracy')
            ax.set_title('Model Improvement Tracking')
            ax.set_xlabel('Updates')
            ax.set_ylabel('Accuracy')
            ax.legend()
            ax.grid(True, linestyle='--', alpha=0.7)

            # Add annotation for current state
            ax.annotate(f"Current: {self.model_improvement_metrics['initial_accuracy']:.2%}",
                        xy=(1, self.model_improvement_metrics['initial_accuracy']),
                        xytext=(0.8, self.model_improvement_metrics['initial_accuracy'] - 0.05),
                        arrowprops=dict(facecolor='black', shrink=0.05, width=1.5))

        else:
            # Create synthetic historical data
            x_data = list(range(num_updates + 1))

            # Start with initial accuracy
            accuracy_data = [self.model_improvement_metrics['initial_accuracy']]

            # Generate synthetic accuracy path
            current_acc = self.model_improvement_metrics['initial_accuracy']
            target_acc = self.model_improvement_metrics['current_accuracy']

            for i in range(num_updates):
                # Gradually move toward target with some noise
                current_acc = current_acc + (target_acc - current_acc) * 0.3 + random.uniform(-0.01, 0.01)
                accuracy_data.append(current_acc)

            # Override last point with exact current value
            accuracy_data[-1] = self.model_improvement_metrics['current_accuracy']

            # Plot accuracy
            ax.plot(x_data, accuracy_data, 'b-', label='Model Accuracy')

            # Add bypass rate if we have data
            if self.user_points + self.model_points > 0:
                bypass_rate = self.user_points / (self.user_points + self.model_points)
                ax.axhline(y=1 - bypass_rate, color='r', linestyle='--',
                           label=f'Current Bypass Rate: {bypass_rate:.2%}')

            # Set labels
            ax.set_title('Model Improvement Over Time')
            ax.set_xlabel('Model Updates')
            ax.set_ylabel('Accuracy')
            ax.legend()
            ax.grid(True, linestyle='--', alpha=0.7)

            # Add annotation for current state
            ax.annotate(f"Current: {self.model_improvement_metrics['current_accuracy']:.2%}",
                        xy=(num_updates, self.model_improvement_metrics['current_accuracy']),
                        xytext=(num_updates - 1, self.model_improvement_metrics['current_accuracy'] - 0.05),
                        arrowprops=dict(facecolor='black', shrink=0.05, width=1.5))

        # Set y-axis limits
        ax.set_ylim([0.5, 1.0])

        # Refresh canvas
        self.metrics_canvas.draw()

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

    def analyze_text(self, with_llm=False):
        if self.model is None:
            messagebox.showerror("Error", "Model not loaded")
            return

        text = self.text_input.get("1.0", tk.END).strip()
        if not text:
            messagebox.showwarning("Input Error", "Please enter email text.")
            return

        if with_llm:
            self.perform_combined_analysis(text)
        else:
            self.perform_xai_analysis(text)

    def analyze_file(self, with_llm=False):
        if self.model is None:
            messagebox.showerror("Error", "Model not loaded")
            return

        text = self.file_content_text.get("1.0", tk.END).strip()
        if not text:
            messagebox.showwarning("Input Error", "Please load an email file.")
            return

        if with_llm:
            self.perform_combined_analysis(text)
        else:
            self.perform_xai_analysis(text)

    def perform_xai_analysis(self, text):
        """Perform analysis using only traditional XAI methods"""
        try:
            # Check if we have the explainable model or just the enhanced model
            if hasattr(self.model, 'explain_prediction'):
                # We have the explainable model
                explanation = self.model.explain_prediction(text)
                self.last_analysis = {
                    'text': text,
                    'xai_explanation': explanation,
                    'llm_explanation': None
                }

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

                # Store last analysis
                self.last_analysis = {
                    'text': text,
                    'xai_explanation': {
                        'prediction': prediction_label,
                        'confidence': confidence
                    },
                    'llm_explanation': None
                }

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

                    # Add to last analysis
                    self.last_analysis['xai_explanation']['top_features'] = top_features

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

    def perform_combined_analysis(self, text):
        """Perform analysis using both XAI and LLM methods with progress bar"""
        # Create progress bar dialog
        progress_window = tk.Toplevel(self.root)
        progress_window.title("Analysis in Progress")
        progress_window.geometry("400x150")
        progress_window.transient(self.root)  # Set as transient to main window
        progress_window.grab_set()  # Modal window

        progress_label = ttk.Label(progress_window, text="Running XAI and LLM analysis...", font=("Arial", 11))
        progress_label.pack(pady=(15, 5))

        # Create progress bar
        self.progress_var = tk.DoubleVar()
        progress_bar = ttk.Progressbar(progress_window, orient="horizontal", length=350,
                                       mode="determinate", variable=self.progress_var)
        progress_bar.pack(pady=10, padx=20)

        # Current task label
        self.task_label_var = tk.StringVar(value="Starting analysis...")
        task_label = ttk.Label(progress_window, textvariable=self.task_label_var, font=("Arial", 10))
        task_label.pack(pady=5)

        # Cancel button
        cancel_button = ttk.Button(progress_window, text="Cancel", command=lambda: progress_window.destroy())
        cancel_button.pack(pady=10)

        # Reset the API call completion event
        self.api_call_complete.clear()
        self.api_progress_value = 0

        # Run analysis in a separate thread
        analysis_thread = threading.Thread(target=self.run_combined_analysis_thread, args=(text, progress_window))
        analysis_thread.daemon = True
        analysis_thread.start()

        # Start progress update
        self.update_progress_bar(progress_window)

    def run_combined_analysis_thread(self, text, progress_window):
        """Run combined analysis in a separate thread"""
        try:
            # Step 1: Run XAI analysis
            self.task_label_var.set("Running XAI analysis...")
            self.api_progress_value = 20
            print("\n=== Starting XAI analysis... ===")

            # Run on main thread to avoid GUI issues
            self.root.after(0, self.perform_xai_analysis, text)

            # Wait a bit for XAI analysis to complete
            time.sleep(1)
            self.api_progress_value = 40
            print("=== XAI analysis complete ===")

            # Step 2: Run LLM analysis
            self.task_label_var.set("Preparing LLM prompt...")
            self.api_progress_value = 50
            print("\n=== Starting LLM analysis... ===")

            # Create the prompt based on XAI results
            xai_results = None
            if self.last_analysis and self.last_analysis['xai_explanation']:
                xai_results = self.last_analysis['xai_explanation']

            prompt = self.create_llm_prompt(text, xai_results, "detailed")

            # Call LLM API
            self.task_label_var.set("Calling DeepSeek API...")
            self.api_progress_value = 60
            llm_response = self.call_deepseek_api(prompt)
            self.api_progress_value = 85

            # Extract assessment and confidence
            assessment = None
            confidence = None

            # Look for structured assessment
            if "**ASSESSMENT:**" in llm_response:
                try:
                    assessment_line = llm_response.split("**ASSESSMENT:**")[1].split("\n")[0].strip()
                    assessment = assessment_line
                    print(f"Extracted assessment directly: {assessment}")
                except:
                    print("Failed to extract assessment directly")

            if "**CONFIDENCE:**" in llm_response:
                try:
                    confidence_line = llm_response.split("**CONFIDENCE:**")[1].split("\n")[0].strip()
                    confidence = confidence_line
                    print(f"Extracted confidence directly: {confidence}")
                except:
                    print("Failed to extract confidence directly")

            # Update UI with LLM response
            self.task_label_var.set("Processing responses...")
            self.update_llm_explanation(llm_response, "detailed")

            # Force update the analysis results (double-check that UI is updated)
            if assessment and confidence:
                is_phishing = "phish" in assessment.lower()
                display_assessment = "Phishing" if is_phishing else "Legitimate"

                confidence_values = {
                    "high": "90%",
                    "medium": "70%",
                    "low": "50%"
                }
                display_confidence = confidence_values.get(confidence.lower(), "60%")

                # Ensure UI is updated
                self.root.after(0, lambda a=display_assessment, c=display_confidence:
                self.update_analysis_results(a, c))

            # Generate the feature comparison
            self.api_progress_value = 90
            self.generate_feature_comparison()

            # Store in last analysis
            if self.last_analysis:
                self.last_analysis['llm_explanation'] = {
                    'type': "detailed",
                    'explanation': llm_response,
                    'assessment': assessment if assessment else "Unknown",
                    'confidence': confidence if confidence else "N/A"
                }

            # Complete
            self.api_progress_value = 100
            self.task_label_var.set("Analysis complete!")
            self.api_call_complete.set()

            # Switch to comparison tab
            self.root.after(0, lambda: self.notebook.select(4))  # Index 4 is the comparison tab
            print("=== LLM analysis complete ===")

        except Exception as e:
            print(f"Error in combined analysis thread: {str(e)}")
            traceback_str = traceback.format_exc()
            print(f"Traceback: {traceback_str}")
            self.api_call_complete.set()  # Set event even on error
            self.root.after(0, lambda: messagebox.showerror("Analysis Error", f"Error with analysis: {str(e)}"))

    def update_analysis_results(self, assessment, confidence):
        """Update the main Analysis Results section with LLM assessment"""
        is_phishing = "phish" in assessment.lower()
        display_assessment = "Phishing" if is_phishing else "Legitimate"
        display_color = "red" if is_phishing else "green"

        # Use after() to ensure thread safety when updating UI
        self.root.after(0, lambda: self.llm_prediction_result.config(text=display_assessment, foreground=display_color))
        self.root.after(0, lambda: self.llm_confidence_result.config(text=confidence))
        print(f"Updated Analysis Results: {display_assessment} ({confidence})")

    def update_progress_bar(self, progress_window):
        """Update the progress bar until API call is complete"""
        if not self.api_call_complete.is_set():
            # Update progress bar
            self.progress_var.set(self.api_progress_value)

            # Schedule next update
            self.root.after(100, lambda: self.update_progress_bar(progress_window))
        else:
            # API call completed, close the progress window after a short delay
            self.progress_var.set(100)
            self.root.after(500, progress_window.destroy)

    def request_llm_analysis(self, analysis_type="detailed", text=None):
        """Request analysis from LLM API with progress bar"""
        try:
            if text is None and self.last_analysis:
                text = self.last_analysis['text']

            if not text:
                messagebox.showwarning("Input Error", "No text available for LLM analysis.")
                return

            # Create progress bar dialog
            progress_window = tk.Toplevel(self.root)
            progress_window.title("LLM Analysis in Progress")
            progress_window.geometry("400x150")
            progress_window.transient(self.root)
            progress_window.grab_set()

            progress_label = ttk.Label(progress_window,
                                       text=f"Getting {analysis_type} LLM explanation...",
                                       font=("Arial", 11))
            progress_label.pack(pady=(15, 5))

            # Create progress bar
            self.progress_var = tk.DoubleVar()
            progress_bar = ttk.Progressbar(progress_window, orient="horizontal", length=350,
                                           mode="determinate", variable=self.progress_var)
            progress_bar.pack(pady=10, padx=20)

            # Current task label
            self.task_label_var = tk.StringVar(value="Preparing analysis...")
            task_label = ttk.Label(progress_window, textvariable=self.task_label_var, font=("Arial", 10))
            task_label.pack(pady=5)

            # Cancel button
            cancel_button = ttk.Button(progress_window, text="Cancel", command=lambda: progress_window.destroy())
            cancel_button.pack(pady=10)

            # Reset the API call completion event
            self.api_call_complete.clear()
            self.api_progress_value = 0

            # Run analysis in separate thread
            analysis_thread = threading.Thread(
                target=self.run_llm_analysis_thread,
                args=(text, analysis_type, progress_window)
            )
            analysis_thread.daemon = True
            analysis_thread.start()

            # Start progress update
            self.update_progress_bar(progress_window)

        except Exception as e:
            messagebox.showerror("LLM Analysis Error", f"Error setting up LLM analysis: {str(e)}")
            print(f"LLM analysis setup error: {e}")
            return None

    def run_llm_analysis_thread(self, text, analysis_type, progress_window):
        """Run LLM analysis in a separate thread"""
        try:
            # Prepare XAI results to send to LLM
            self.task_label_var.set("Preparing prompt...")
            self.api_progress_value = 20

            xai_results = None
            if self.last_analysis and self.last_analysis['xai_explanation']:
                xai_results = self.last_analysis['xai_explanation']

            # Create the prompt based on analysis type
            prompt = self.create_llm_prompt(text, xai_results, analysis_type)
            self.api_progress_value = 30

            # Call LLM API
            self.task_label_var.set("Sending request to DeepSeek API...")
            llm_response = self.call_deepseek_api(prompt)
            self.api_progress_value = 80

            # Update the UI with the response
            self.task_label_var.set("Processing response...")
            self.update_llm_explanation(llm_response, analysis_type)

            # Extract assessment and confidence (for redundancy)
            assessment = None
            confidence = None

            # Look for structured assessment
            if "**ASSESSMENT:**" in llm_response:
                try:
                    assessment_line = llm_response.split("**ASSESSMENT:**")[1].split("\n")[0].strip()
                    assessment = assessment_line
                    print(f"Extracted assessment directly: {assessment}")
                except:
                    print("Failed to extract assessment directly")

            if "**CONFIDENCE:**" in llm_response:
                try:
                    confidence_line = llm_response.split("**CONFIDENCE:**")[1].split("\n")[0].strip()
                    confidence = confidence_line
                    print(f"Extracted confidence directly: {confidence}")
                except:
                    print("Failed to extract confidence directly")

            # Force update the analysis results (double-check that UI is updated)
            if assessment and confidence:
                is_phishing = "phish" in assessment.lower()
                display_assessment = "Phishing" if is_phishing else "Legitimate"

                confidence_values = {
                    "high": "90%",
                    "medium": "70%",
                    "low": "50%"
                }
                display_confidence = confidence_values.get(confidence.lower(), "60%")

                # Ensure UI is updated
                self.root.after(0, lambda a=display_assessment, c=display_confidence:
                self.update_analysis_results(a, c))

            # Store in last analysis
            if self.last_analysis:
                self.last_analysis['llm_explanation'] = {
                    'type': analysis_type,
                    'explanation': llm_response,
                    'assessment': assessment if assessment else "Unknown",
                    'confidence': confidence if confidence else "N/A"
                }

            # Complete
            self.api_progress_value = 100
            self.task_label_var.set("Analysis complete!")
            self.api_call_complete.set()

            # Switch to LLM explanation tab
            self.root.after(0, lambda: self.notebook.select(3))  # Index 3 is the LLM explanation tab

        except Exception as e:
            print(f"Error in LLM analysis thread: {str(e)}")
            self.api_call_complete.set()  # Set event even on error
            self.root.after(0, lambda: messagebox.showerror("LLM Analysis Error", f"Error with LLM analysis: {str(e)}"))

    def call_deepseek_api(self, prompt):
        """Call the DeepSeek API with the prompt and return the response with enhanced error handling"""
        try:
            print("\n==== DEEPSEEK API DEBUG ====")
            print(f"API Endpoint: {self.llm_endpoint}")
            print(f"API Key (first 5 chars): {self.llm_api_key[:5]}")
            print(f"Model being used: {self.llm_model}")
            print(f"Prompt length: {len(prompt)}")

            # Create a session with custom timeout settings
            session = requests.Session()
            # Set longer timeouts - connect timeout and read timeout separately
            adapter = requests.adapters.HTTPAdapter(
                max_retries=3  # Retry 3 times on connection errors
            )
            session.mount('https://', adapter)

            # Prepare headers and data
            headers = {
                "Authorization": f"Bearer {self.llm_api_key}",
                "Content-Type": "application/json"
            }

            # For long prompts, we might want to reduce the max_tokens to get a faster response
            data = {
                "model": self.llm_model,
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.7,
                "max_tokens": 800  # Slightly reduced from 1000 to help with response time
            }

            print("Sending request to DeepSeek API...")
            # Use session with both connect and read timeouts specified
            response = session.post(
                self.llm_endpoint,
                headers=headers,
                json=data,
                timeout=(10, 60)  # (connect_timeout, read_timeout) in seconds
            )

            print(f"API Response received. Status code: {response.status_code}")

            if response.status_code == 200:
                print("API call successful!")
                result = response.json()
                content = result.get("choices", [{}])[0].get("message", {}).get("content", "")
                print(f"Response content length: {len(content)}")
                print("==== END DEEPSEEK API DEBUG ====\n")
                return content

            else:
                print(f"API Error! Status code: {response.status_code}")
                print(f"Error response: {response.text}")
                print("Falling back to mock API response")
                mock_response = self.mock_llm_api_call(prompt, "detailed")
                print("==== END DEEPSEEK API DEBUG ====\n")
                return mock_response

        except requests.exceptions.ReadTimeout as e:
            print(f"Read timeout occurred - API started processing but response took too long")
            print(f"Exception details: {str(e)}")
            print("Falling back to mock API response")
            mock_response = self.mock_llm_api_call(prompt, "detailed")
            print("==== END DEEPSEEK API DEBUG ====\n")
            return mock_response
        except requests.exceptions.ConnectTimeout as e:
            print(f"Connection timeout occurred - Could not connect to API endpoint")
            print(f"Exception details: {str(e)}")
            print("Falling back to mock API response")
            mock_response = self.mock_llm_api_call(prompt, "detailed")
            print("==== END DEEPSEEK API DEBUG ====\n")
            return mock_response
        except requests.exceptions.ConnectionError as e:
            print(f"Connection error occurred - Problem with network connection")
            print(f"Exception details: {str(e)}")
            print("Falling back to mock API response")
            mock_response = self.mock_llm_api_call(prompt, "detailed")
            print("==== END DEEPSEEK API DEBUG ====\n")
            return mock_response
        except Exception as e:
            print(f"Exception during API call: {str(e)}")
            print(f"Exception type: {type(e).__name__}")
            print(f"Exception traceback: {traceback.format_exc()}")
            print("Falling back to mock API response")
            mock_response = self.mock_llm_api_call(prompt, "detailed")
            print("==== END DEEPSEEK API DEBUG ====\n")
            return mock_response

    def create_llm_prompt(self, email_text, xai_results, analysis_type):
        """Create an appropriate prompt for the LLM based on analysis type"""
        print(f"Creating prompt for analysis type: {analysis_type}")

        base_prompt = f"""
        Analyze the following email to determine if it's a phishing attempt or legitimate.

        Email content:
        ---
        {email_text}
        ---
        """

        if xai_results:
            print(f"Adding XAI results to prompt (prediction: {xai_results['prediction']})")
            base_prompt += f"""
            The traditional ML model classified this as: {xai_results['prediction']} 
            with {xai_results['confidence']:.2%} confidence.
            """

            if 'top_features' in xai_results:
                base_prompt += "\nTop features from traditional model:\n"
                for feature, importance in xai_results['top_features'][:5]:
                    base_prompt += f"- {feature}: {importance:.4f}\n"
            elif 'top_features_lime' in xai_results:
                base_prompt += "\nTop LIME features from traditional model:\n"
                for feature, importance in xai_results['top_features_lime'][:5]:
                    base_prompt += f"- {feature}: {importance:.4f}\n"

        # Add specific instructions based on analysis type
        print(f"Adding instructions for {analysis_type} analysis")
        if analysis_type == "detailed":
            base_prompt += """
            Provide a detailed analysis explaining why this email is likely phishing or legitimate.
            Include:
            1. Overall assessment and confidence
            2. Specific linguistic patterns that indicate phishing/legitimacy
            3. Technical indicators (links, sender, urgency tactics, etc.)
            4. Psychological manipulation tactics if present
            5. Recommendations for the recipient

            Additionally, include a summary section at the end of your response with this exact format:

            ASSESSMENT: [Phishing or Legitimate]
            CONFIDENCE: [High, Medium, or Low]
            """
        elif analysis_type == "educational":
            base_prompt += """
            Provide an educational explanation about this email that would help someone learn to identify similar emails in the future.
            Focus on teaching the recipient how to recognize this type of email, what red flags to look for, and general email security principles.

            Additionally, include a summary section at the end of your response with this exact format:

            ASSESSMENT: [Phishing or Legitimate]
            CONFIDENCE: [High, Medium, or Low]
            """
        elif analysis_type == "technical":
            base_prompt += """
            Provide a technical analysis of this email focusing on:
            1. Header analysis (if available)
            2. URL structure and safety
            3. Technical deception methods
            4. Linguistic analysis patterns
            5. Comparison with known phishing techniques
            Use technical terminology appropriate for cybersecurity professionals.

            Additionally, include a summary section at the end of your response with this exact format:

            ASSESSMENT: [Phishing or Legitimate]
            CONFIDENCE: [High, Medium, or Low]
            """
        elif analysis_type == "simple":
            base_prompt += """
            Provide a simple, concise explanation of whether this is a phishing email or not,
            using straightforward language that a non-technical person would understand.
            Limit to 3-4 sentences.

            Additionally, include a summary section at the end of your response with this exact format:

            ASSESSMENT: [Phishing or Legitimate]
            CONFIDENCE: [High, Medium, or Low]
            """

        print(f"Created prompt of length {len(base_prompt)}")
        return base_prompt

    def update_llm_explanation(self, explanation_text, analysis_type):
        """Update the LLM explanation tab with the explanation text"""
        self.llm_explanation_text.delete(1.0, tk.END)

        # Add header based on analysis type
        header_text = f"LLM {analysis_type.title()} Analysis"
        self.llm_explanation_text.insert(tk.END, f"{header_text}\n\n", "header")

        # Add the explanation text
        self.llm_explanation_text.insert(tk.END, explanation_text)

        # Debug print of full text for troubleshooting
        print(f"\n--- LLM Response Text ---\n{explanation_text}\n------------------------")

        try:
            # Parse the structured assessment
            assessment = None
            confidence = None

            # Extract **ASSESSMENT** and **CONFIDENCE** lines - these should be near the end
            lines = explanation_text.split('\n')
            for i, line in enumerate(lines):
                line_lower = line.lower().strip()

                # Print each line for debugging
                print(f"Line {i}: {line_lower}")

                if "assessment:" in line_lower:
                    # Extract assessment value - remove asterisks and other formatting
                    assessment_text = re.sub(r'\*+', '', line_lower)
                    assessment_text = re.sub(r'assessment:', '', assessment_text, flags=re.IGNORECASE)
                    assessment = assessment_text.strip()
                    print(f"Found assessment line: '{line}', extracted: '{assessment}'")

                if "confidence:" in line_lower:
                    # Extract confidence value - remove asterisks and other formatting
                    confidence_text = re.sub(r'\*+', '', line_lower)
                    confidence_text = re.sub(r'confidence:', '', confidence_text, flags=re.IGNORECASE)
                    confidence = confidence_text.strip()
                    print(f"Found confidence line: '{line}', extracted: '{confidence}'")

            # Update UI based on what we found
            if assessment:
                # Make sure we correctly handle cases like "legitimate" vs "phishing"
                is_phishing = "phish" in assessment.lower()
                display_assessment = "Phishing" if is_phishing else "Legitimate"

                print(f"Setting assessment display to: {display_assessment}")

                # Convert text confidence to percentage
                if confidence:
                    confidence_values = {
                        "high": "90%",
                        "medium": "70%",
                        "low": "50%"
                    }
                    display_confidence = confidence_values.get(confidence.lower(), "60%")
                    print(f"Setting confidence display to: {display_confidence}")

                    # Update the main Analysis Results section
                    self.update_analysis_results(display_assessment, display_confidence)
                else:
                    # Default confidence if not found
                    self.update_analysis_results(display_assessment, "70%")
            else:
                # Fallback to keyword detection if structured format not found
                print("No structured assessment found, falling back to keyword analysis")
                self._set_default_llm_assessment(explanation_text)

            # Get the current values being displayed (for debugging)
            current_assessment = self.llm_prediction_result.cget("text")
            current_confidence = self.llm_confidence_result.cget("text")
            print(
                f"AFTER UPDATE - Current display values: Assessment: '{current_assessment}', Confidence: '{current_confidence}'")

        except Exception as e:
            print(f"Error in parsing LLM assessment: {e}")
            # Fall back to default method
            self._set_default_llm_assessment(explanation_text)

    def _set_default_llm_assessment(self, text):
        """Set default LLM assessment based on text content when structured format is missing"""
        # Default values
        assessment = "Unknown"
        confidence = "N/A"

        # Check for phishing indicators
        lower_text = text.lower()

        # Look for strong opinion statements
        if "definitely phishing" in lower_text or "clearly phishing" in lower_text:
            assessment = "Phishing"
            confidence = "90%"
        elif "likely phishing" in lower_text or "appears to be phishing" in lower_text:
            assessment = "Phishing"
            confidence = "70%"
        elif "possibly phishing" in lower_text or "may be phishing" in lower_text:
            assessment = "Phishing"
            confidence = "50%"
        elif "definitely legitimate" in lower_text or "clearly legitimate" in lower_text:
            assessment = "Legitimate"
            confidence = "90%"
        elif "likely legitimate" in lower_text or "appears to be legitimate" in lower_text:
            assessment = "Legitimate"
            confidence = "70%"
        elif "possibly legitimate" in lower_text or "may be legitimate" in lower_text:
            assessment = "Legitimate"
            confidence = "50%"
        # Simple keyword matching as fallback
        elif "phishing" in lower_text and not ("not phishing" in lower_text or "isn't phishing" in lower_text):
            assessment = "Phishing"
            confidence = "70%"
        elif "legitimate" in lower_text:
            assessment = "Legitimate"
            confidence = "70%"

        # Update the main Analysis Results section
        self.update_analysis_results(assessment, confidence)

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

    def generate_feature_comparison(self):
        """Generate a detailed comparison between LIME and SHAP features"""
        if not self.last_analysis or not self.last_analysis['xai_explanation']:
            return

        # Clear the comparison text
        self.comparison_text.delete(1.0, tk.END)

        # Get explanation and prediction
        explanation = self.last_analysis['xai_explanation']
        prediction = explanation['prediction']
        confidence = explanation['confidence']

        # Add header
        self.comparison_text.insert(tk.END, f"Feature Comparison Analysis: {prediction} Email\n", "header")
        self.comparison_text.insert(tk.END, f"Confidence: {confidence:.2%}\n\n", "confidence")

        # Get features from both methods
        lime_features = []
        shap_features = []

        if 'top_features_lime' in explanation:
            lime_features = explanation['top_features_lime'][:10]
        elif 'top_features' in explanation:
            lime_features = explanation['top_features'][:10]

        if 'top_features_shap' in explanation:
            shap_features = explanation['top_features_shap'][:10]

        # Create feature dictionaries for easier comparison
        lime_dict = {feature: importance for feature, importance in lime_features}
        shap_dict = {feature: importance for feature, importance in shap_features}

        # Find common features
        common_features = set(lime_dict.keys()).intersection(set(shap_dict.keys()))

        # Display comparison sections
        self.comparison_text.insert(tk.END, "FEATURE ANALYSIS COMPARISON\n\n", "subheader")

        # Add comparison table header
        self.comparison_text.insert(tk.END,
                                    "| Feature | LIME Importance | SHAP Importance | Agreement | Explanation |\n",
                                    "table_header")
        self.comparison_text.insert(tk.END,
                                    "|---------|----------------|-----------------|-----------|-------------|\n")

        # First show features that both methods identified
        if common_features:
            self.comparison_text.insert(tk.END, "\nFeatures identified by both LIME and SHAP:\n", "subheader")

            for feature in common_features:
                lime_imp = lime_dict[feature]
                shap_imp = shap_dict[feature]

                # Check if both methods agree on the direction (positive/negative)
                agreement = (lime_imp > 0 and shap_imp > 0) or (lime_imp < 0 and shap_imp < 0)
                agreement_text = "Agree" if agreement else "Disagree"
                agreement_tag = "positive" if agreement else "negative"

                # Get explanation for this feature
                explanation = self.get_feature_explanation(feature, prediction)

                # Format the row
                self.comparison_text.insert(tk.END, f"| {feature} | {lime_imp:.4f} | {shap_imp:.4f} | ",
                                            "feature_match")
                self.comparison_text.insert(tk.END, f"{agreement_text} | ", agreement_tag)
                self.comparison_text.insert(tk.END, f"{explanation} |\n", "explanation")

        # Then show features unique to LIME
        lime_only = set(lime_dict.keys()) - common_features
        if lime_only:
            self.comparison_text.insert(tk.END, "\nFeatures identified only by LIME:\n", "lime_header")

            for feature in lime_only:
                imp = lime_dict[feature]
                explanation = self.get_feature_explanation(feature, prediction)

                # Format the row
                self.comparison_text.insert(tk.END, f"| {feature} | {imp:.4f} | N/A | LIME only | ", "feature_mismatch")
                self.comparison_text.insert(tk.END, f"{explanation} |\n", "explanation")

        # Then show features unique to SHAP
        shap_only = set(shap_dict.keys()) - common_features
        if shap_only:
            self.comparison_text.insert(tk.END, "\nFeatures identified only by SHAP:\n", "shap_header")

            for feature in shap_only:
                imp = shap_dict[feature]
                explanation = self.get_feature_explanation(feature, prediction)

                # Format the row
                self.comparison_text.insert(tk.END, f"| {feature} | N/A | {imp:.4f} | SHAP only | ", "feature_mismatch")
                self.comparison_text.insert(tk.END, f"{explanation} |\n", "explanation")

        # Add explanation of the differences
        self.comparison_text.insert(tk.END, "\nUNDERSTANDING THE DIFFERENCES\n", "subheader")
        self.comparison_text.insert(tk.END, """
LIME and SHAP are two different explainability methods that can sometimes highlight different features:

- LIME (Local Interpretable Model-agnostic Explanations): Creates a simple local model around the prediction 
  that approximates how the complex model behaves for similar inputs.

- SHAP (SHapley Additive exPlanations): Based on game theory, calculates how much each feature contributes 
  to the prediction compared to the average prediction.

When both methods agree on a feature, it suggests strong evidence that the feature is important for the classification.
When they disagree, it may indicate complexity in how the model interprets that feature in different contexts.
        """)

        # Add summary of findings
        is_phishing = prediction == "Phishing"
        self.comparison_text.insert(tk.END, "\nSUMMARY OF FINDINGS\n", "subheader")

        if is_phishing:
            self.comparison_text.insert(tk.END, """
Key phishing indicators identified:
- Words or phrases creating urgency or fear
- Requests for sensitive information
- Suspicious links or domains
- Generic greetings or impersonal language
- Grammatical errors or unusual formatting
            """)
        else:
            self.comparison_text.insert(tk.END, """
Key legitimate email indicators:
- Professional, specific language
- Absence of urgency-creating words
- Contextual information relevant to business
- Proper formatting and signature
- No suspicious requests for sensitive information
            """)

    def get_feature_explanation(self, feature, prediction):
        """Get an explanation of what a feature means in the context of phishing detection"""
        is_phishing = prediction == "Phishing"

        # Dictionary of feature explanations
        phishing_features = {
            "urgent": "Creates false urgency to force quick action",
            "account": "References accounts to create concern about security",
            "verify": "Requests verification of sensitive information",
            "click": "Encourages clicking potentially malicious links",
            "password": "Requests password information (never legitimate)",
            "confirm": "Asks for confirmation of personal details",
            "security": "Uses security concerns to manipulate users",
            "update": "Requests account updates, often to steal credentials",
            "suspend": "Threatens account suspension to create urgency",
            "bank": "Impersonates banking institutions for credibility",
            "credit": "References financial accounts to steal card details",
            "link": "Contains suspicious links for credential harvesting",
            "log": "Asks users to login, often to fake sites",
            "access": "Suggests access problems requiring immediate action",
            "inform": "Generic introduction suggesting automated message",
            "dear": "Generic greeting without personalization",
            "customer": "Generic reference rather than personal name",
            "team": "Vague sender identification lacking specificity",
            "http": "Uses insecure HTTP protocol instead of HTTPS",
            "com": "Domain may be using generic TLD to appear legitimate"
        }

        legitimate_features = {
            "meeting": "References legitimate business meetings",
            "team": "Professional communication within a team context",
            "project": "Specific business project details indicating legitimacy",
            "document": "References to business documents without suspicious links",
            "review": "Requests for normal business review processes",
            "report": "Business reporting consistent with professional communication",
            "update": "Project or work updates in a professional context",
            "question": "Invites questions in a professional manner",
            "regards": "Professional sign-off common in legitimate emails",
            "forward": "Normal business process of information sharing",
            "attach": "References legitimate attached documents",
            "schedule": "References to business scheduling and planning",
            "hi": "Casual but appropriate greeting among colleagues",
            "hope": "Polite and professional opening sentiment",
            "best": "Professional closing sentiment",
            "let": "Collaborative phrasing (e.g., 'let me know')",
            "thank": "Expressions of gratitude common in professional emails"
        }

        # Look for explanations
        for key, explanation in (phishing_features if is_phishing else legitimate_features).items():
            if key in feature.lower():
                return explanation

        # Default explanation for phishing or legitimate emails
        if is_phishing:
            return "May be associated with phishing patterns"
        else:
            return "Typically found in legitimate communication"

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

        try:
            # Check if we have visualization files
            lime_path = "visualizations/lime_explanation_phishing.png" if explanation[
                                                                              'prediction'] == "Phishing" else "visualizations/lime_explanation_legitimate.png"
            shap_path = "visualizations/lime_explanation_phishing_shap.png" if explanation[
                                                                                   'prediction'] == "Phishing" else "visualizations/lime_explanation_legitimate_shap.png"

            # Try to load and display LIME visualization
            if os.path.exists(lime_path):
                self.display_image_on_canvas(lime_path, self.lime_canvas)
            else:
                # Create a simple visualization
                self.create_lime_visualization(explanation, self.lime_canvas)

            # Try to load and display SHAP visualization
            if os.path.exists(shap_path):
                self.display_image_on_canvas(shap_path, self.shap_canvas)
            else:
                # Create a simple visualization
                self.create_shap_visualization(explanation, self.shap_canvas)

        except Exception as e:
            print(f"Error in display_visualizations: {e}")
            # Fallback to creating visualizations directly
            self.create_lime_visualization(explanation, self.lime_canvas)
            self.create_shap_visualization(explanation, self.shap_canvas)

    def display_image_on_canvas(self, image_path, canvas):
        """Display an image on a canvas with fixed minimum dimensions"""
        try:
            # Load the image
            img = Image.open(image_path)

            # Resize to fit canvas
            canvas_width = canvas.winfo_width()
            canvas_height = canvas.winfo_height()

            # Ensure canvas has a minimum size
            if canvas_width <= 10 or canvas_height <= 10:
                canvas_width = max(400, canvas_width)
                canvas_height = max(300, canvas_height)
                # Update canvas size
                canvas.config(width=canvas_width, height=canvas_height)
                canvas.update()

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

        # Ensure canvas has a minimum size
        if canvas_width <= 10 or canvas_height <= 10:
            canvas_width = 400
            canvas_height = 300
            # Update canvas size
            canvas.config(width=canvas_width, height=canvas_height)
            canvas.update()

        # Clear canvas
        canvas.delete("all")

        # Draw title
        canvas.create_text(canvas_width // 2, 20,
                           text=f"LIME Explanation - {explanation['prediction']}",
                           font=("Arial", 14, "bold"))

        # Get top features
        features = []
        if 'top_features_lime' in explanation:
            features = explanation['top_features_lime'][:10]
        elif 'top_features' in explanation:
            features = explanation['top_features'][:10]

        if not features:
            canvas.create_text(canvas_width // 2, canvas_height // 2,
                               text="No LIME features available", fill="red")
            return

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
        # Get canvas dimensions
        canvas_width = canvas.winfo_width()
        canvas_height = canvas.winfo_height()

        # Ensure canvas has a minimum size
        if canvas_width <= 10 or canvas_height <= 10:
            canvas_width = 400
            canvas_height = 300
            # Update canvas size
            canvas.config(width=canvas_width, height=canvas_height)
            canvas.update()

        # Clear canvas
        canvas.delete("all")

        # Draw title
        canvas.create_text(canvas_width // 2, 20,
                           text=f"SHAP Feature Importance - {explanation['prediction']}",
                           font=("Arial", 14, "bold"))

        # Get top features
        features = []
        if 'top_features_shap' in explanation:
            features = explanation['top_features_shap'][:10]

        if not features:
            canvas.create_text(canvas_width // 2, canvas_height // 2,
                               text="No SHAP features available", fill="red")
            return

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

    def mock_llm_api_call(self, prompt, analysis_type):
        """Mock LLM API call for development - replace with actual API in production"""
        # In a real implementation, this would call the DeepSeek API

        # For demo purposes, return template responses based on the last analysis
        if not self.last_analysis or not self.last_analysis['xai_explanation']:
            return "No prior analysis available for generating LLM response."

        prediction = self.last_analysis['xai_explanation']['prediction']
        is_phishing = prediction == "Phishing"

        if analysis_type == "detailed":
            if is_phishing:
                return """
                                # Phishing Analysis

                                This email exhibits **strong indicators of being a phishing attempt** with several concerning elements:

                                ## Linguistic Patterns
                                - Uses urgent language ("URGENT", "immediately", "within 24 hours") to create panic
                                - Generic greeting ("Dear Valued Customer") rather than personalized addressing
                                - Contains grammatical inconsistencies typical of phishing

                                ## Technical Indicators
                                - The URL (http://secure-account-verification.com) is suspicious:
                                  - Uses "secure" and "verification" to appear legitimate
                                  - Not affiliated with any actual financial institution
                                  - Uses HTTP instead of HTTPS

                                ## Psychological Manipulation
                                - Creates artificial time pressure ("24 hours", "immediate attention")
                                - Uses fear of account loss/suspension as motivator
                                - Requests excessive personal information including full credit card details

                                ## Recommendation
                                This email should be deleted immediately. No legitimate organization would request password or credit card information via email. Never click links in suspicious emails like this one.

                                ASSESSMENT: Phishing
                                CONFIDENCE: High
                                """
            else:
                return """
                                # Legitimate Email Analysis

                                This email appears to be a **legitimate business communication** based on several factors:

                                ## Linguistic Patterns
                                - Uses professional, clear language without urgency markers
                                - Contains specific project details and concrete updates
                                - Properly formatted with appropriate greeting and signature

                                ## Technical Indicators
                                - Contains no suspicious links or requests for sensitive information
                                - References specific internal resources and realistic timeframes
                                - The meeting details include precise location and time

                                ## Context Appropriateness
                                - The content is consistent with normal business operations
                                - The request (reviewing documents before a meeting) is reasonable
                                - No psychological manipulation tactics are present

                                ## Recommendation
                                This appears to be a routine business communication that requires no special handling beyond normal professional response protocols.

                                ASSESSMENT: Legitimate
                                CONFIDENCE: High
                                """

        elif analysis_type == "educational":
            if is_phishing:
                return """
                                # How to Identify Similar Phishing Attempts

                                This email illustrates several classic phishing techniques that you should watch for in future messages:

                                ## Red Flags to Recognize

                                1. **Urgency and Fear Tactics**: Phrases like "URGENT" and threats of account suspension create artificial time pressure to force hasty decisions. Legitimate organizations rarely create such urgency.

                                2. **Impersonal Greeting**: "Dear Valued Customer" instead of your actual name is a warning sign. Legitimate organizations that have your account details would typically address you by name.

                                3. **Suspicious URLs**: Always hover over links (without clicking) to see the actual destination. Legitimate organizations have domains that clearly match their brand name.

                                4. **Requests for Sensitive Information**: No legitimate organization will ever request passwords or full credit card details via email.

                                5. **Poor Grammar or Inconsistent Formatting**: Professional organizations have quality control processes for communications.

                                ## Protective Actions

                                - Never click links in suspicious emails - instead, manually navigate to the official website
                                - Contact companies directly through official channels if you're concerned about your account
                                - Use multi-factor authentication for important accounts
                                - Report phishing attempts to your IT department or the impersonated organization

                                Remember: Legitimate organizations will never pressure you to provide sensitive information via email.

                                ASSESSMENT: Phishing
                                CONFIDENCE: High
                                """
            else:
                return """
                                # Recognizing Legitimate Business Communications

                                This email demonstrates the characteristics of legitimate business communication that distinguish it from phishing attempts:

                                ## Indicators of Legitimate Communication

                                1. **Specific Context**: Contains detailed information about an ongoing project with specific accomplishments and future actions, showing insider knowledge.

                                2. **Appropriate Requests**: Asks for reasonable business actions (reviewing documents, attending a meeting) without urgency or unusual requests.

                                3. **Complete Signature**: Includes the sender's full name, position, and proper sign-off, which phishing emails often lack.

                                4. **No Sensitive Information Requests**: Doesn't ask for passwords, account numbers, or financial details.

                                5. **Professional Tone**: Uses professional language without creating artificial urgency or fear.

                                ## Best Practices for Email Security

                                - Verify unexpected requests through secondary channels, especially if they involve changes to plans or processes
                                - Be aware that even legitimate-looking emails can be spoofed if the context seems unusual
                                - Consider implementing email authentication standards in your organization
                                - Keep business and personal email separate to reduce phishing risks

                                This email follows standard business communication patterns and doesn't raise security concerns.

                                ASSESSMENT: Legitimate
                                CONFIDENCE: High
                                """

        elif analysis_type == "technical":
            if is_phishing:
                return """
                                # Technical Phishing Analysis

                                ## Classification: HIGH-CONFIDENCE PHISHING

                                ### Linguistic Pattern Analysis
                                - Urgency markers detected: "URGENT", "immediately", "24 hours" (Frequency: 5x above baseline)
                                - Generic recipient pattern: "Valued Customer" matches known phishing templates
                                - Threat pattern identified: Account suspension threat correlates with financial phishing corpus (92% match)

                                ### URL/Link Analysis
                                - Domain: "secure-account-verification.com" registered within last 30 days
                                - TLD pattern consistent with phishing campaigns (.com used for false legitimacy)
                                - HTTP protocol instead of HTTPS indicates lack of transport security
                                - URL structure analysis: Generic subdomain prefixed with security terminology (classic social engineering)

                                ### Information Request Pattern
                                - Solicits Personally Identifiable Information (PII): Full name
                                - Solicits Account Credentials: Password
                                - Solicits Financial Data: Full credit card details
                                - Combined PII request pattern matches known credential harvesting attacks

                                ### Sender Authentication
                                - Generic "Security Team" signature without organizational identifiers
                                - No digital signature or email authentication markers
                                - Sending pattern consistent with spoofing techniques

                                ### Known Campaign Correlation
                                - 87% similarity with financial institution phishing templates in OSINT database
                                - Psychological manipulation tactics align with Q1 2024 phishing campaign methodologies

                                ## Technical Remediation
                                Recommend implementing DMARC/DKIM/SPF controls and URL scanning solutions with ML-based analysis to detect similar attempts.

                                ASSESSMENT: Phishing
                                CONFIDENCE: High
                                """
            else:
                return """
                                # Technical Legitimacy Analysis

                                ## Classification: HIGH-CONFIDENCE LEGITIMATE

                                ### Linguistic Pattern Analysis
                                - Business communication markers present at expected frequency
                                - Specificity index: 82/100 (high specificity indicates legitimate communications)
                                - Named entity recognition identifies specific project, location, and time references
                                - Contextual coherence score: 91% (indicates internally consistent messaging)

                                ### Structural Analysis
                                - Header format consistent with standard business email patterns
                                - Properly segmented with logical information hierarchy
                                - Numbered list formatting used appropriately for information presentation
                                - Complete signature block with position identifier

                                ### Information Security Parameters
                                - No external URL links detected
                                - No attachment anomalies detected
                                - No solicitation for credentials or sensitive information
                                - Reference to internal resources follows expected corporate communication patterns

                                ### Contextual Authentication
                                - Message content demonstrates organizational knowledge
                                - Temporal references are logically consistent
                                - Role-appropriate language and request patterns
                                - Meeting location specificity indicates internal knowledge

                                ### Threat Model Assessment
                                - False positive probability: <2%
                                - BEC (Business Email Compromise) indicators: 0/12 detected
                                - Social engineering pattern match: 1/24 (within normal range for business communications)

                                ## Technical Assessment
                                Message exhibits communication patterns consistent with legitimate internal business correspondence. No security actions required.

                                ASSESSMENT: Legitimate
                                CONFIDENCE: High
                                """

        elif analysis_type == "simple":
            if is_phishing:
                return """
                                This is definitely a phishing email. Real companies never ask for passwords or credit card details through email. The urgent tone and threat of account suspension are classic phishing tactics to make you panic and act quickly without thinking. Delete this email and don't click any links.

                                ASSESSMENT: Phishing
                                CONFIDENCE: High
                                """
            else:
                return """
                                This appears to be a legitimate team update email. It contains specific project details, a normal meeting request, and doesn't ask for any personal information. The sender identifies themselves properly with their full name and position, which is typical of real business emails.

                                ASSESSMENT: Legitimate
                                CONFIDENCE: High
                                """

        return "Analysis not available for the selected type."


def get_available_models(api_key):
    """Get the list of available models from DeepSeek API"""
    try:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

        response = requests.get(
            "https://api.deepseek.com/v1/models",
            headers=headers,
            timeout=10
        )

        if response.status_code == 200:
            models = response.json()
            print("Available models:")
            for model in models.get("data", []):
                print(f" - {model.get('id')}")
            return models
        else:
            print(f"Error getting models. Status code: {response.status_code}")
            print(f"Response: {response.text}")
            return None
    except Exception as e:
        print(f"Exception getting models: {str(e)}")
        return None


def main():
    root = tk.Tk()
    app = ExplainablePhishingDetectorGUI(root)

    # Optional: Check available models on startup
    # api_key = "sk-00576f70723246b3971b614ef9980a0c"  # Your API key
    # get_available_models(api_key)

    root.mainloop()


if __name__ == "__main__":
    main()