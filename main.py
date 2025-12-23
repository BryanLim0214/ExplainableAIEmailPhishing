import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
import re
import string
import pickle
import os
import warnings

# Assuming these are your custom classes
from enhanced_features import EnhancedPhishingVectorizer
from analysis.feature_mapping import FeatureMapper
from analysis.error_analysis import ErrorAnalyzer
from analysis.visualization import VisualizationGenerator
from analysis.dataset_analysis import DatasetAnalyzer
from explainable_model import ExplainablePhishingModel

warnings.filterwarnings('ignore')


def preprocess_text(text):
    """Preprocess text by lowercasing, removing punctuation, numbers, and extra whitespace."""
    if isinstance(text, str):
        text = text.lower()
        text = ''.join([char for char in text if char not in string.punctuation])
        text = re.sub(r'\d+', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    return ""


def load_dataset(file_path, source_name, text_col=None, label_col=None):
    """Load a dataset from a file path and preprocess it."""
    try:
        if not os.path.exists(file_path):
            print(f"Error: File {file_path} does not exist.")
            return None

        data = pd.read_csv(file_path)
        print(f"Loaded {source_name}: {len(data)} emails")
        print(f"Available columns in {source_name}: {data.columns.tolist()}")

        # Handle specific cases for column names
        if source_name == 'Original':
            text_col = 'text_combined'
            label_col = 'label'
        elif source_name == 'spam_assassin':
            text_col = 'text'
            label_col = 'target'
        elif source_name == 'Enron_Data_Fraud':
            text_col = 'Body'  # Use 'Body' instead of 'text'
            label_col = 'Label'  # Ensure this matches the actual label column name

        if text_col is None:
            text_column_options = ['body', 'text', 'content', 'email', 'message', 'Message', 'email_text']
            for col in text_column_options:
                if col in data.columns:
                    text_col = col
                    break

        if label_col is None:
            label_column_options = ['label', 'is_phishing', 'phishing', 'class', 'Spam/Ham', 'target', 'Label']
            for col in label_column_options:
                if col in data.columns:
                    label_col = col
                    break

        processed_data = pd.DataFrame({
            'text': data[text_col],
            'label': data[label_col],
            'source': source_name
        })

        # Convert 'ham'/'spam' labels to binary (0/1)
        if processed_data['label'].dtype == object:
            if processed_data['label'].str.lower().isin(['ham', 'spam']).any():
                processed_data['label'] = processed_data['label'].str.lower().map({'ham': 0, 'spam': 1})
                print(f"Converted text labels to binary for {source_name}")

        processed_data['label'] = pd.to_numeric(processed_data['label'], errors='coerce')
        invalid_labels = processed_data['label'].isna().sum()
        if invalid_labels > 0:
            print(f"Warning: Dropped {invalid_labels} rows with invalid labels in {source_name}")
            processed_data = processed_data.dropna(subset=['label'])

        print(f"Preprocessing {source_name} text...")
        processed_data['processed_text'] = processed_data['text'].apply(preprocess_text)

        return processed_data

    except Exception as e:
        print(f"Error loading {source_name}: {e}")
        return None


def load_all_datasets():
    """Load all datasets from the data directory."""
    datasets = []
    dataset_configs = [
        {'path': 'data/CEAS_08.csv', 'name': 'CEAS_08', 'text_col': 'body', 'label_col': 'label'},
        {'path': 'data/Enron.csv', 'name': 'Enron', 'text_col': 'body', 'label_col': 'label'},
        {'path': 'data/Ling.csv', 'name': 'Ling', 'text_col': 'body', 'label_col': 'label'},
        {'path': 'data/Nazario.csv', 'name': 'Nazario', 'text_col': 'body', 'label_col': 'label'},
        {'path': 'data/Nigerian_Fraud.csv', 'name': 'Nigerian_Fraud', 'text_col': 'body', 'label_col': 'label'},
        {'path': 'data/phishing_email.csv', 'name': 'Original', 'text_col': None, 'label_col': 'label'},
        {'path': 'data/spam_assassin.csv', 'name': 'SpamAssassin', 'text_col': 'text', 'label_col': 'target'},
        {'path': 'data/educational_phishing_examples.csv', 'name': 'Educational', 'text_col': 'content',
         'label_col': 'label'},
        {'path': 'data/enron_spam_data.csv', 'name': 'Enron_Spam', 'text_col': 'Message', 'label_col': 'Spam/Ham'}
    ]

    for config in dataset_configs:
        dataset = load_dataset(config['path'], config['name'], config['text_col'], config['label_col'])
        if dataset is not None and len(dataset) > 0:
            datasets.append(dataset)

    if datasets:
        combined_df = pd.concat(datasets, ignore_index=True)
        combined_df.drop_duplicates(subset=['text'], inplace=True)  # Remove duplicates based on text
        print(f"Combined all datasets: {len(combined_df)} emails")
        return combined_df
    else:
        print("No datasets were successfully loaded")
        return None


def summarize_label_distribution(all_data):
    """Summarize the label distribution for each dataset."""
    print("\n=== Label Distribution by Dataset ===")

    # Group by source and label, then count occurrences
    distribution = all_data.groupby(['source', 'label']).size().unstack(fill_value=0)

    # Print the distribution
    print(distribution)

    # Visualize the distribution
    plt.figure(figsize=(10, 6))
    distribution.plot(kind='bar', stacked=True, color=['green', 'red'])
    plt.title('Label Distribution by Dataset')
    plt.xlabel('Dataset')
    plt.ylabel('Count')
    plt.xticks(rotation=45)
    plt.legend(['Not Phishing (0)', 'Phishing (1)'])
    plt.tight_layout()
    plt.savefig('visualizations/label_distribution_by_dataset.png')
    plt.close()


def analyze_dataset(data, title="Dataset Analysis"):
    """Analyze a dataset and create visualizations."""
    print(f"\n=== {title} ===")
    print("\nLabel distribution:")
    label_counts = data['label'].value_counts()
    print(label_counts)

    os.makedirs('visualizations', exist_ok=True)

    plt.figure(figsize=(8, 6))
    sns.countplot(x='label', data=data, palette=['green', 'red'])
    plt.title(f'Distribution of Email Labels - {title}')
    plt.xlabel('Label (0: Legitimate, 1: Phishing)')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(f'visualizations/label_distribution_{title.replace(" ", "_").lower()}.png')
    plt.close()


def analyze_feature_importance(model, source):
    """Analyze feature importance for the given model."""
    try:
        # Check if the model is a pipeline or a custom explainable model
        if hasattr(model, 'named_steps'):
            vectorizer = model.named_steps['vectorizer']
            classifier = model.named_steps['classifier']
        elif isinstance(model, ExplainablePhishingModel):
            # If it's your custom explainable model, access the underlying pipeline
            vectorizer = model.pipeline.named_steps['vectorizer']
            classifier = model.pipeline.named_steps['classifier']
        else:
            print(f"Warning: Model for {source} is not a recognized pipeline.")
            return

        feature_importances = classifier.coef_[0]
        feature_names = vectorizer.get_feature_names_out()

        # Plot feature importance
        plt.figure(figsize=(10, 6))
        sns.barplot(x=feature_importances, y=feature_names)
        plt.title(f'Feature Importance - {source}')
        plt.xlabel('Importance')
        plt.ylabel('Features')
        plt.tight_layout()
        plt.savefig(f'visualizations/feature_importance_{source.replace(" ", "_").lower()}.png')
        plt.close()

    except Exception as e:
        print(f"Warning: Could not generate feature importance plot for {source}: {e}")


def train_and_evaluate_enhanced_model(data, model_name="enhanced_phishing_model"):
    """Train and evaluate an enhanced phishing detection model."""
    print(f"\n=== Training and Evaluating Enhanced Model: {model_name} ===")

    X_train, X_test, y_train, y_test = train_test_split(
        data['processed_text'],
        data['label'],
        test_size=0.2,
        random_state=42,
        stratify=data['label']
    )

    pipeline = Pipeline([
        ('vectorizer', EnhancedPhishingVectorizer()),
        ('classifier', LogisticRegression(max_iter=1000, C=1.0))
    ])

    explainable_model = ExplainablePhishingModel(pipeline)
    explainable_model.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')

    print("\nEnhanced Model Performance:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Legitimate', 'Phishing'],
                yticklabels=['Legitimate', 'Phishing'])
    plt.title(f'Confusion Matrix - {model_name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(f'visualizations/confusion_matrix_{model_name}.png')
    plt.close()

    with open(f'{model_name}.pkl', 'wb') as f:
        pickle.dump(explainable_model, f)
    print(f"\nModel saved as '{model_name}.pkl'")

    return explainable_model


def compare_models(data):
    """Train and compare standard and enhanced models."""
    print("\n=== Comparing Standard and Enhanced Models ===")

    X_train, X_test, y_train, y_test = train_test_split(
        data['processed_text'],
        data['label'],
        test_size=0.2,
        random_state=42,
        stratify=data['label']
    )

    from sklearn.feature_extraction.text import TfidfVectorizer
    standard_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ('classifier', LogisticRegression(max_iter=1000, C=1.0))
    ])

    enhanced_pipeline = Pipeline([
        ('vectorizer', EnhancedPhishingVectorizer()),
        ('classifier', LogisticRegression(max_iter=1000, C=1.0))
    ])

    print("Training standard model...")
    standard_pipeline.fit(X_train, y_train)

    print("Training enhanced model...")
    enhanced_pipeline.fit(X_train, y_train)

    standard_pred = standard_pipeline.predict(X_test)
    enhanced_pred = enhanced_pipeline.predict(X_test)

    standard_accuracy = accuracy_score(y_test, standard_pred)
    enhanced_accuracy = accuracy_score(y_test, enhanced_pred)

    standard_precision, standard_recall, standard_f1, _ = precision_recall_fscore_support(
        y_test, standard_pred, average='weighted'
    )
    enhanced_precision, enhanced_recall, enhanced_f1, _ = precision_recall_fscore_support(
        y_test, enhanced_pred, average='weighted'
    )

    print("\nModel Comparison:")
    print(f"{'Metric':<15} {'Standard Model':<15} {'Enhanced Model':<15} {'Improvement':<15}")
    print("-" * 60)
    print(
        f"{'Accuracy':<15} {standard_accuracy:.4f} {enhanced_accuracy:.4f} {enhanced_accuracy - standard_accuracy:.4f}")
    print(
        f"{'Precision':<15} {standard_precision:.4f} {enhanced_precision:.4f} {enhanced_precision - standard_precision:.4f}")
    print(f"{'Recall':<15} {standard_recall:.4f} {enhanced_recall:.4f} {enhanced_recall - standard_recall:.4f}")
    print(f"{'F1 Score':<15} {standard_f1:.4f} {enhanced_f1:.4f} {enhanced_f1 - standard_f1:.4f}")

    plt.figure(figsize=(10, 6))
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
    standard_scores = [standard_accuracy, standard_precision, standard_recall, standard_f1]
    enhanced_scores = [enhanced_accuracy, enhanced_precision, enhanced_recall, enhanced_f1]

    x = np.arange(len(metrics))
    width = 0.35

    plt.bar(x - width / 2, standard_scores, width, label='Standard Model')
    plt.bar(x + width / 2, enhanced_scores, width, label='Enhanced Model')

    plt.xlabel('Metrics')
    plt.ylabel('Scores')
    plt.title('Standard vs Enhanced Model Performance')
    plt.xticks(x, metrics)
    plt.legend()
    plt.ylim(0, 1)

    plt.tight_layout()
    plt.savefig('visualizations/model_comparison.png')
    plt.close()

    with open('standard_model.pkl', 'wb') as f:
        pickle.dump(standard_pipeline, f)

    with open('enhanced_model.pkl', 'wb') as f:
        pickle.dump(enhanced_pipeline, f)

    print("\nBoth models saved as 'standard_model.pkl' and 'enhanced_model.pkl'")

    return standard_pipeline, enhanced_pipeline


def create_explanation_function(pipeline, feature_mapper=None):
    """Create a function to explain model predictions."""
    if hasattr(pipeline.named_steps.get('vectorizer', None), 'get_feature_names_out'):
        vectorizer = pipeline.named_steps['vectorizer']
        classifier = pipeline.named_steps['classifier']
        feature_names = vectorizer.get_feature_names_out()
    else:
        vectorizer = pipeline.named_steps['tfidf']
        classifier = pipeline.named_steps['classifier']
        feature_names = vectorizer.get_feature_names_out()

    coefficients = classifier.coef_[0]

    def explain_prediction(email_text):
        # Preprocess the text
        processed_text = preprocess_text(email_text)

        # Get prediction and probability
        prediction = pipeline.predict([processed_text])[0]
        probability = pipeline.predict_proba([processed_text])[0]

        # Get feature values
        transformed_data = vectorizer.transform([processed_text])

        # Check if transformed_data is sparse or dense
        if hasattr(transformed_data, 'toarray'):
            feature_values = transformed_data.toarray()[0]
        else:
            feature_values = transformed_data  # It's already a dense array

        # Calculate feature contributions
        contributions = feature_values * coefficients

        # Create feature contributions list
        feature_contributions = list(zip(feature_names, contributions))

        # Ensure contributions are scalars
        feature_contributions = [(feat, float(contrib)) if np.isscalar(contrib) else (feat, float(contrib[0])) for feat, contrib in feature_contributions]

        # Sort by absolute contribution
        feature_contributions.sort(key=lambda x: abs(x[1]), reverse=True)

        # Prepare explanation
        explanation = {
            'prediction': 'Phishing' if prediction == 1 else 'Legitimate',
            'confidence': probability.max(),
            'top_features': feature_contributions[:10]  # Get top 10 features
        }

        return explanation

    return explain_prediction


def main():
    os.makedirs('visualizations', exist_ok=True)

    all_data = load_all_datasets()

    if all_data is None or len(all_data) == 0:
        print("No datasets available. Exiting.")
        return

    # Summarize label distribution
    summarize_label_distribution(all_data)

    feature_mapper = FeatureMapper()
    error_analyzer = ErrorAnalyzer(None, feature_mapper)
    visualizer = VisualizationGenerator(feature_mapper)
    dataset_analyzer = DatasetAnalyzer(feature_mapper)

    analyze_dataset(all_data, "All Datasets")

    pipeline = Pipeline([
        ('vectorizer', EnhancedPhishingVectorizer()),
        ('classifier', LogisticRegression(max_iter=1000, C=1.0))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        all_data['processed_text'],
        all_data['label'],
        test_size=0.2,
        random_state=42,
        stratify=all_data['label']
    )

    print("\n=== Training Explainable AI Model ===")
    explainable_model = ExplainablePhishingModel(pipeline)
    explainable_model.fit(X_train, y_train)

    y_pred = explainable_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')

    print("\nExplainable Model Performance:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    try:
        with open('explainable_phishing_model.pkl', 'wb') as f:
            pickle.dump(explainable_model, f)
        print("Explainable model saved as 'explainable_phishing_model.pkl'")
    except Exception as e:
        print(f"Warning: Could not save explainable model: {e}")

    enhanced_model = train_and_evaluate_enhanced_model(all_data, "enhanced_phishing_model")

    error_analyzer.model = enhanced_model

    print("\n=== Enhanced Analysis by Dataset Source ===")
    for source in all_data['source'].unique():
        source_data = all_data[all_data['source'] == source]

        # Check for sufficient data
        if len(source_data) < 10:
            print(f"Skipping {source} - insufficient data")
            continue

        print(f"\nAnalyzing {source} dataset...")
        X = source_data['processed_text']
        y = source_data['label']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        error_results = error_analyzer.analyze_errors(X_test, y_test, source)

        # Analyze feature importance
        analyze_feature_importance(enhanced_model, source)

        if source == 'Educational':
            educational_analysis = dataset_analyzer.analyze_educational_dataset(source_data, enhanced_model)
            print("\nEducational Dataset Analysis:")
            print(educational_analysis)

    standard_model, enhanced_model = compare_models(all_data)

    explain_prediction = create_explanation_function(enhanced_model, feature_mapper)

    print("\n=== Example Explanation with Enhanced Model ===")
    example_email = "Dear user, your account has been compromised. Please click the link below to reset your password."
    explanation = explain_prediction(example_email)

    mapped_explanation = {
        'prediction': explanation['prediction'],
        'confidence': explanation['confidence'],
        'top_features': [(feature_mapper.get_mapped_name(feat), contrib) for feat, contrib in
                         explanation['top_features']]
    }

    print(f"Prediction: {mapped_explanation['prediction']}")
    print(f"Confidence: {mapped_explanation['confidence']:.4f}")
    print("Top contributing features:")
    for feature, contribution in mapped_explanation['top_features']:
        print(f"  - {feature}: {contribution:.4f}")

    print("\n=== Testing Explainable AI with Different Examples ===")
    test_emails = [
        "Urgent: Your account will be suspended. Click here to verify.",
        "Meeting scheduled for tomorrow at 2 PM in the conference room.",
        "You've won $1,000,000! Click here to claim your prize now!"
    ]

    for i, email in enumerate(test_emails, 1):
        print(f"\nExample {i}: {email}")
        try:
            explanation = explainable_model.explain_prediction(email)
            explainable_model.visualize_explanation(explanation)

            print(f"Prediction: {explanation['prediction']} (Confidence: {explanation['confidence']:.4f})")

            print("\nTop LIME Features:")
            for feature, importance in explanation['top_features_lime'][:5]:
                print(f"  • {feature}: {importance:.4f}")

            print("\nTop SHAP Features:")
            for feature, importance in explanation['top_features_shap'][:5]:
                print(f"  • {feature}: {importance:.4f}")
        except Exception as e:
            print(f"Error explaining example {i}: {e}")
            print("Continuing with next example...")

    print("\n=== Generating Comprehensive Report ===")
    try:
        os.makedirs('reports', exist_ok=True)
        report_path = 'reports/phishing_detection_report.txt'
        with open(report_path, 'w') as f:
            f.write("=== Phishing Detection Model Report ===\n\n")
            f.write("1. Dataset Summary\n")
            f.write(f"   - Total emails: {len(all_data)}\n")
            f.write(f"   - Legitimate emails: {len(all_data[all_data['label'] == 0])}\n")
            f.write(f"   - Phishing emails: {len(all_data[all_data['label'] == 1])}\n")
            f.write(f"   - Dataset sources: {', '.join(all_data['source'].unique())}\n\n")
            f.write("2. Model Performance\n")
            f.write(f"   - Explainable Model Accuracy: {accuracy:.4f}\n")
            f.write(f"   - Explainable Model Precision: {precision:.4f}\n")
            f.write(f"   - Explainable Model Recall: {recall:.4f}\n")
            f.write(f"   - Explainable Model F1 Score: {f1:.4f}\n\n")
            f.write("3. Key Phishing Indicators\n")
            try:
                if hasattr(enhanced_model.named_steps['vectorizer'], 'get_feature_importances'):
                    top_features = enhanced_model.named_steps['vectorizer'].get_feature_importances()
                    top_features = sorted(top_features, key=lambda x: abs(x[1]), reverse=True)[:10]
                    for i, (feature, importance) in enumerate(top_features, 1):
                        mapped_feature = feature_mapper.get_mapped_name(feature)
                        f.write(f"   {i}. {mapped_feature}: {importance:.4f}\n")
            except Exception as e:
                f.write(f"   Error getting top features: {e}\n")
            f.write("\n4. Example Explanations\n")
            for i, email in enumerate(test_emails, 1):
                f.write(f"\n   Example {i}: {email}\n")
                try:
                    explanation = explainable_model.explain_prediction(email)
                    f.write(
                        f"   Prediction: {explanation['prediction']} (Confidence: {explanation['confidence']:.4f})\n")
                    f.write("   Top LIME Features:\n")
                    for feature, importance in explanation['top_features_lime'][:5]:
                        f.write(f"     • {feature}: {importance:.4f}\n")
                except Exception as e:
                    f.write(f"   Error explaining example: {e}\n")
        print(f"Report generated: {report_path}")
    except Exception as e:
        print(f"Error generating report: {e}")

    print("\nAnalysis complete. Check the 'visualizations' directory for detailed results.")


if __name__ == "__main__":
    main()