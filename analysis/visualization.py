import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


class VisualizationGenerator:
    def __init__(self, feature_mapper):
        self.feature_mapper = feature_mapper

    def plot_feature_importance(self, feature_importances, title):
        """Plot feature importance visualization"""
        try:
            # Convert feature importances to sorted list of tuples
            if isinstance(feature_importances, dict):
                # If it's already a dictionary
                importance_items = [(k, v) for k, v in feature_importances.items()]
            else:
                # If it's a list of tuples or other format, convert to dict first
                importance_items = feature_importances

            # Sort by importance value
            importance_items = sorted(importance_items, key=lambda x: abs(x[1]), reverse=True)

            # Take top 20 features
            top_features = importance_items[:20]

            # Separate features and values
            features = [self.feature_mapper.get_mapped_name(item[0]) for item in top_features]
            values = [item[1] for item in top_features]

            # Create figure
            plt.figure(figsize=(12, 6))

            # Create horizontal bar plot
            bars = plt.barh(range(len(features)), values)

            # Add value labels on the bars
            for i, bar in enumerate(bars):
                width = bar.get_width()
                plt.text(width, bar.get_y() + bar.get_height() / 2,
                         f'{width:.3f}',
                         ha='left', va='center', fontsize=8)

            # Customize plot
            plt.yticks(range(len(features)), features)
            plt.xlabel('Importance Score')
            plt.title(f'Top 20 Important Features - {title}')

            # Adjust layout to prevent label cutoff
            plt.tight_layout()

            # Save plot
            plt.savefig(f'visualizations/feature_importance_{title.replace(" ", "_")}.png',
                        bbox_inches='tight', dpi=300)
            plt.close()

        except Exception as e:
            print(f"Warning: Could not generate feature importance plot for {title}: {str(e)}")

    def plot_error_analysis(self, error_analysis, dataset_name):
        """Plot error analysis visualization"""
        try:
            # Extract confusion matrix values
            cm = error_analysis['confusion_matrix']
            cm_values = np.array([
                [cm['true_negatives'], cm['false_positives']],
                [cm['false_negatives'], cm['true_positives']]
            ])

            # Create figure
            plt.figure(figsize=(8, 6))

            # Create heatmap
            sns.heatmap(cm_values, annot=True, fmt='d', cmap='Blues',
                        xticklabels=['Negative', 'Positive'],
                        yticklabels=['Negative', 'Positive'])

            plt.title(f'Confusion Matrix - {dataset_name}')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')

            # Save plot
            plt.savefig(f'visualizations/confusion_matrix_{dataset_name}.png',
                        bbox_inches='tight', dpi=300)
            plt.close()

        except Exception as e:
            print(f"Warning: Could not generate error analysis plot for {dataset_name}: {str(e)}")

    def plot_dataset_distribution(self, data, title):
        """Plot dataset distribution visualization"""
        try:
            # Calculate class distribution
            class_dist = data['label'].value_counts()

            # Create figure
            plt.figure(figsize=(8, 6))

            # Create bar plot
            plt.bar(['Legitimate', 'Phishing'],
                    [class_dist.get(0, 0), class_dist.get(1, 0)])

            # Add value labels on bars
            for i, v in enumerate([class_dist.get(0, 0), class_dist.get(1, 0)]):
                plt.text(i, v, str(v), ha='center', va='bottom')

            plt.title(f'Class Distribution - {title}')
            plt.ylabel('Number of Samples')

            # Save plot
            plt.savefig(f'visualizations/class_distribution_{title.replace(" ", "_")}.png',
                        bbox_inches='tight', dpi=300)
            plt.close()

        except Exception as e:
            print(f"Warning: Could not generate distribution plot for {title}: {str(e)}")