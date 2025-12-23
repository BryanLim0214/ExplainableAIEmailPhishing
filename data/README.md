# Dataset Files

Due to file size limitations on GitHub, the large dataset files are not included in this repository.

## Required Datasets

The following datasets are used for training the phishing detection model:

1. **CEAS_08.csv** - CEAS 2008 Phishing Email Dataset
2. **Enron.csv** - Enron Email Corpus
3. **Ling.csv** - Ling Spam Dataset
4. **Nazario.csv** - Nazario Phishing Corpus
5. **Nigerian_Fraud.csv** - Nigerian Fraud Email Dataset
6. **SpamAssasin.csv** - SpamAssassin Public Corpus
7. **phishing_email.csv** - General Phishing Email Dataset
8. **enron_spam_data.csv** - Enron Spam Dataset
9. **enron_data_fraud_labeled.csv** - Enron Fraud Labeled Dataset (717 MB)
10. **spam_assassin.csv** - SpamAssassin Dataset

## Where to Get the Datasets

Most of these datasets are publicly available from:

- **Enron Email Dataset**: https://www.cs.cmu.edu/~enron/
- **SpamAssassin Public Corpus**: https://spamassassin.apache.org/old/publiccorpus/
- **Nigerian Fraud Emails**: Various research repositories
- **CEAS Datasets**: Conference on Email and Anti-Spam archives

## Alternative: Use Pre-trained Models

If you don't want to retrain the model, you can download a pre-trained model file:

1. Run the application without datasets
2. Use the existing model files (*.pkl) if available
3. Or download a pre-trained model from the releases page

## Dataset Format

All CSV files should have at minimum:
- A text/body column containing the email text
- A label column indicating phishing (1) or legitimate (0)

The training script (`main.py`) will attempt to auto-detect column names.
