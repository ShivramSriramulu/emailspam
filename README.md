# Email Spam Detector

A machine learning-based email spam detection system that classifies text messages as spam or ham using Natural Language Processing and Naive Bayes classification.

## Features

- **Text Classification**: Binary classification of email messages as spam or ham
- **NLP Processing**: Automated text preprocessing and feature extraction using CountVectorizer
- **Streamlit Web Interface**: User-friendly web application for real-time spam detection
- **Model Persistence**: Pre-trained model and vectorizer for immediate inference
- **Docker Support**: Containerized deployment for easy scaling and distribution
- **Comprehensive Evaluation**: Detailed classification reports with precision, recall, and F1-score metrics

## Tech Stack

- **Python 3.8+**
- **scikit-learn**: Machine learning framework for classification and text processing
- **pandas**: Data manipulation and analysis
- **streamlit**: Web application framework for the user interface
- **joblib**: Model serialization and persistence
- **numpy**: Numerical computing

## Repository Structure

```
email_spam/
├── app.py                 # Streamlit web application
├── train_model.py         # Model training script
├── requirements.txt       # Python dependencies
├── data/
│   └── spam.csv          # Training dataset
├── models/
│   └── spam_detector_model.pkl  # Trained model
├── vectors/
│   └── vectorizer.pickle # Text vectorizer
├── packages/
│   ├── data_processor.py # Data preprocessing utilities
│   └── model_trainer.py  # Model training functions
├── docker/
│   └── Dockerfile        # Container configuration
├── images/
│   └── message-image.jpeg # UI assets
└── notebooks/
    └── Streamlit App With Docker.ipynb  # Development notebook
```

## Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/ShivramSriramulu/emailspam.git
   cd emailspam
   ```

2. **Create virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Quickstart

### Training the Model
```bash
# Using the main entry point
python main.py --mode train

# Or using the helper script
./scripts/train.sh
```

### Evaluating the Model
```bash
# Using the main entry point
python main.py --mode eval

# Or using the helper script
./scripts/eval.sh
```

### Running Inference
```bash
python main.py --mode infer --text "Your message here"
```

### Running the Web Application
```bash
streamlit run app.py
```

The application will be available at `http://localhost:8501`

## Data

The project uses the SMS Spam Collection Dataset containing:
- **Format**: CSV with columns `v1` (label: ham/spam) and `v2` (message text)
- **Encoding**: Latin-1
- **Size**: ~5,500 messages
- **Distribution**: Mixed spam and ham messages

Place your dataset at `./data/spam.csv` or modify the path in `train_model.py`.

## Training & Evaluation

### Training Command
```bash
python main.py --mode train
```

The training script:
1. Loads and preprocesses the SMS dataset
2. Creates train-test split (67% train, 33% test)
3. Extracts text features using CountVectorizer
4. Trains a Multinomial Naive Bayes classifier
5. Evaluates performance and saves the model

### Evaluation Command
```bash
python main.py --mode eval
```

The evaluation script:
1. Loads the trained model and vectorizer
2. Prepares test data using the same preprocessing
3. Computes accuracy and classification metrics
4. Displays detailed performance report

### Evaluation Metrics
The model provides:
- **Classification Report**: Precision, recall, F1-score for each class
- **Accuracy**: Overall classification accuracy
- **Confusion Matrix**: Detailed performance breakdown

## Results

The trained model achieves:
- **Accuracy**: [To be updated with actual metrics]
- **Precision (Spam)**: [To be updated with actual metrics]
- **Recall (Spam)**: [To be updated with actual metrics]
- **F1-Score (Spam)**: [To be updated with actual metrics]

## Inference

### Web Interface
1. Open the Streamlit app: `streamlit run app.py`
2. Enter your message in the text input
3. Click "Predict" to get classification result

### Programmatic Usage
```python
import joblib

# Load model and vectorizer
model = joblib.load('./models/spam_detector_model.pkl')
vectorizer = joblib.load('./vectors/vectorizer.pickle')

# Predict
text = "Your message here"
prediction = model.predict(vectorizer.transform([text]))
result = "Spam" if prediction[0] == 1 else "Ham"
```

## Model Card

### Intended Use
This model is designed for educational and research purposes in spam detection. It can classify SMS messages as spam or legitimate (ham).

### Limitations
- **Language**: Trained on English SMS messages
- **Domain**: SMS-specific, may not generalize to email spam
- **Bias**: Performance depends on training data distribution
- **Context**: Lacks contextual understanding of modern spam patterns

### Performance Considerations
- **Speed**: Fast inference suitable for real-time applications
- **Memory**: Lightweight model with minimal resource requirements
- **Scalability**: Can handle large volumes of messages efficiently

## Roadmap

- [ ] **Enhanced Preprocessing**: Implement advanced text cleaning and normalization
- [ ] **Feature Engineering**: Add TF-IDF and word embeddings
- [ ] **Model Improvements**: Experiment with deep learning approaches (LSTM, BERT)
- [ ] **Cross-validation**: Implement k-fold cross-validation for robust evaluation
- [ ] **Hyperparameter Tuning**: Add grid search for optimal parameters
- [ ] **API Development**: Create RESTful API for integration
- [ ] **Real-time Learning**: Implement online learning capabilities
- [ ] **Multi-language Support**: Extend to support multiple languages
- [ ] **Performance Monitoring**: Add model drift detection and monitoring
- [ ] **Documentation**: Expand API documentation and usage examples
## Overview
- Added basic project overview section.
## Features
- Detects spam emails using machine learning.
- Lightweight and fast.
## Quickstart
```bash
python main.py --input sample_email.txt
```
