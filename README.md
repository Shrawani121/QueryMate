# QueryMate – Academic Query Chatbot

## Overview

QueryMate is an NLP-based chatbot designed to answer common academic queries from students. The system uses text preprocessing, embedding models, and semantic similarity matching to provide relevant responses.

## Problem Statement

Students frequently need information regarding academics, certificates, examinations, admissions, and departmental processes. Traditional communication methods can lead to delays and repetitive workload for staff.

QueryMate automates responses to common queries and provides instant access to information.

## Features

- Academic query resolution
- NLP-based intent recognition
- Semantic similarity matching
- Interactive console interface
- Multiple embedding model comparison
- LLM integration (Google Gemini)
- Chat history logging

## Tech Stack

- Python
- NLTK
- Scikit-Learn
- Gensim
- Pandas
- Sentence Transformers (SBERT)
- Google Gemini AI

## Embedding Models Supported

- **TF-IDF** - Term frequency-inverse document frequency
- **Word2Vec** - Word embeddings
- **FastText** - Extended word embeddings with subword information
- **Doc2Vec** - Document-level embeddings
- **GloVe** - Global vectors for word representation
- **SBERT** - Sentence-BERT (Primary model - recommended)

## Project Structure

```
QueryMate_Chatbot/
├── app.py                 # Console chatbot interface
├── web_app.py             # Streamlit web interface
├── config.py              # Configuration settings
├── preprocessing.py       # Text preprocessing utilities
├── vectorizer.py          # Embedding model implementations
├── logger.py              # Chat logging utility
├── llm.py                 # Google Gemini LLM integration
├── train_models.py        # Script to train embedding models
├── .env                   # Environment variables (API keys)
├── requirements.txt       # Python dependencies
├── README.md              # This file
├── dataset/               # Data files
│   └── college_chatbot_dataset.csv
└── logs/                  # Log files (auto-generated)
    └── chat_history.csv
```

## Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd QueryMate_Chatbot
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment**
   - Windows: `venv\Scripts\activate`
   - macOS/Linux: `source venv/bin/activate`

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Set up environment variables**
   ```bash
   # Edit .env and add your Google Gemini API key
   # GEMINI_API_KEY=your_api_key_here
   ```
   
   To get a Gemini API key:
   1. Go to [Google AI Studio](https://makersuite.google.com/app/apikey)
   2. Sign in with your Google account
   3. Create a new API key
   4. Copy it to your `.env` file

6. **(Optional) Disable LLM fallback**
   
   If you don't have a Gemini API key, set `USE_LLM_FALLBACK = False` in `config.py`:
   ```python
   USE_LLM_FALLBACK = False
   ```

## Usage

### Running the Chatbot

**Console Interface:**
```bash
python app.py
```

**Web Interface (Streamlit):**
```bash
streamlit run web_app.py
```

The web interface will automatically open in your default browser at `http://localhost:8501`

### Changing the Embedding Model

Edit `config.py` and change the `MODEL_NAME` variable:

```python
MODEL_NAME = "sbert"  # Options: tfidf, word2vec, fasttext, doc2vec, glove, sbert
```

### Adjusting Similarity Thresholds

Edit `config.py` to modify the `THRESHOLDS` dictionary:

```python
THRESHOLDS = {
    "tfidf": 0.15,
    "word2vec": 0.60,
    "fasttext": 0.60,
    "doc2vec": 0.65,
    "glove": 0.55,
    "sbert": 0.50
}
```

## Workflow

1. User enters a query
2. Query is preprocessed (tokenization, stemming, lemmatization, stopword removal)
3. Feature extraction using the selected embedding model
4. Similarity calculation with dataset questions
5. Best matching response is identified
6. Response is displayed to the user
7. Interaction is logged for analysis

## Dataset Format

The dataset should be a CSV file with at least two columns:
- **Question**: The user's question
- **Answer**: The corresponding answer

## Configuration

Key configuration options in `config.py`:

| Setting | Description | Default |
|---------|-------------|---------|
| `MODEL_NAME` | Embedding model to use | `"sbert"` |
| `THRESHOLDS` | Minimum similarity scores per model | See config.py |
| `DATASET_PATH` | Path to the dataset CSV | `dataset/college_chatbot_dataset.csv` |
| `MODELS_DIR` | Directory for saved models | `models/embeddings` |
| `LOGS_DIR` | Directory for log files | `logs` |

## Future Improvements

- [ ] LLM Integration (RAG Pipeline)
- [ ] Voice-based Interaction
- [ ] Department-specific Knowledge Base
- [ ] Web Interface (Streamlit/Flask)
- [ ] Multi-language Support
- [ ] Analytics Dashboard

## Troubleshooting

### NLTK Data Download Issues
If you encounter NLTK download errors, run this in Python:
```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt')
```

### Model Loading Errors
Ensure pre-trained models are placed in the correct directory:
```
models/embeddings/
├── word2vec/
│   └── word2vec.model
├── fasttext/
│   └── fasttext.model
├── doc2vec/
│   └── doc2vec.model
└── glove/
    └── glove_model.txt
```

## Author

Shrawani Gulkari

## License

This project is for educational purposes.