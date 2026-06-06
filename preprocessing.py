"""
QueryMate Chatbot - Text Preprocessing Utilities
"""
import re
import inflect
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer
from nltk.stem import WordNetLemmatizer, PorterStemmer

# Download required resources silently
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# Initialize tools
tokenizer = RegexpTokenizer(r'\w+')
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()
stemmer = PorterStemmer()
p = inflect.engine()


def normalize_tokens(tokens):
    """Normalize common short forms and abbreviations."""
    replacements = {
        'u': 'you', 'U': 'you',
        'ur': 'your', 'Ur': 'your',
        'hv': 'have',
        'n': 'and', 'nd': 'and',
        'bcoz': 'because', 'becoz': 'because', 'bcz': 'because',
        'thru': 'through',
        'd': 'the'
    }
    return [replacements.get(t, t) for t in tokens]


def preprocess_text(text):
    """
    Clean input text and return a processed string.
    Used for TF-IDF, Doc2Vec, GloVe, SBERT models.
    
    Steps:
    1. Tokenize
    2. Convert numbers to words
    3. Normalize short forms
    4. Lowercase and remove stopwords
    5. Lemmatize and stem
    """
    if not isinstance(text, str):
        text = str(text)

    # Tokenize
    tokens = tokenizer.tokenize(text)

    # Convert numbers to words
    expanded_tokens = []
    for t in tokens:
        if t.isnumeric():
            words = tokenizer.tokenize(p.number_to_words(t))
            expanded_tokens.extend(words)
        else:
            expanded_tokens.append(t)

    # Normalize abbreviations
    normalized = normalize_tokens(expanded_tokens)

    # Lowercase + stopword removal
    filtered = [w.lower() for w in normalized if w.lower() not in stop_words]

    # Lemmatize + stem
    cleaned = [stemmer.stem(lemmatizer.lemmatize(w)) for w in filtered]

    return ' '.join(cleaned)


def preprocess_tokens(text):
    """
    Clean input text and return a list of tokens.
    Used for Word2Vec, FastText models.
    """
    if not isinstance(text, str):
        text = str(text)

    tokens = tokenizer.tokenize(text)
    expanded_tokens = []
    for t in tokens:
        if t.isnumeric():
            words = tokenizer.tokenize(p.number_to_words(t))
            expanded_tokens.extend(words)
        else:
            expanded_tokens.append(t)

    normalized = normalize_tokens(expanded_tokens)
    filtered = [w.lower() for w in normalized if w.lower() not in stop_words]
    return [stemmer.stem(lemmatizer.lemmatize(w)) for w in filtered]


def preprocess_dataframe(df, column_name, token_output=False):
    """
    Apply preprocessing to a DataFrame column.
    
    Args:
        df: pandas DataFrame
        column_name: Name of the column to preprocess
        token_output: If True, return token lists; otherwise return strings
    
    Returns:
        DataFrame with preprocessed column
    """
    if token_output:
        df[column_name] = df[column_name].apply(preprocess_tokens)
    else:
        df[column_name] = df[column_name].apply(preprocess_text)
    return df