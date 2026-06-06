"""
QueryMate Chatbot - Vectorizer for Multiple Embedding Models
Supports: TF-IDF, Word2Vec, FastText, Doc2Vec, GloVe, SBERT
"""
import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from gensim.models import Word2Vec, FastText
from gensim.models.doc2vec import Doc2Vec
from sentence_transformers import SentenceTransformer

from config import MODELS_DIR
from preprocessing import preprocess_text, preprocess_tokens


class TFIDFHandler:
    """TF-IDF vectorizer handler."""
    
    def __init__(self, dataset):
        self.questions = dataset["Question"].apply(preprocess_text)
        self.vectorizer = TfidfVectorizer()
        self.matrix = self.vectorizer.fit_transform(self.questions)

    def encode(self, text):
        return self.vectorizer.transform([preprocess_text(text)])

    def similarity(self, query_vec):
        sims = cosine_similarity(query_vec, self.matrix).flatten()
        idx = int(np.argmax(sims))
        return idx, float(sims[idx])


class Word2VecHandler:
    """Word2Vec embedding handler."""
    
    def __init__(self):
        model_path = os.path.join(MODELS_DIR, "word2vec", "word2vec.model")
        self.model = Word2Vec.load(model_path)
        self.dim = self.model.vector_size

    def encode(self, text):
        tokens = preprocess_tokens(text)
        vectors = [self.model.wv[t] for t in tokens if t in self.model.wv]
        return np.mean(vectors, axis=0) if vectors else np.zeros(self.dim)

    def similarity(self, vec, matrix):
        sims = cosine_similarity([vec], matrix)[0]
        idx = int(np.argmax(sims))
        return idx, float(sims[idx])


class FastTextHandler:
    """FastText embedding handler."""
    
    def __init__(self):
        model_path = os.path.join(MODELS_DIR, "fasttext", "fasttext.model")
        self.model = FastText.load(model_path)
        self.dim = self.model.vector_size

    def encode(self, text):
        tokens = preprocess_tokens(text)
        vectors = [self.model.wv[t] for t in tokens if t in self.model.wv]
        return np.mean(vectors, axis=0) if vectors else np.zeros(self.dim)

    def similarity(self, vec, matrix):
        sims = cosine_similarity([vec], matrix)[0]
        idx = int(np.argmax(sims))
        return idx, float(sims[idx])


class Doc2VecHandler:
    """Doc2Vec embedding handler."""
    
    def __init__(self):
        model_path = os.path.join(MODELS_DIR, "doc2vec", "doc2vec.model")
        self.model = Doc2Vec.load(model_path)
        self.dim = self.model.vector_size

    def encode(self, text):
        tokens = preprocess_tokens(text)
        return self.model.infer_vector(tokens) if tokens else np.zeros(self.dim)

    def similarity(self, vec, matrix):
        sims = cosine_similarity([vec], matrix)[0]
        idx = int(np.argmax(sims))
        return idx, float(sims[idx])


class GloVeHandler:
    """GloVe embedding handler."""
    
    def __init__(self):
        glove_path = os.path.join(MODELS_DIR, "glove", "glove_model.txt")
        self.embeddings = self._load_glove(glove_path)
        self.dim = len(next(iter(self.embeddings.values())))

    def _load_glove(self, path):
        glove = {}
        with open(path, "r", encoding="utf8") as f:
            for line in f:
                parts = line.split()
                glove[parts[0]] = np.asarray(parts[1:], dtype=float)
        return glove

    def encode(self, text):
        tokens = preprocess_tokens(text)
        vectors = [self.embeddings[t] for t in tokens if t in self.embeddings]
        return np.mean(vectors, axis=0) if vectors else np.zeros(self.dim)

    def similarity(self, vec, matrix):
        sims = cosine_similarity([vec], matrix)[0]
        idx = int(np.argmax(sims))
        return idx, float(sims[idx])


class SBERTHandler:
    """SBERT embedding handler (PRIMARY MODEL)."""
    
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, text):
        return self.model.encode(text, normalize_embeddings=True)

    def similarity(self, vec, matrix):
        sims = cosine_similarity([vec], matrix)[0]
        idx = int(np.argmax(sims))
        return idx, float(sims[idx])


class VectorizerController:
    """Controller for managing different embedding models."""
    
    def __init__(self, dataset, model_name="sbert"):
        self.dataset = dataset
        self.model_name = model_name.lower()
        self.model = self._load_model()
        self.dataset_vectors = self._compute_dataset_vectors()

    def _load_model(self):
        """Load the appropriate model based on model_name."""
        models = {
            "tfidf": lambda: TFIDFHandler(self.dataset),
            "word2vec": Word2VecHandler,
            "fasttext": FastTextHandler,
            "doc2vec": Doc2VecHandler,
            "glove": GloVeHandler,
            "sbert": SBERTHandler
        }
        
        if self.model_name not in models:
            raise ValueError(f"Invalid model name: {self.model_name}")
        
        # TFIDF needs dataset, others don't
        if self.model_name == "tfidf":
            return models["tfidf"]()
        return models[self.model_name]()

    def _compute_dataset_vectors(self):
        """Compute vectors for all questions in the dataset."""
        return np.vstack(
            [self.model.encode(q) for q in self.dataset["Question"]]
        )

    def get_best_answer(self, query):
        """Get the best matching answer for a query."""
        if self.model_name == "tfidf":
            idx, score = self.model.similarity(self.model.encode(query))
        else:
            q_vec = self.model.encode(query)
            idx, score = self.model.similarity(q_vec, self.dataset_vectors)
        
        return self.dataset.iloc[idx]["Answer"], score


def get_answer_from_model(query, dataset, model_name="sbert"):
    """
    Public API to get answer from the model.
    
    Args:
        query: User's question
        dataset: pandas DataFrame with Question and Answer columns
        model_name: Name of the embedding model to use
    
    Returns:
        tuple: (answer_text, similarity_score)
    """
    controller = VectorizerController(dataset, model_name)
    return controller.get_best_answer(query)