"""
QueryMate Chatbot - Embedding Model Training Script
Train Word2Vec, FastText, Doc2Vec, and GloVe models from the dataset
"""
import os
import numpy as np
import pandas as pd
from gensim.models import Word2Vec, FastText, Doc2Vec
from gensim.models.doc2vec import TaggedDocument
from preprocessing import preprocess_text, preprocess_tokens
from config import DATASET_PATH, MODELS_DIR


def train_word2vec(tokens_list, dim=100):
    """Train and save a Word2Vec model."""
    print("Training Word2Vec model...")
    model = Word2Vec(
        sentences=tokens_list,
        vector_size=dim,
        window=5,
        min_count=1,
        workers=4,
        sg=1  # Skip-gram
    )
    
    save_path = os.path.join(MODELS_DIR, "word2vec", "word2vec.model")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.save(save_path)
    print(f"Word2Vec model saved to: {save_path}")
    return model


def train_fasttext(tokens_list, dim=100):
    """Train and save a FastText model."""
    print("Training FastText model...")
    model = FastText(
        sentences=tokens_list,
        vector_size=dim,
        window=5,
        min_count=1,
        workers=4,
        sg=1  # Skip-gram
    )
    
    save_path = os.path.join(MODELS_DIR, "fasttext", "fasttext.model")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.save(save_path)
    print(f"FastText model saved to: {save_path}")
    return model


def train_doc2vec(dataset, dim=100):
    """Train and save a Doc2Vec model."""
    print("Training Doc2Vec model...")
    
    # Prepare tagged documents
    tagged_documents = [
        TaggedDocument(
            words=preprocess_tokens(str(question)),
            tags=[str(i)]
        )
        for i, question in enumerate(dataset["Question"])
    ]
    
    model = Doc2Vec(
        documents=tagged_documents,
        vector_size=dim,
        window=5,
        min_count=1,
        workers=4,
        epochs=40,
        dm=1  # Distributed Memory
    )
    
    save_path = os.path.join(MODELS_DIR, "doc2vec", "doc2vec.model")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.save(save_path)
    print(f"Doc2Vec model saved to: {save_path}")
    return model


def train_glove(dataset, dim=100):
    """
    Train and save a GloVe-like model.
    Note: This is a simplified GloVe implementation using Gensim.
    For official GloVe, use the Stanford GloVe implementation.
    """
    print("Training GloVe model (simplified version)...")
    
    # Tokenize all questions
    tokens_list = [preprocess_tokens(str(q)) for q in dataset["Question"]]
    
    # Use FastText as a proxy for GloVe (similar word embeddings)
    # This is a simplified approach; official GloVe requires co-occurrence matrix
    model = FastText(
        sentences=tokens_list,
        vector_size=dim,
        window=5,
        min_count=1,
        workers=4,
        sg=0  # CBOW (more similar to GloVe)
    )
    
    # Save as GloVe format (text file)
    save_path = os.path.join(MODELS_DIR, "glove", "glove_model.txt")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    with open(save_path, "w", encoding="utf-8") as f:
        for word in model.wv.index_to_key:
            vector = model.wv[word]
            f.write(f"{word} {' '.join(map(str, vector))}\n")
    
    print(f"GloVe model saved to: {save_path}")
    return model


def main():
    """Main training pipeline."""
    print("=" * 60)
    print("QueryMate Embedding Model Trainer")
    print("=" * 60)
    
    # Load dataset
    print(f"\nLoading dataset from: {DATASET_PATH}")
    dataset = pd.read_csv(DATASET_PATH, encoding="latin1")
    print(f"Dataset loaded: {len(dataset)} entries")
    
    # Prepare tokens for Word2Vec and FastText
    print("\nPreprocessing data...")
    tokens_list = [preprocess_tokens(str(q)) for q in dataset["Question"]]
    
    # Train models
    print("\n" + "=" * 60)
    print("Training Models")
    print("=" * 60)
    
    # Word2Vec
    try:
        train_word2vec(tokens_list)
    except Exception as e:
        print(f"Error training Word2Vec: {e}")
    
    # FastText
    try:
        train_fasttext(tokens_list)
    except Exception as e:
        print(f"Error training FastText: {e}")
    
    # Doc2Vec
    try:
        train_doc2vec(dataset)
    except Exception as e:
        print(f"Error training Doc2Vec: {e}")
    
    # GloVe
    try:
        train_glove(dataset)
    except Exception as e:
        print(f"Error training GloVe: {e}")
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"\nModels saved to: {MODELS_DIR}")
    print("\nNote: SBERT model is downloaded automatically and doesn't need training.")


if __name__ == "__main__":
    main()