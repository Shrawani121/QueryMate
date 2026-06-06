"""
QueryMate Chatbot - Configuration Settings
"""
import os

# Project paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(PROJECT_ROOT, "dataset", "college_chatbot_dataset.csv")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models", "embeddings")
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")

# Model configuration
MODEL_NAME = "sbert"  # Options: tfidf, word2vec, fasttext, doc2vec, glove, sbert

# LLM fallback - set to True to use Google Gemini when similarity is low
USE_LLM_FALLBACK = True

# Similarity thresholds for each model
THRESHOLDS = {
    "tfidf": 0.15,
    "word2vec": 0.60,
    "fasttext": 0.60,
    "doc2vec": 0.65,
    "glove": 0.55,
    "sbert": 0.50
}

# Chatbot personality
GREETINGS = [
    "Hello! 👋 How can I assist you today?",
    "Hi there! 😊 What would you like to know?",
    "Hey! I'm QueryMate 🤖. Ask me anything about your academics!"
]

GOODBYES = [
    "Goodbye! Take care 😊",
    "See you again! 👋",
    "Bye! Have a productive day 🌟"
]

FALLBACKS = [
    "Hmm… I'm not fully sure about that yet 🤔",
    "Sorry, I don't have information on that.",
    "Could you please rephrase your question?"
]

SMALL_TALK = {
    "hi": "Hello! 👋 How can I assist you today?",
    "hello": "Hello! 👋 How can I assist you today?",
    "hey": "Hey! I'm QueryMate 🤖. Ask me anything about your academics!",
    "who are you": "I am QueryMate 🤖, your academic assistant chatbot!",
    "how are you": "I'm always learning! 😊 What about you?",
    "thank you": "You're welcome! ✨",
    "thanks": "Glad I could help! 🙌"
}