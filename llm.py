"""
QueryMate Chatbot - LLM Integration (Google Gemini)
Uses the official google-generativeai library
"""
import os
from dotenv import load_dotenv

try:
    import google.generativeai as genai
except ImportError:
    raise ImportError("Please install google-generativeai: pip install google-generativeai")

# Load environment variables
load_dotenv()

# Configure Gemini
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# Initialize the model
model = genai.GenerativeModel('gemini-2.0-flash')


def generate_answer(text: str) -> str:
    """
    Generate an answer using Google Gemini AI.
    
    Args:
        text: The prompt/question to generate an answer for
    
    Returns:
        str: Generated response from Gemini
    """
    response = model.generate_content(text)
    return response.text
