"""
QueryMate Chatbot - Main Application Entry Point
"""
import random
import pandas as pd

from config import (
    DATASET_PATH, 
    MODEL_NAME, 
    THRESHOLDS,
    GREETINGS, 
    GOODBYES, 
    FALLBACKS, 
    SMALL_TALK,
    USE_LLM_FALLBACK
)
from preprocessing import preprocess_text
from vectorizer import get_answer_from_model
from logger import log_chat
from llm import generate_answer


def chatbot_response(user_query: str) -> str:
    """
    Process user query and generate chatbot response.
    
    Args:
        user_query: Raw input from the user
    
    Returns:
        str: Chatbot's response
    """
    original_query = user_query.strip()
    
    # Preprocess the query
    cleaned_query = preprocess_text(original_query)
    text = cleaned_query.lower()
    
    # Check for small talk
    if text in SMALL_TALK:
        return SMALL_TALK[text]
    
    try:
        # Get answer from the model
        answer, score = get_answer_from_model(
            cleaned_query,
            data,
            model_name=MODEL_NAME
        )
        
        # Check if score meets threshold
        if score < THRESHOLDS.get(MODEL_NAME, 0.5):
            # Low confidence - try LLM if enabled
            if USE_LLM_FALLBACK:
                try:
                    print("🔄 Low confidence, using LLM for better answer...")
                    llm_prompt = f"Based on this context from an academic FAQ dataset, answer the question.\n\nQuestion: {original_query}\n\nMost similar FAQ answer (may not be exact): {answer}\n\nProvide a helpful response:"
                    bot_answer = generate_answer(llm_prompt)
                except Exception as llm_error:
                    print(f"⚠️ LLM failed: {llm_error}")
                    bot_answer = random.choice(FALLBACKS)
            else:
                bot_answer = random.choice(FALLBACKS)
        else:
            bot_answer = answer
        
        # Log the interaction
        log_chat(
            user_query=original_query,
            cleaned_query=cleaned_query,
            model_used=MODEL_NAME,
            similarity_score=round(score, 3),
            bot_answer=bot_answer
        )
        
        return bot_answer
    
    except Exception as e:
        # Log error and return fallback
        log_chat(
            user_query=original_query,
            cleaned_query=cleaned_query,
            model_used=MODEL_NAME,
            similarity_score=0.0,
            bot_answer="ERROR"
        )
        return random.choice(FALLBACKS)


def main():
    """Main chat loop for the console interface."""
    print("\n🤖 Welcome to QueryMate - Academic Chatbot!")
    print(random.choice(GREETINGS))
    print("\n(Type 'exit' to quit)\n")
    
    while True:
        user_input = input("You: ").strip()
        
        if user_input.lower() in ["exit", "quit", "bye"]:
            print(random.choice(GOODBYES))
            break
        
        response = chatbot_response(user_input)
        print("QueryMate:", response, "\n")


# Load dataset
print("Loading dataset...")
data = pd.read_csv(DATASET_PATH, encoding="latin1")

if not {"Question", "Answer"}.issubset(data.columns):
    raise ValueError("Dataset must contain 'Question' and 'Answer' columns")

print(f"Dataset loaded with {len(data)} entries.")


if __name__ == "__main__":
    main()