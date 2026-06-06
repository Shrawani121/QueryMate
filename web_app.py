"""
QueryMate Chatbot - Streamlit Web Interface
"""
import streamlit as st
import pandas as pd
import random

from config import (
    DATASET_PATH,
    MODEL_NAME,
    THRESHOLDS,
    GREETINGS,
    FALLBACKS,
    SMALL_TALK,
    USE_LLM_FALLBACK
)
from preprocessing import preprocess_text
from vectorizer import get_answer_from_model
from logger import log_chat
from llm import generate_answer


# Page configuration
st.set_page_config(
    page_title="QueryMate - Academic Chatbot",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .stChatInputContainer {
        padding-bottom: 2rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .user-message {
        background-color: #e3f2fd;
    }
    .bot-message {
        background-color: #f5f5f5;
    }
    .stTitle {
        color: #1976d2;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_started" not in st.session_state:
    st.session_state.chat_started = False


@st.cache_resource
def load_data():
    """Load and cache the dataset."""
    data = pd.read_csv(DATASET_PATH, encoding="latin1")
    if not {"Question", "Answer"}.issubset(data.columns):
        raise ValueError("Dataset must contain 'Question' and 'Answer' columns")
    return data


def chatbot_response(user_query: str, data: pd.DataFrame) -> str:
    """
    Process user query and generate chatbot response.
    
    Returns:
        tuple: (response_text, model_used, confidence_score)
    """
    original_query = user_query.strip()
    cleaned_query = preprocess_text(original_query)
    text = cleaned_query.lower()
    
    # Check for small talk
    if text in SMALL_TALK:
        return SMALL_TALK[text], "small_talk", 1.0
    
    # Check for exit commands
    if text in ["exit", "quit", "bye", "goodbye"]:
        return random.choice(GOODBYES), "farewell", 1.0
    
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
                    llm_prompt = f"Based on this context from an academic FAQ dataset, answer the question.\n\nQuestion: {original_query}\n\nMost similar FAQ answer (may not be exact): {answer}\n\nProvide a helpful response:"
                    bot_answer = generate_answer(llm_prompt)
                    model_used = "gemini"
                except Exception:
                    bot_answer = random.choice(FALLBACKS)
                    model_used = "fallback"
            else:
                bot_answer = random.choice(FALLBACKS)
                model_used = "fallback"
        else:
            bot_answer = answer
            model_used = MODEL_NAME
        
        # Log the interaction
        log_chat(
            user_query=original_query,
            cleaned_query=cleaned_query,
            model_used=model_used,
            similarity_score=round(score, 3),
            bot_answer=bot_answer
        )
        
        return bot_answer, model_used, round(score, 3)
    
    except Exception as e:
        # Log error and return fallback
        log_chat(
            user_query=original_query,
            cleaned_query=cleaned_query,
            model_used="error",
            similarity_score=0.0,
            bot_answer="ERROR"
        )
        return random.choice(FALLBACKS), "error", 0.0


def main():
    """Main Streamlit application."""
    
    # Header
    st.title("🤖 QueryMate")
    st.markdown("### Your Academic Assistant Chatbot")
    st.markdown("---")
    
    # Sidebar with info
    with st.sidebar:
        st.header("About")
        st.markdown("""
        QueryMate is an AI-powered chatbot that helps answer common academic queries.
        
        **Features:**
        - Instant responses to academic questions
        - Multiple embedding models (SBERT, TF-IDF, etc.)
        - LLM fallback for complex queries
        - Chat history logging
        
        **Current Model:** {model}
        
        **LLM Fallback:** {llm_status}
        """.format(
            model=MODEL_NAME.upper(),
            llm_status="✅ Enabled" if USE_LLM_FALLBACK else "❌ Disabled"
        ))
        
        st.markdown("---")
        
        if st.button("🗑️ Clear Chat History"):
            st.session_state.messages = []
            st.session_state.chat_started = False
            st.rerun()
        
        st.markdown("---")
        st.markdown("Made with ❤️ by Shrawani Gulkari")
    
    # Load dataset
    with st.spinner("Loading knowledge base..."):
        data = load_data()
    
    # Welcome message
    if not st.session_state.chat_started:
        st.session_state.chat_started = True
        st.session_state.messages.append({
            "role": "assistant",
            "content": random.choice(GREETINGS),
            "metadata": "Welcome message"
        })
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("metadata") and message["role"] == "assistant":
                st.caption(f"📊 {message['metadata']}")
    
    # Chat input
    if user_input := st.chat_input("Ask me anything about academics..."):
        # Display user message
        with st.chat_message("user"):
            st.markdown(user_input)
        st.session_state.messages.append({
            "role": "user",
            "content": user_input
        })
        
        # Generate and display bot response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response, model_used, confidence = chatbot_response(user_input, data)
                st.markdown(response)
                
                # Show metadata
                if model_used == "small_talk":
                    st.caption("💬 Small talk response")
                elif model_used == "farewell":
                    st.caption("👋 Farewell message")
                elif model_used == "gemini":
                    st.caption(f"🤖 Generated by Google Gemini AI")
                elif model_used == "fallback":
                    st.caption("😅 I'm still learning about that topic")
                else:
                    st.caption(f"📈 Model: {model_used.upper()} | Confidence: {confidence:.1%}")
        
        st.session_state.messages.append({
            "role": "assistant",
            "content": response,
            "metadata": f"Model: {model_used.upper()} | Confidence: {confidence:.1%}" if model_used not in ["small_talk", "farewell", "fallback"] else None
        })
        
        # Auto-scroll to bottom
        st.rerun()


if __name__ == "__main__":
    main()