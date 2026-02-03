"""
Streamlit Conversational Chat Interface for Incident RAG Chatbot

Interactive chat UI with conversation memory and intelligent filtering.
"""

import streamlit as st
from rag_chatbot import RAGChatbot
import traceback


# Page configuration
st.set_page_config(
    page_title="Incident Knowledge Base Assistant",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed"
)


def initialize_chatbot():
    """Initialize RAG chatbot in session state"""
    
    if "chatbot" not in st.session_state:
        try:
            with st.spinner("🔄 Loading incident knowledge base..."):
                st.session_state.chatbot = RAGChatbot()
            st.session_state.initialized = True
        except FileNotFoundError as e:
            st.error("❌ ChromaDB index not found!")
            st.error(str(e))
            st.info("""
            **Setup Required:**
            1. Generate synthetic data: `python data_generator.py --count 50000`
            2. Build ChromaDB index: `python embedder.py`
            3. Restart this app
            """)
            st.session_state.initialized = False
        except Exception as e:
            st.error(f"❌ Error initializing chatbot: {e}")
            st.error(traceback.format_exc())
            st.session_state.initialized = False


def initialize_session_state():
    """Initialize session state variables"""
    
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if "initialized" not in st.session_state:
        st.session_state.initialized = False


def display_welcome_message():
    """Display welcome message on first load"""
    
    if len(st.session_state.messages) == 0:
        welcome_text = """👋 **Hello!**

I can help you find and analyze incident data from our knowledge base.

**What I can do:**
- 🔍 Search through incident history intelligently
- 🎯 Automatically filter by priority (P1-P4), category, and service
- 💡 Provide resolution recommendations based on past incidents
- 🔄 Maintain conversation context for follow-up questions

**Example queries:**
- "Show me critical database incidents"
- "How were login timeout issues resolved?"
- "What are common network problems in the payment gateway?"
- "Tell me about P1 authentication failures"

**Try asking me anything about incidents!**"""
        
        with st.chat_message("assistant"):
            st.markdown(welcome_text)


def display_chat_history():
    """Display chat message history"""
    
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Display applied filters if available
            if message["role"] == "assistant" and "filters" in message:
                if message["filters"]:
                    filter_text = ", ".join([f"{k}={v}" for k, v in message["filters"].items()])
                    st.info(f"🔍 Applied filters: {filter_text}")
            
            # Display retrieved incidents if available
            if message["role"] == "assistant" and "incidents" in message:
                if message["incidents"]:
                    with st.expander("📋 Retrieved Incidents"):
                        st.write(", ".join(message["incidents"][:10]))


def process_user_query(prompt):
    """Process user query and display response"""
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Add user message to history
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })
    
    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("🤔 Thinking..."):
            try:
                # Call RAG chatbot
                response = st.session_state.chatbot.chat(prompt)
                
                # Display answer
                st.markdown(response["answer"])
                
                # Display applied filters
                if response["applied_filters"]:
                    filter_text = ", ".join([
                        f"{k}={v}" for k, v in response["applied_filters"].items()
                    ])
                    st.info(f"🔍 Applied filters: {filter_text}")
                
                # Display retrieved incidents
                if response["retrieved_incidents"]:
                    with st.expander("📋 Retrieved Incidents"):
                        st.write(", ".join(response["retrieved_incidents"]))
                
                # Add assistant message to history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response["answer"],
                    "filters": response["applied_filters"],
                    "incidents": response["retrieved_incidents"]
                })
                
            except Exception as e:
                error_msg = f"❌ Error processing query: {str(e)}"
                st.error(error_msg)
                st.error(traceback.format_exc())
                
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg
                })


def main():
    """Main Streamlit application"""
    
    # Initialize session state
    initialize_session_state()
    
    # Initialize chatbot
    initialize_chatbot()
    
    # Header
    st.title("🎯 Incident Knowledge Base Assistant")
    st.caption("Powered by Ollama + ChromaDB + LangChain")
    
    # Check if initialized
    if not st.session_state.initialized:
        st.stop()
    
    # Sidebar with controls
    with st.sidebar:
        st.header("💬 Chat Controls")
        
        if st.button("🗑️ Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.chatbot.clear_history()
            st.rerun()
        
        st.divider()
        
        st.header("📊 Statistics")
        st.metric("Total Messages", len(st.session_state.messages))
        st.metric("Exchanges", len(st.session_state.messages) // 2)
        
        st.divider()
        
        st.header("ℹ️ About")
        st.markdown("""
        **Models:**
        - Embeddings: gte-large
        - LLM: llama3.2:3b
        
        **Features:**
        - Intelligent filter detection
        - Conversation memory (10 msgs)
        - Semantic search
        - Metadata filtering

        """)
    
    # Display welcome message (only on first load)
    display_welcome_message()
    
    # Display chat history
    display_chat_history()
    
    # Chat input
    if prompt := st.chat_input("Ask about incidents..."):
        process_user_query(prompt)


if __name__ == "__main__":
    main()
