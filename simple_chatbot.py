"""
Simplified Streamlit Chatbot - Basic Version
This version avoids problematic imports and provides a basic chat interface
"""

import streamlit as st
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="🤖 Simple Chatbot",
    page_icon="🤖",
    layout="wide"
)

def init_session_state():
    """Initialize session state"""
    if "messages" not in st.session_state:
        st.session_state.messages = []

def main():
    """Main application"""
    init_session_state()
    
    st.title("🤖 Simple Chatbot Interface")
    st.write("This is a basic chatbot interface. The full features are being loaded...")
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Type your message here..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Add bot response
        with st.chat_message("assistant"):
            response = f"I received your message: '{prompt}'. The full chatbot functionality is being loaded. Please wait for the main application to start."
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
    
    # Status info
    st.sidebar.title("Status")
    st.sidebar.info("✅ Basic interface loaded")
    st.sidebar.warning("⚠️ Full chatbot features loading...")
    st.sidebar.write("To access the full chatbot:")
    st.sidebar.write("1. Install missing dependencies")
    st.sidebar.write("2. Fix numpy compatibility issues") 
    st.sidebar.write("3. Restart the application")

if __name__ == "__main__":
    main()