"""
Streamlit Web Interface for LLMWare Chatbot

A comprehensive web interface that provides:
- Document upload and processing
- Interactive chat with RAG capabilities
- SQL data analysis
- Function calling and AI agents
- Real-time configuration
"""

# Fix Windows socket issues before any other imports
try:
    from windows_socket_fix import fix_windows_socket
    fix_windows_socket()
except:
    pass

# Suppress numpy warnings before any imports
import warnings
warnings.filterwarnings('ignore')
import os
os.environ['PYTHONWARNINGS'] = 'ignore'

# Suppress numpy errors that cause crashes on Python 3.13
try:
    import numpy as np
    np.seterr(all='ignore')
except:
    pass

import streamlit as st
import tempfile
import os
import time
import json
from pathlib import Path

# Import our custom modules
from rag_chatbot import RAGChatbot
from ai_agents import MultiModalAgent, SQLAgent
from document_manager import validate_file_type, estimate_processing_time
from config import config, get_available_models, update_config

# Page configuration
st.set_page_config(
    page_title="🤖 LLMWare Intelligent Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .chat-message {
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        background-color: #f8f9fa;
    }
    .source-info {
        background-color: #e3f2fd;
        padding: 0.5rem;
        border-radius: 0.3rem;
        margin-top: 0.5rem;
        font-size: 0.9rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
def init_session_state():
    """Initialize Streamlit session state variables"""
    if "chatbot" not in st.session_state:
        st.session_state.chatbot = None
    if "multi_agent" not in st.session_state:
        st.session_state.multi_agent = None
    if "sql_agent" not in st.session_state:
        st.session_state.sql_agent = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "library_initialized" not in st.session_state:
        st.session_state.library_initialized = False
    if "current_mode" not in st.session_state:
        st.session_state.current_mode = "RAG Chat"

@st.cache_resource
def load_chatbot():
    """Load the RAG chatbot (cached for performance)"""
    try:
        chatbot = RAGChatbot()
        return chatbot
    except Exception as e:
        st.error(f"Failed to load chatbot: {str(e)}")
        return None

@st.cache_resource
def load_agents():
    """Load AI agents (cached for performance)"""
    try:
        multi_agent = MultiModalAgent()
        sql_agent = SQLAgent()
        return multi_agent, sql_agent
    except Exception as e:
        st.error(f"Failed to load agents: {str(e)}")
        return None, None

def display_sidebar():
    """Display sidebar with configuration and controls"""
    with st.sidebar:
        st.title("🔧 Configuration")
        
        # Mode selection
        mode = st.selectbox(
            "Select Mode",
            ["RAG Chat", "SQL Analysis", "Function Calling", "Multi-Modal"],
            index=["RAG Chat", "SQL Analysis", "Function Calling", "Multi-Modal"].index(st.session_state.current_mode)
        )
        st.session_state.current_mode = mode
        
        st.divider()
        
        # Model configuration
        st.subheader("🤖 Model Settings")
        
        available_models = get_available_models()
        
        # RAG model selection
        rag_model = st.selectbox(
            "RAG Model",
            available_models.get("rag_models", [config.PRIMARY_RAG_MODEL]),
            index=0
        )
        
        if rag_model != config.PRIMARY_RAG_MODEL:
            update_config(primary_rag_model=rag_model)
        
        # Search type
        search_type = st.selectbox(
            "Search Type",
            ["semantic", "hybrid", "text"],
            index=0
        )
        
        # Advanced settings
        with st.expander("⚙️ Advanced Settings"):
            temperature = st.slider("Temperature", 0.0, 1.0, config.TEMPERATURE, 0.1)
            max_results = st.slider("Max Results", 5, 50, config.RETRIEVAL_COUNT, 5)
            top_k = st.slider("Top K Sources", 1, 10, config.TOP_K_RESULTS, 1)
            
            if st.button("Apply Settings"):
                update_config(
                    temperature=temperature,
                    retrieval_count=max_results,
                    top_k_results=top_k
                )
                st.success("Settings updated!")
        
        st.divider()
        
        # File upload section
        st.subheader("📁 Upload Documents")
        
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=config.SUPPORTED_FORMATS,
            help=f"Supported formats: {', '.join(config.SUPPORTED_FORMATS)}"
        )
        
        if uploaded_file:
            file_valid, file_type = validate_file_type(uploaded_file.name)
            
            if file_valid:
                file_size_mb = uploaded_file.size / (1024 * 1024)
                est_time = estimate_processing_time(file_size_mb, file_type)
                
                st.info(f"📄 File: {uploaded_file.name}")
                st.info(f"📊 Size: {file_size_mb:.1f} MB")
                st.info(f"⏱️ Est. time: {est_time}")
                
                if st.button("Process Document"):
                    process_uploaded_document(uploaded_file, file_type)
            else:
                st.error(f"❌ {file_type}")
        
        # CSV upload for SQL mode
        if mode == "SQL Analysis":
            st.subheader("📊 Upload Data")
            csv_file = st.file_uploader(
                "Upload CSV for SQL Analysis",
                type=["csv"],
                key="csv_upload"
            )
            
            if csv_file:
                table_name = st.text_input("Table Name", value="data_table")
                if st.button("Load to Database"):
                    load_csv_data(csv_file, table_name)
        
        st.divider()
        
        # Library information
        display_library_info()
        
        # Controls
        st.subheader("🔄 Controls")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🗑️ Clear Chat"):
                st.session_state.messages = []
                st.rerun()
        
        with col2:
            if st.button("📋 Export"):
                export_conversation()

def process_uploaded_document(uploaded_file, file_type):
    """Process uploaded document"""
    if not st.session_state.chatbot:
        st.error("Chatbot not initialized")
        return
    
    with st.spinner(f"Processing {uploaded_file.name}..."):
        try:
            result = st.session_state.chatbot.upload_and_process_document(uploaded_file, file_type)
            
            if result.get("status") == "success":
                st.success(f"✅ Document processed successfully!")
                
                if result.get("embeddings_installed"):
                    st.info(f"🔗 Embeddings created in {result.get('embedding_time', 'unknown time')}")
                
                st.session_state.library_initialized = True
            else:
                st.error(f"❌ Processing failed: {result.get('error', 'Unknown error')}")
                
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")

def load_csv_data(csv_file, table_name):
    """Load CSV data for SQL analysis"""
    if not st.session_state.sql_agent:
        st.error("SQL agent not initialized")
        return
    
    with st.spinner(f"Loading {csv_file.name} to database..."):
        try:
            result = st.session_state.sql_agent.load_csv_to_db(csv_file, table_name)
            
            if result.get("status") == "success":
                st.success(f"✅ CSV loaded as table '{table_name}'")
                st.info(f"📊 {result.get('row_count', 0)} rows, {result.get('column_count', 0)} columns")
            else:
                st.error(f"❌ Loading failed: {result.get('error', 'Unknown error')}")
                
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")

def display_library_info():
    """Display library statistics"""
    if st.session_state.chatbot:
        try:
            info = st.session_state.chatbot.get_library_info()
            
            st.subheader("📚 Library Info")
            
            library_stats = info.get("library", {})
            if not library_stats.get("error"):
                st.metric("Documents", library_stats.get("total_documents", 0))
                st.metric("Text Blocks", library_stats.get("total_blocks", 0))
                st.metric("Pages", library_stats.get("total_pages", 0))
            
            # Embedding status
            embedding_status = info.get("embeddings", {})
            if embedding_status.get("has_embeddings"):
                st.success("✅ Embeddings Ready")
            else:
                st.warning("⚠️ No Embeddings")
                
        except Exception as e:
            st.error(f"Error getting library info: {str(e)}")

def export_conversation():
    """Export conversation history"""
    if st.session_state.chatbot:
        try:
            export_data = st.session_state.chatbot.export_conversation()
            
            # Create download button
            json_str = json.dumps(export_data, indent=2)
            st.download_button(
                label="💾 Download Conversation",
                data=json_str,
                file_name=f"chatbot_conversation_{int(time.time())}.json",
                mime="application/json"
            )
            
        except Exception as e:
            st.error(f"Export failed: {str(e)}")

def display_chat_interface():
    """Main chat interface"""
    st.markdown('<div class="main-header">🤖 LLMWare Intelligent Chatbot</div>', unsafe_allow_html=True)
    
    # Display mode-specific information
    mode_info = {
        "RAG Chat": "💬 Ask questions about your uploaded documents",
        "SQL Analysis": "📊 Query your data using natural language",
        "Function Calling": "🔧 Extract specific information and analyze content",
        "Multi-Modal": "🎯 Combined document and data analysis"
    }
    
    st.info(f"**Current Mode:** {st.session_state.current_mode} - {mode_info[st.session_state.current_mode]}")
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Display sources if available
            if "sources" in message and message["sources"]:
                with st.expander("📚 Sources"):
                    for i, source in enumerate(message["sources"], 1):
                        st.markdown(f"**{i}. {source.get('file_name', 'Unknown')}** (Page {source.get('page_number', 'N/A')})")
                        st.markdown(f"*Preview:* {source.get('text_preview', '')}")

def handle_user_input():
    """Handle user input and generate responses"""
    if prompt := st.chat_input("Ask me anything..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate and display assistant response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response_data = generate_response(prompt)
                
                if response_data:
                    st.markdown(response_data["response"])
                    
                    # Add assistant message to chat history
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": response_data["response"],
                        "sources": response_data.get("sources", [])
                    })
                    
                    # Display additional information
                    if response_data.get("processing_time"):
                        st.caption(f"⏱️ Processing time: {response_data['processing_time']}")
                    
                    # Display sources
                    if response_data.get("sources"):
                        with st.expander("📚 Sources Used"):
                            for i, source in enumerate(response_data["sources"], 1):
                                st.markdown(f"**{i}. {source.get('file_name', 'Unknown')}** (Page {source.get('page_number', 'N/A')})")
                                st.markdown(f"*Preview:* {source.get('text_preview', '')}")
                else:
                    error_msg = "❌ Failed to generate response. Please try again."
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})

def generate_response(prompt: str) -> dict:
    """Generate response based on current mode"""
    try:
        mode = st.session_state.current_mode
        
        if mode == "RAG Chat":
            if st.session_state.chatbot:
                return st.session_state.chatbot.chat(
                    prompt, 
                    use_rag=True,
                    search_type="semantic"
                )
            else:
                return {"response": "❌ Chatbot not initialized", "sources": []}
        
        elif mode == "SQL Analysis":
            if st.session_state.sql_agent:
                tables = st.session_state.sql_agent.list_tables()
                if tables:
                    # Use the first available table
                    table_name = tables[0]
                    result = st.session_state.sql_agent.query_with_natural_language(
                        prompt, table_name, show_sql=True
                    )
                    
                    if result.get("status") == "success":
                        response = f"**SQL Query Result:**\n\n"
                        if result.get("sql_query"):
                            response += f"*Generated SQL:* `{result['sql_query']}`\n\n"
                        
                        query_result = result.get("result", [])
                        if query_result:
                            response += f"**Results:** ({len(query_result)} rows)\n\n"
                            # Display first few results
                            for i, row in enumerate(query_result[:5]):
                                response += f"{i+1}. {dict(row)}\n"
                            if len(query_result) > 5:
                                response += f"... and {len(query_result) - 5} more rows"
                        else:
                            response += "No results found."
                        
                        return {"response": response, "sources": []}
                    else:
                        return {"response": f"❌ SQL Error: {result.get('error', 'Unknown error')}", "sources": []}
                else:
                    return {"response": "❌ No data tables loaded. Please upload a CSV file first.", "sources": []}
            else:
                return {"response": "❌ SQL agent not initialized", "sources": []}
        
        elif mode == "Function Calling":
            if st.session_state.multi_agent:
                # For now, just use the function agent for extraction
                if st.session_state.chatbot and st.session_state.chatbot.doc_manager.library:
                    # Get some recent text from the library to analyze
                    search_results = st.session_state.chatbot.doc_manager.search_library(prompt)
                    if search_results:
                        text_to_analyze = search_results[0].get("text", "")
                        
                        # Perform comprehensive analysis
                        analysis = st.session_state.multi_agent.analyze_document_comprehensively(text_to_analyze)
                        
                        if analysis.get("status") == "success":
                            comp_analysis = analysis["comprehensive_analysis"]
                            
                            response = "**📊 Function Calling Analysis:**\n\n"
                            
                            # Summary
                            if "summary" in comp_analysis:
                                summary = comp_analysis["summary"]
                                if summary.get("status") == "success":
                                    response += f"**Summary:** {summary['summary']}\n\n"
                            
                            # Extractions
                            if "extractions" in comp_analysis:
                                extractions = comp_analysis["extractions"]
                                if extractions.get("status") == "success":
                                    response += "**Key Information:**\n"
                                    for key, value in extractions.get("extractions", {}).items():
                                        response += f"- {key.replace('_', ' ').title()}: {value}\n"
                                    response += "\n"
                            
                            # Tags
                            if "tags" in comp_analysis:
                                tags = comp_analysis["tags"]
                                if tags.get("status") == "success":
                                    response += f"**Tags:** {tags['tags']}\n\n"
                            
                            return {"response": response, "sources": []}
                        else:
                            return {"response": f"❌ Analysis failed: {analysis.get('error')}", "sources": []}
                    else:
                        return {"response": "❌ No documents found to analyze. Please upload documents first.", "sources": []}
                else:
                    return {"response": "❌ No documents available for function calling", "sources": []}
            else:
                return {"response": "❌ Multi-agent not initialized", "sources": []}
        
        elif mode == "Multi-Modal":
            # Combine RAG and other capabilities
            if st.session_state.chatbot:
                # First try RAG
                rag_response = st.session_state.chatbot.chat(prompt, use_rag=True)
                
                response = f"**🎯 Multi-Modal Analysis:**\n\n"
                response += f"**Document Analysis:** {rag_response['response']}\n\n"
                
                # Add SQL analysis if data is available
                if st.session_state.sql_agent:
                    tables = st.session_state.sql_agent.list_tables()
                    if tables:
                        sql_result = st.session_state.sql_agent.query_with_natural_language(prompt, tables[0])
                        if sql_result.get("status") == "success":
                            response += f"**Data Analysis:** Found {len(sql_result.get('result', []))} relevant data records.\n"
                
                return {"response": response, "sources": rag_response.get("sources", [])}
            else:
                return {"response": "❌ Chatbot not initialized", "sources": []}
        
        else:
            return {"response": "❌ Unknown mode selected", "sources": []}
            
    except Exception as e:
        return {"response": f"❌ Error generating response: {str(e)}", "sources": []}

def main():
    """Main application function"""
    init_session_state()
    
    # Load components
    if st.session_state.chatbot is None:
        with st.spinner("🤖 Initializing chatbot..."):
            st.session_state.chatbot = load_chatbot()
    
    if st.session_state.multi_agent is None or st.session_state.sql_agent is None:
        with st.spinner("🔧 Loading AI agents..."):
            st.session_state.multi_agent, st.session_state.sql_agent = load_agents()
    
    # Display sidebar
    display_sidebar()
    
    # Main chat interface
    display_chat_interface()
    
    # Handle user input
    handle_user_input()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        🤖 Powered by <strong>LLMWare</strong> • Built with <strong>Streamlit</strong> • 
        Running locally for your privacy and security
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()