"""
Main CLI Entry Point for LLMWare Chatbot

This script provides a command-line interface to run and test the chatbot
without the web interface. Useful for testing and development.
"""

import argparse
import os
import sys
from pathlib import Path

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from rag_chatbot import RAGChatbot
from ai_agents import MultiModalAgent
from document_manager import DocumentManager
from config import config

def print_banner():
    """Print application banner"""
    print("=" * 60)
    print("🤖 LLMWare Intelligent Chatbot - CLI Mode")
    print("=" * 60)
    print("Features:")
    print("• RAG-based document Q&A")
    print("• Function calling and information extraction")
    print("• SQL data analysis")
    print("• Fact checking and source verification")
    print("• Local AI models - no API keys required")
    print("=" * 60)

def interactive_mode():
    """Run chatbot in interactive CLI mode"""
    print_banner()
    print("\nInitializing chatbot...")
    
    try:
        # Initialize chatbot
        chatbot = RAGChatbot()
        print("✅ Chatbot initialized successfully!")
        
        # Check library status
        library_info = chatbot.get_library_info()
        library_stats = library_info.get("library", {})
        
        if library_stats.get("total_documents", 0) == 0:
            print("\n⚠️  No documents found in library.")
            print("You can upload documents using the web interface or add them manually.")
            
            # Offer to load sample documents
            response = input("\nWould you like to load sample documents? (y/n): ")
            if response.lower() == 'y':
                print("Loading sample documents...")
                sample_path = chatbot.doc_manager.get_sample_documents()
                if sample_path:
                    contracts_path = os.path.join(sample_path, "Agreements")
                    if os.path.exists(contracts_path):
                        result = chatbot.doc_manager.add_documents_to_library(contracts_path)
                        if result.get("status") == "success":
                            print("✅ Sample documents loaded!")
                            
                            # Install embeddings
                            print("Installing embeddings...")
                            embedding_result = chatbot.embedding_manager.install_embeddings()
                            if embedding_result.get("status") == "success":
                                print("✅ Embeddings installed!")
                            else:
                                print(f"❌ Embedding installation failed: {embedding_result.get('error')}")
                        else:
                            print(f"❌ Failed to load documents: {result.get('error')}")
        else:
            print(f"📚 Library contains {library_stats.get('total_documents', 0)} documents")
        
        print("\n" + "=" * 60)
        print("You can now ask questions! Type 'quit' to exit.")
        print("Commands:")
        print("  /help - Show help")
        print("  /info - Show library information")
        print("  /clear - Clear conversation history")
        print("  /quit - Exit")
        print("=" * 60)
        
        # Main chat loop
        while True:
            try:
                question = input("\n🤔 Your question: ").strip()
                
                if not question:
                    continue
                
                # Handle commands
                if question.lower() in ['/quit', 'quit', 'exit']:
                    print("👋 Goodbye!")
                    break
                elif question.lower() == '/help':
                    show_help()
                    continue
                elif question.lower() == '/info':
                    show_library_info(chatbot)
                    continue
                elif question.lower() == '/clear':
                    chatbot.clear_conversation_history()
                    print("🗑️ Conversation history cleared!")
                    continue
                
                # Process question
                print("\n🤖 Thinking...")
                response_data = chatbot.chat(question, use_rag=True)
                
                # Display response
                print(f"\n💬 **Answer:**")
                print(response_data.get("response", "No response generated"))
                
                # Show sources if available
                sources = response_data.get("sources", [])
                if sources:
                    print(f"\n📚 **Sources:** ({len(sources)} documents)")
                    for i, source in enumerate(sources[:3], 1):
                        file_name = source.get("file_name", "Unknown")
                        page_num = source.get("page_number", "N/A")
                        print(f"  {i}. {file_name} (Page {page_num})")
                
                # Show processing time
                if response_data.get("processing_time"):
                    print(f"\n⏱️ Processing time: {response_data['processing_time']}")
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {str(e)}")
                
    except Exception as e:
        print(f"❌ Failed to initialize chatbot: {str(e)}")
        print("Please check your installation and try again.")

def show_help():
    """Show help information"""
    print("\n" + "=" * 50)
    print("📖 HELP - LLMWare Chatbot")
    print("=" * 50)
    print("This chatbot uses Retrieval-Augmented Generation (RAG)")
    print("to answer questions based on your documents.")
    print()
    print("💡 Tips for better results:")
    print("• Ask specific questions about your documents")
    print("• Include context in your questions")
    print("• Use natural language")
    print()
    print("🔍 Example questions:")
    print("• What is the main topic of this document?")
    print("• What are the key terms in the contract?")
    print("• Who are the parties involved?")
    print("• What is the deadline mentioned?")
    print("• Summarize the main points")
    print()
    print("🏷️ Available commands:")
    print("• /help - Show this help")
    print("• /info - Show library information")
    print("• /clear - Clear conversation history")
    print("• /quit - Exit the application")
    print("=" * 50)

def show_library_info(chatbot):
    """Show detailed library information"""
    print("\n" + "=" * 50)
    print("📚 LIBRARY INFORMATION")
    print("=" * 50)
    
    try:
        info = chatbot.get_library_info()
        
        # Library stats
        library_stats = info.get("library", {})
        if not library_stats.get("error"):
            print(f"📄 Documents: {library_stats.get('total_documents', 0)}")
            print(f"📝 Text blocks: {library_stats.get('total_blocks', 0)}")
            print(f"📑 Pages: {library_stats.get('total_pages', 0)}")
            print(f"📅 Created: {library_stats.get('created_date', 'Unknown')}")
        else:
            print("❌ Library information not available")
        
        # Embedding status
        embedding_status = info.get("embeddings", {})
        if embedding_status.get("has_embeddings"):
            print("✅ Embeddings: Ready for semantic search")
        else:
            print("⚠️ Embeddings: Not installed (text search only)")
        
        # Model info
        model_info = info.get("model", {})
        print(f"🤖 Model: {model_info.get('name', 'Unknown')} ({model_info.get('status', 'Unknown')})")
        
        # Vector DB info
        vector_info = info.get("vector_db", {})
        print(f"🔍 Vector DB: {vector_info.get('vector_db', 'Unknown')}")
        
    except Exception as e:
        print(f"❌ Error getting library info: {str(e)}")
    
    print("=" * 50)

def test_mode():
    """Run chatbot in test mode with predefined questions"""
    print_banner()
    print("\n🧪 Running in test mode...")
    
    try:
        chatbot = RAGChatbot()
        
        # Test questions
        test_questions = [
            "What is this document about?",
            "Who are the main parties mentioned?",
            "Are there any important dates or deadlines?",
            "What are the key financial terms?",
            "Summarize the main points"
        ]
        
        print(f"\nRunning {len(test_questions)} test questions...\n")
        
        for i, question in enumerate(test_questions, 1):
            print(f"Test {i}/{len(test_questions)}: {question}")
            
            response_data = chatbot.chat(question, use_rag=True)
            response = response_data.get("response", "No response")
            
            print(f"Response: {response[:200]}{'...' if len(response) > 200 else ''}")
            print(f"Sources: {len(response_data.get('sources', []))}")
            print(f"Time: {response_data.get('processing_time', 'Unknown')}")
            print("-" * 50)
        
        print("✅ Test completed!")
        
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")

def main():
    """Main CLI function"""
    parser = argparse.ArgumentParser(description="LLMWare Intelligent Chatbot CLI")
    parser.add_argument("--mode", choices=["interactive", "test"], default="interactive",
                       help="Run mode (default: interactive)")
    parser.add_argument("--web", action="store_true", help="Launch web interface")
    parser.add_argument("--health", action="store_true", help="Run health check and exit")
    
    args = parser.parse_args()
    
    if args.health:
        run_health_check()
    elif args.web:
        print("🌐 Launching web interface...")
        os.system("streamlit run chatbot_ui.py")
    elif args.mode == "test":
        test_mode()
    else:
        interactive_mode()

def run_health_check():
    """Run basic health checks to validate installation."""
    print("🩺 Running health check...")
    issues = []
    # Check llmware import
    try:
        import llmware  # noqa: F401
        print("✅ llmware import OK")
    except Exception as e:
        issues.append(f"llmware import failed: {e}")
    # Initialize chatbot (lazy load so should be lightweight)
    try:
        bot = RAGChatbot()
        info = bot.get_library_info()
        print("✅ Chatbot initialized")
        if info.get("library", {}).get("total_documents", 0) == 0:
            print("ℹ️  No documents yet - upload via UI or CLI workflow")
    except Exception as e:
        issues.append(f"Chatbot init failed: {e}")
    # Test semantic search fallback (should not raise)
    try:
        _ = bot.embedding_manager.semantic_search("health check test", result_count=1)
        print("✅ Embedding search path reachable (fallback ready)")
    except Exception as e:
        issues.append(f"Semantic search failed: {e}")
    if issues:
        print("❌ Health check completed with issues:")
        for i in issues:
            print(f" - {i}")
        sys.exit(1)
    else:
        print("🎉 All core systems healthy")
        sys.exit(0)

if __name__ == "__main__":
    main()