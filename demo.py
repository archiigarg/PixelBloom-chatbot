"""
Demo script to showcase LLMWare chatbot capabilities

This script provides a comprehensive demonstration of all chatbot features
including document processing, RAG, function calling, and SQL analysis.
"""

import os
import tempfile
import pandas as pd
from pathlib import Path

from rag_chatbot import RAGChatbot
from ai_agents import MultiModalAgent, SQLAgent
from advanced_features import ResponseEnhancer, ConversationAnalyzer

def print_section(title):
    """Print a formatted section header"""
    print("\n" + "=" * 60)
    print(f"🚀 {title}")
    print("=" * 60)

def demo_basic_rag():
    """Demonstrate basic RAG functionality"""
    print_section("Basic RAG Demonstration")
    
    try:
        # Initialize chatbot
        print("Initializing chatbot...")
        chatbot = RAGChatbot()
        
        # Load sample documents
        print("Loading sample documents...")
        sample_path = chatbot.doc_manager.get_sample_documents()
        
        if sample_path:
            contracts_path = os.path.join(sample_path, "Agreements")
            if os.path.exists(contracts_path):
                result = chatbot.doc_manager.add_documents_to_library(contracts_path)
                print(f"✅ Loaded {result.get('result', {}).get('docs_added', 0)} documents")
                
                # Install embeddings
                print("Installing embeddings...")
                embedding_result = chatbot.embedding_manager.install_embeddings()
                print(f"✅ Embeddings installed in {embedding_result.get('processing_time', 'unknown time')}")
                
                # Demo questions
                demo_questions = [
                    "What is the executive's annual salary?",
                    "Who are the parties in these agreements?",
                    "What are the main terms and conditions?",
                    "Are there any termination clauses?"
                ]
                
                print("\nAsking demo questions...")
                for question in demo_questions:
                    print(f"\n❓ Question: {question}")
                    response_data = chatbot.chat(question, use_rag=True)
                    print(f"💬 Answer: {response_data.get('response', 'No response')[:200]}...")
                    print(f"📚 Sources: {len(response_data.get('sources', []))}")
                
                return chatbot
            
    except Exception as e:
        print(f"❌ Demo failed: {str(e)}")
        return None

def demo_function_calling():
    """Demonstrate function calling capabilities"""
    print_section("Function Calling Demonstration")
    
    try:
        # Initialize multi-modal agent
        print("Loading function calling models...")
        multi_agent = MultiModalAgent()
        
        # Sample text for analysis
        sample_text = """
        Apple Inc. reported quarterly revenue of $89.5 billion for Q1 2024, representing a 2% increase 
        year-over-year. The company's iPhone revenue was $69.7 billion, while Services revenue reached 
        $23.1 billion. CEO Tim Cook highlighted strong performance in emerging markets and continued 
        growth in the Services segment. The report was released on February 1, 2024, and exceeded 
        analyst expectations. Apple's board also declared a dividend of $0.24 per share.
        """
        
        print("Performing comprehensive document analysis...")
        
        # Extract information
        print("\n🔍 Extracting key information...")
        extraction_keys = ["revenue", "CEO", "date", "company name", "financial metrics"]
        extraction_result = multi_agent.function_agent.extract_information(sample_text, extraction_keys)
        
        if extraction_result.get("status") == "success":
            for key, value in extraction_result["extractions"].items():
                print(f"• {key.replace('_', ' ').title()}: {value}")
        
        # Generate summary
        print("\n📝 Generating summary...")
        summary_result = multi_agent.function_agent.summarize_text(sample_text)
        if summary_result.get("status") == "success":
            print(f"Summary: {summary_result['summary']}")
            print(f"Compression: {summary_result['compression_ratio']}")
        
        # Generate tags
        print("\n🏷️ Generating content tags...")
        tags_result = multi_agent.function_agent.generate_tags(sample_text)
        if tags_result.get("status") == "success":
            print(f"Tags: {tags_result['tags']}")
        
        # Boolean questions
        print("\n❓ Answering boolean questions...")
        boolean_questions = [
            "Does this contain financial information?",
            "Is Apple mentioned in this text?",
            "Are there any growth metrics mentioned?"
        ]
        
        for question in boolean_questions:
            result = multi_agent.function_agent.answer_boolean_question(sample_text, question)
            if result.get("status") == "success":
                print(f"• {question} → {result['answer']}")
        
    except Exception as e:
        print(f"❌ Function calling demo failed: {str(e)}")

def demo_sql_analysis():
    """Demonstrate SQL analysis capabilities"""
    print_section("SQL Analysis Demonstration")
    
    try:
        # Initialize SQL agent
        print("Loading SQL analysis tools...")
        sql_agent = SQLAgent()
        
        # Create sample CSV data
        sample_data = {
            "customer_id": [1, 2, 3, 4, 5],
            "customer_name": ["Alice Corp", "Beta LLC", "Gamma Inc", "Delta Co", "Echo Systems"],
            "annual_revenue": [150000, 250000, 180000, 320000, 95000],
            "industry": ["Technology", "Finance", "Healthcare", "Manufacturing", "Technology"],
            "contract_date": ["2023-01-15", "2023-03-22", "2023-02-08", "2023-04-12", "2023-05-30"]
        }
        
        df = pd.DataFrame(sample_data)
        
        # Save to temporary CSV
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as tmp_file:
            df.to_csv(tmp_file.name, index=False)
            csv_path = tmp_file.name
        
        # Load CSV to database
        print("Loading sample customer data...")
        # Simulate uploaded file
        class MockFile:
            def __init__(self, path):
                self.name = "customers.csv"
                self._path = path
            def read(self):
                with open(self._path, 'rb') as f:
                    return f.read()
        
        mock_file = MockFile(csv_path)
        load_result = sql_agent.load_csv_to_db(mock_file, "customers")
        
        if load_result.get("status") == "success":
            print(f"✅ Loaded {load_result['row_count']} customer records")
            
            # Demo SQL queries
            demo_queries = [
                "Which customer has the highest annual revenue?",
                "How many customers are in the technology industry?",
                "What is the average annual revenue?",
                "List all customers with revenue over 200000",
                "Which industry has the most customers?"
            ]
            
            print("\nRunning natural language queries...")
            for query in demo_queries:
                print(f"\n❓ Query: {query}")
                result = sql_agent.query_with_natural_language(query, "customers", show_sql=True)
                
                if result.get("status") == "success":
                    print(f"🔍 SQL: {result.get('sql_query', 'Hidden')}")
                    query_result = result.get("result", [])
                    if query_result:
                        print(f"📊 Results: {len(query_result)} rows")
                        # Show first result
                        if len(query_result) > 0:
                            print(f"First result: {dict(query_result[0])}")
                    else:
                        print("📊 No results found")
                else:
                    print(f"❌ Query failed: {result.get('error')}")
        
        # Cleanup
        os.unlink(csv_path)
        
    except Exception as e:
        print(f"❌ SQL demo failed: {str(e)}")

def demo_advanced_features(chatbot):
    """Demonstrate advanced features like fact checking"""
    print_section("Advanced Features Demonstration")
    
    try:
        if not chatbot:
            print("❌ Chatbot not available for advanced features demo")
            return
        
        # Initialize response enhancer
        print("Loading advanced analysis tools...")
        enhancer = ResponseEnhancer()
        
        # Get a response to enhance
        print("Generating sample response for enhancement...")
        response_data = chatbot.chat(
            "What is the executive's base salary and what company is this for?", 
            use_rag=True
        )
        
        if response_data and response_data.get("sources"):
            print("\n🔍 Enhancing response with fact checking and source verification...")
            
            enhanced_response = enhancer.enhance_response(
                response_data,
                include_fact_check=True,
                include_source_verification=True,
                format_style="detailed"
            )
            
            print("✅ Enhanced response generated!")
            
            # Show fact checking results
            fact_check = enhanced_response.get("fact_check", {})
            if fact_check.get("status") == "success":
                confidence = fact_check.get("confidence_score", 0)
                print(f"📊 Fact Check Confidence: {confidence:.2f}")
                print(f"📝 Claims Verified: {fact_check.get('total_claims_checked', 0)}")
            
            # Show source verification
            source_verification = enhanced_response.get("source_verification", {})
            if source_verification.get("status") == "success":
                quality = source_verification.get("overall_quality", 0)
                recommendation = source_verification.get("recommendation", "")
                print(f"📚 Source Quality: {quality:.2f}")
                print(f"💡 Recommendation: {recommendation}")
            
            # Show formatted response
            formatted = enhanced_response.get("formatted_response", "")
            if formatted:
                print(f"\n📝 Enhanced Response Preview:")
                print(formatted[:300] + "..." if len(formatted) > 300 else formatted)
        
        # Demo conversation analysis
        print("\n🔍 Analyzing conversation patterns...")
        analyzer = ConversationAnalyzer()
        
        # Get conversation history
        history = chatbot.get_conversation_history()
        if history:
            analysis = analyzer.analyze_conversation_history(history)
            if analysis.get("status") == "success":
                analysis_data = analysis["analysis"]
                print(f"💬 Total exchanges: {analysis_data['total_exchanges']}")
                print(f"🏷️ Topics discussed: {', '.join(analysis_data['topics_discussed'])}")
                print(f"📊 Question types: {analysis_data['question_types']}")
        else:
            print("⚠️ No conversation history available for analysis")
        
    except Exception as e:
        print(f"❌ Advanced features demo failed: {str(e)}")

def main():
    """Run complete demonstration"""
    print("🚀 LLMWare Chatbot Complete Demonstration")
    print("This demo will showcase all major features of the chatbot")
    
    input("\nPress Enter to start the demonstration...")
    
    # Run all demos
    chatbot = demo_basic_rag()
    demo_function_calling()
    demo_sql_analysis()
    demo_advanced_features(chatbot)
    
    print_section("Demonstration Complete")
    print("✅ All features demonstrated successfully!")
    print("\nNext steps:")
    print("• Run 'python main.py' for interactive CLI mode")
    print("• Run 'streamlit run chatbot_ui.py' for web interface")
    print("• Upload your own documents and data for analysis")
    print("\nThank you for trying LLMWare Intelligent Chatbot! 🤖")

if __name__ == "__main__":
    main()