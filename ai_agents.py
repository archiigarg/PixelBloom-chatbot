"""
Advanced AI Agent Module

Implements function calling, SQL querying, and specialized AI capabilities
using llmware's SLIM models and agent framework.
"""

import os
import pandas as pd
from typing import List, Dict, Any, Optional, Union
import json
import sqlite3
import tempfile

try:
    from llmware.models import ModelCatalog
    from llmware.agents import LLMfx
    from llmware.resources import CustomTable
    from llmware.prompts import Prompt
except ImportError:
    print("LLMWare not installed. Install with: pip install llmware")

from config import config

class FunctionCallingAgent:
    """Agent for specialized function calling using SLIM models (now lazy)."""

    def __init__(self):
        self.extract_model = None
        self.summary_model = None
        self.boolean_model = None
        self.tags_model = None
        self.sql_model = None
        self._loaded = False

        if not config.DISABLE_FUNCTION_AGENTS and not config.LAZY_FUNCTION_MODELS:
            self._ensure_loaded()

    def _ensure_loaded(self):
        if self._loaded:
            return True
        try:
            self.extract_model = ModelCatalog().load_model(
                config.EXTRACT_MODEL or "slim-extract-tool",
                temperature=0.0,
                sample=False
            )
            self.summary_model = ModelCatalog().load_model(
                "slim-summary-tool",
                temperature=0.0,
                sample=False,
                max_output=200
            )
            self.boolean_model = ModelCatalog().load_model(
                "slim-boolean-tool",
                temperature=0.0,
                sample=False
            )
            self.tags_model = ModelCatalog().load_model(
                "slim-tags-tool",
                temperature=0.0,
                sample=False
            )
            self._loaded = True
            print("✅ Function models loaded")
            return True
        except Exception as e:
            print(f"❌ Error loading function models: {e}")
            return False
    
    def extract_information(self, text: str, extraction_keys: List[str]) -> Dict[str, Any]:
        """Extract specific information from text"""
        try:
            if config.DISABLE_FUNCTION_AGENTS:
                return {"error": "Function agents disabled via config"}
            if not self._ensure_loaded() or not self.extract_model:
                return {"error": "Extract model not available"}
            
            results = {}
            
            for key in extraction_keys:
                response = self.extract_model.function_call(text, params=[key])
                if "llm_response" in response:
                    results[key.replace(" ", "_")] = response["llm_response"].get(key, "Not found")
            
            return {
                "status": "success",
                "extractions": results,
                "original_text_length": len(text)
            }
            
        except Exception as e:
            return {"error": f"Extraction failed: {str(e)}", "status": "error"}
    
    def summarize_text(self, text: str, max_length: int = 200) -> Dict[str, Any]:
        """Generate summary of text"""
        try:
            if config.DISABLE_FUNCTION_AGENTS:
                return {"error": "Function agents disabled via config"}
            if not self._ensure_loaded() or not self.summary_model:
                return {"error": "Summary model not available"}
            
            response = self.summary_model.function_call(text)
            
            if "llm_response" in response:
                summary = response["llm_response"]
                
                return {
                    "status": "success",
                    "summary": summary,
                    "original_length": len(text),
                    "summary_length": len(str(summary)),
                    "compression_ratio": f"{len(str(summary))/len(text)*100:.1f}%"
                }
            else:
                return {"error": "No summary generated", "status": "error"}
                
        except Exception as e:
            return {"error": f"Summarization failed: {str(e)}", "status": "error"}
    
    def answer_boolean_question(self, text: str, question: str) -> Dict[str, Any]:
        """Answer yes/no questions about text"""
        try:
            if config.DISABLE_FUNCTION_AGENTS:
                return {"error": "Function agents disabled via config"}
            if not self._ensure_loaded() or not self.boolean_model:
                return {"error": "Boolean model not available"}
            
            response = self.boolean_model.function_call(text, params=[question])
            
            if "llm_response" in response:
                return {
                    "status": "success",
                    "question": question,
                    "answer": response["llm_response"],
                    "text_analyzed": len(text)
                }
            else:
                return {"error": "No boolean answer generated", "status": "error"}
                
        except Exception as e:
            return {"error": f"Boolean analysis failed: {str(e)}", "status": "error"}
    
    def generate_tags(self, text: str) -> Dict[str, Any]:
        """Generate content tags for text"""
        try:
            if config.DISABLE_FUNCTION_AGENTS:
                return {"error": "Function agents disabled via config"}
            if not self._ensure_loaded() or not self.tags_model:
                return {"error": "Tags model not available"}
            
            response = self.tags_model.function_call(text)
            
            if "llm_response" in response:
                tags = response["llm_response"]
                
                return {
                    "status": "success",
                    "tags": tags,
                    "text_length": len(text),
                    "num_tags": len(tags) if isinstance(tags, list) else 1
                }
            else:
                return {"error": "No tags generated", "status": "error"}
                
        except Exception as e:
            return {"error": f"Tag generation failed: {str(e)}", "status": "error"}

class SQLAgent:
    """Agent for natural language to SQL conversion and data querying (lazy)."""

    def __init__(self, db_path: str = "chatbot_data.db"):
        self.db_path = db_path
        self.agent = None
        self.loaded_tables = {}
        self._loaded = False
        if not config.DISABLE_FUNCTION_AGENTS and not config.LAZY_FUNCTION_MODELS:
            self._ensure_loaded()

    def _ensure_loaded(self):
        if self._loaded:
            return True
        if config.DISABLE_FUNCTION_AGENTS:
            return False
        try:
            self.agent = LLMfx()
            self.agent.load_tool("sql", sample=False, get_logits=True, temperature=0.0)
            self._loaded = True
            print("✅ SQL agent loaded")
            return True
        except Exception as e:
            print(f"❌ Error loading SQL agent: {e}")
            return False
    
    def load_csv_to_db(self, 
                      csv_file, 
                      table_name: str, 
                      db_type: str = "sqlite") -> Dict[str, Any]:
        """Load CSV data into database"""
        try:
            # Save uploaded CSV temporarily
            temp_dir = tempfile.mkdtemp()
            csv_path = os.path.join(temp_dir, "temp_data.csv")
            
            with open(csv_path, "wb") as f:
                f.write(csv_file.read())
            
            # Create database table
            result = self.create_table_from_csv(csv_path, table_name, db_type)
            
            # Cleanup
            os.remove(csv_path)
            os.rmdir(temp_dir)
            
            if result["status"] == "success":
                self.loaded_tables[table_name] = {
                    "file_name": csv_file.name,
                    "db_type": db_type,
                    "row_count": result.get("row_count", 0)
                }
            
            return result
            
        except Exception as e:
            return {"error": f"CSV loading failed: {str(e)}", "status": "error"}
    
    def create_table_from_csv(self, 
                             csv_path: str, 
                             table_name: str,
                             db_type: str = "sqlite") -> Dict[str, Any]:
        """Create database table from CSV file"""
        try:
            # Read CSV
            df = pd.read_csv(csv_path)
            
            if db_type == "sqlite":
                # Connect to SQLite database
                conn = sqlite3.connect(self.db_path)
                
                # Write DataFrame to SQLite
                df.to_sql(table_name, conn, if_exists='replace', index=False)
                
                # Get row count
                cursor = conn.cursor()
                cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
                row_count = cursor.fetchone()[0]
                
                conn.close()
                
                return {
                    "status": "success",
                    "table_name": table_name,
                    "row_count": row_count,
                    "column_count": len(df.columns),
                    "columns": list(df.columns),
                    "db_type": db_type
                }
            else:
                # For other database types, use llmware's CustomTable
                custom_table = CustomTable(table_name, db=db_type)
                
                # Convert DataFrame to records
                records = df.to_dict('records')
                
                # Insert records
                for record in records:
                    custom_table.insert(record)
                
                return {
                    "status": "success", 
                    "table_name": table_name,
                    "row_count": len(records),
                    "column_count": len(df.columns),
                    "columns": list(df.columns),
                    "db_type": db_type
                }
                
        except Exception as e:
            return {"error": f"Table creation failed: {str(e)}", "status": "error"}
    
    def query_with_natural_language(self, 
                                   question: str, 
                                   table_name: str,
                                   show_sql: bool = False) -> Dict[str, Any]:
        """Convert natural language to SQL and execute query"""
        try:
            if config.DISABLE_FUNCTION_AGENTS:
                return {"error": "Function agents disabled via config", "status": "error"}
            if not self._ensure_loaded() or not self.agent:
                return {"error": "SQL agent not available", "status": "error"}
            
            if table_name not in self.loaded_tables:
                return {"error": f"Table '{table_name}' not found", "status": "error"}
            
            # Generate SQL from natural language
            sql_response = self.agent.sql(question, table=table_name)
            
            if not sql_response:
                return {"error": "Failed to generate SQL", "status": "error"}
            
            # Extract SQL query
            sql_query = None
            if isinstance(sql_response, dict) and "sql" in sql_response:
                sql_query = sql_response["sql"]
            elif isinstance(sql_response, str):
                sql_query = sql_response
            
            if not sql_query:
                return {"error": "No SQL query generated", "status": "error"}
            
            # Execute SQL query
            query_result = self.execute_sql_query(sql_query, table_name)
            
            response = {
                "status": "success",
                "question": question,
                "table": table_name,
                "sql_query": sql_query if show_sql else None,
                "result": query_result,
                "row_count": len(query_result) if isinstance(query_result, list) else 0
            }
            
            return response
            
        except Exception as e:
            return {"error": f"SQL query failed: {str(e)}", "status": "error"}
    
    def execute_sql_query(self, sql_query: str, table_name: str) -> List[Dict[str, Any]]:
        """Execute SQL query and return results"""
        try:
            db_type = self.loaded_tables[table_name]["db_type"]
            
            if db_type == "sqlite":
                conn = sqlite3.connect(self.db_path)
                conn.row_factory = sqlite3.Row  # This enables column access by name
                
                cursor = conn.cursor()
                cursor.execute(sql_query)
                
                # Fetch results and convert to list of dictionaries
                rows = cursor.fetchall()
                results = [dict(row) for row in rows]
                
                conn.close()
                return results
            else:
                # For other databases, would need specific connection logic
                return []
                
        except Exception as e:
            print(f"SQL execution error: {str(e)}")
            return []
    
    def get_table_info(self, table_name: str) -> Dict[str, Any]:
        """Get information about a table"""
        try:
            if table_name not in self.loaded_tables:
                return {"error": f"Table '{table_name}' not found"}
            
            table_info = self.loaded_tables[table_name].copy()
            
            # Get schema information
            if table_info["db_type"] == "sqlite":
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                
                # Get column information
                cursor.execute(f"PRAGMA table_info({table_name})")
                columns = cursor.fetchall()
                
                # Get sample data
                cursor.execute(f"SELECT * FROM {table_name} LIMIT 5")
                sample_data = cursor.fetchall()
                
                conn.close()
                
                table_info.update({
                    "columns_info": columns,
                    "sample_data": sample_data
                })
            
            return table_info
            
        except Exception as e:
            return {"error": f"Failed to get table info: {str(e)}"}
    
    def list_tables(self) -> List[str]:
        """List all available tables"""
        return list(self.loaded_tables.keys())

class MultiModalAgent:
    """Combines multiple AI agents for complex tasks"""
    
    def __init__(self):
        if not config.DISABLE_FUNCTION_AGENTS:
            self.function_agent = FunctionCallingAgent()
            self.sql_agent = SQLAgent()
        else:
            self.function_agent = None
            self.sql_agent = None
    
    def analyze_document_comprehensively(self, text: str) -> Dict[str, Any]:
        """Perform comprehensive analysis of a document"""
        try:
            results = {}
            
            # Extract key information
            extraction_keys = [
                "key topics", "important dates", "names", "organizations", 
                "financial amounts", "main conclusions"
            ]
            
            if not self.function_agent:
                return {"error": "Function agents disabled", "status": "error"}
            results["extractions"] = self.function_agent.extract_information(text, extraction_keys)
            
            # Generate summary
            results["summary"] = self.function_agent.summarize_text(text)
            
            # Generate tags
            results["tags"] = self.function_agent.generate_tags(text)
            
            # Answer some common boolean questions
            boolean_questions = [
                "Does this document contain financial information?",
                "Is this a legal document?",
                "Does this mention deadlines or dates?",
                "Are there any risks mentioned?"
            ]
            
            results["boolean_analysis"] = []
            for question in boolean_questions:
                bool_result = self.function_agent.answer_boolean_question(text, question)
                results["boolean_analysis"].append(bool_result)
            
            return {
                "status": "success",
                "comprehensive_analysis": results,
                "text_length": len(text)
            }
            
        except Exception as e:
            return {"error": f"Comprehensive analysis failed: {str(e)}", "status": "error"}
    
    def research_assistant(self, query: str, data_sources: Dict[str, Any]) -> Dict[str, Any]:
        """Act as research assistant combining document and data analysis"""
        try:
            results = {
                "query": query,
                "findings": {}
            }
            
            # If text data is provided, analyze it
            if "text" in data_sources:
                text_analysis = self.analyze_document_comprehensively(data_sources["text"])
                results["findings"]["document_analysis"] = text_analysis
            
            # If CSV data and table name are provided, query the data
            if "table_name" in data_sources and self.sql_agent:
                sql_result = self.sql_agent.query_with_natural_language(query, data_sources["table_name"])
                results["findings"]["data_analysis"] = sql_result
            
            return results
            
        except Exception as e:
            return {"error": f"Research assistant failed: {str(e)}", "status": "error"}