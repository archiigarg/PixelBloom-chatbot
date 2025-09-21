"""
Document Management Module

Handles document parsing, chunking, and library creation for the RAG system.
Supports multiple file formats and provides intelligent text processing.
"""

import os
import tempfile
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

try:
    from llmware.library import Library
    from llmware.setup import Setup
    from llmware.parsers import Parser
    from llmware.status import Status
except ImportError:
    print("LLMWare not installed. Install with: pip install llmware")

from config import config

class DocumentManager:
    """Manages document processing and library creation"""
    
    def __init__(self, library_name: str = "chatbot_library"):
        self.library_name = library_name
        self.library = None
        self.setup_library()
    
    def setup_library(self) -> None:
        """Initialize or load existing library"""
        try:
            # Try to load existing library
            self.library = Library().load_library(self.library_name)
            print(f"✅ Loaded existing library: {self.library_name}")
        except:
            # Create new library if doesn't exist
            self.library = Library().create_new_library(self.library_name)
            print(f"📚 Created new library: {self.library_name}")
    
    def process_uploaded_file(self, uploaded_file, file_type: str) -> Dict[str, Any]:
        """Process an uploaded file and add to library"""
        try:
            # Save uploaded file temporarily
            temp_dir = tempfile.mkdtemp()
            file_path = os.path.join(temp_dir, uploaded_file.name)
            
            with open(file_path, "wb") as f:
                f.write(uploaded_file.read())
            
            # Process the file
            result = self.add_documents_to_library(temp_dir, [uploaded_file.name])
            
            # Cleanup
            os.remove(file_path)
            os.rmdir(temp_dir)
            
            return result
            
        except Exception as e:
            return {"error": f"Failed to process file: {str(e)}"}
    
    def add_documents_to_library(self, folder_path: str, filenames: List[str] = None) -> Dict[str, Any]:
        """Add documents from folder to library with intelligent chunking"""
        try:
            if filenames:
                # Process specific files
                results = []
                for filename in filenames:
                    file_path = os.path.join(folder_path, filename)
                    if os.path.exists(file_path):
                        result = self.library.add_files(
                            input_folder_path=folder_path,
                            chunk_size=config.CHUNK_SIZE,
                            max_chunk_size=config.MAX_CHUNK_SIZE,
                            smart_chunking=config.SMART_CHUNKING
                        )
                        results.append(result)
                return {"results": results, "status": "success"}
            else:
                # Process entire folder
                result = self.library.add_files(
                    input_folder_path=folder_path,
                    chunk_size=config.CHUNK_SIZE,
                    max_chunk_size=config.MAX_CHUNK_SIZE,
                    smart_chunking=config.SMART_CHUNKING
                )
                return {"result": result, "status": "success"}
                
        except Exception as e:
            return {"error": f"Failed to add documents: {str(e)}", "status": "error"}
    
    def parse_document_in_memory(self, file_path: str, filename: str) -> List[Dict[str, Any]]:
        """Parse a single document in memory without adding to library"""
        try:
            parser_output = Parser().parse_one(file_path, filename, save_history=False)
            return parser_output
        except Exception as e:
            print(f"Error parsing document: {str(e)}")
            return []
    
    def get_library_stats(self) -> Dict[str, Any]:
        """Get statistics about the current library"""
        try:
            if not self.library:
                return {"error": "No library loaded"}
            
            # Get basic library info
            library_card = self.library.get_library_card()
            
            stats = {
                "library_name": self.library_name,
                "total_documents": library_card.get("documents", 0),
                "total_blocks": library_card.get("blocks", 0),
                "total_pages": library_card.get("pages", 0),
                "account_name": library_card.get("account_name", "default"),
                "created_date": library_card.get("time_stamp", "unknown")
            }
            
            return stats
            
        except Exception as e:
            return {"error": f"Failed to get library stats: {str(e)}"}
    
    def search_library(self, query: str, result_count: int = 10) -> List[Dict[str, Any]]:
        """Perform text search on library"""
        try:
            from llmware.retrieval import Query
            
            query_obj = Query(self.library)
            results = query_obj.text_query(query, result_count=result_count)
            
            return results
            
        except Exception as e:
            print(f"Search error: {str(e)}")
            return []
    
    def get_sample_documents(self) -> str:
        """Download and return path to sample documents"""
        try:
            sample_files_path = Setup().load_sample_files(over_write=False)
            return sample_files_path
        except Exception as e:
            print(f"Error loading sample files: {str(e)}")
            return None
    
    def list_library_files(self) -> List[Dict[str, Any]]:
        """List all files in the library"""
        try:
            # Get file listing from library
            files = self.library.get_library_files()
            return files
        except Exception as e:
            print(f"Error listing library files: {str(e)}")
            return []
    
    def delete_library(self) -> bool:
        """Delete the current library"""
        try:
            self.library.delete_library(confirm_delete=True)
            self.library = None
            return True
        except Exception as e:
            print(f"Error deleting library: {str(e)}")
            return False
    
    def export_library_data(self, format: str = "json") -> Dict[str, Any]:
        """Export library data in specified format"""
        try:
            if format.lower() == "json":
                # Export library blocks to JSON
                blocks = self.library.get_all_blocks()
                return {"blocks": blocks, "format": "json"}
            else:
                return {"error": f"Unsupported export format: {format}"}
        except Exception as e:
            return {"error": f"Export failed: {str(e)}"}

def validate_file_type(filename: str) -> Tuple[bool, str]:
    """Validate if file type is supported"""
    file_ext = Path(filename).suffix.lower().replace('.', '')
    
    if file_ext in config.SUPPORTED_FORMATS:
        return True, file_ext
    else:
        return False, f"Unsupported file type: {file_ext}"

def estimate_processing_time(file_size_mb: float, file_type: str) -> str:
    """Estimate processing time based on file size and type"""
    if file_type == "pdf":
        time_est = file_size_mb * 0.5  # Rough estimate
    elif file_type in ["docx", "txt"]:
        time_est = file_size_mb * 0.3
    else:
        time_est = file_size_mb * 0.2
    
    if time_est < 1:
        return "< 1 minute"
    elif time_est < 5:
        return f"~{int(time_est)} minutes"
    else:
        return f"~{int(time_est)} minutes (large file)"