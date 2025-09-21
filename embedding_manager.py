"""
Embedding and Vector Search Module

Handles embedding generation, vector storage, and semantic search capabilities.
Supports multiple embedding models and vector databases through llmware.
"""

import os
from typing import List, Dict, Any, Optional, Tuple
import time

try:
    from llmware.library import Library
    from llmware.retrieval import Query
    from llmware.models import ModelCatalog
    from llmware.configs import LLMWareConfig
except ImportError:
    print("LLMWare not installed. Install with: pip install llmware")

from config import config

class EmbeddingManager:
    """Manages embedding models and vector operations"""
    
    def __init__(self, library_name: str = "chatbot_library"):
        self.library_name = library_name
        self.library = None
        self.embedding_model = None
        self.vector_db = config.VECTOR_DB
        self.embedding_model_name = config.EMBEDDING_MODEL
        
    def setup_library(self, library: Library = None) -> bool:
        """Initialize library connection"""
        try:
            if library:
                self.library = library
            else:
                self.library = Library().load_library(self.library_name)
            return True
        except Exception as e:
            print(f"Error setting up library: {str(e)}")
            return False
    
    def install_embeddings(self, 
                          embedding_model_name: str = None, 
                          vector_db: str = None,
                          batch_size: int = 200) -> Dict[str, Any]:
        """Install embeddings for the library"""
        try:
            if not self.library:
                return {"error": "No library connected", "status": "error"}
            
            model_name = embedding_model_name or self.embedding_model_name
            vector_database = vector_db or self.vector_db
            
            print(f"🔄 Installing embeddings with model: {model_name}")
            print(f"📊 Using vector database: {vector_database}")
            
            start_time = time.time()
            
            # Install embeddings
            result = self.library.install_new_embedding(
                embedding_model_name=model_name,
                vector_db=vector_database,
                batch_size=batch_size
            )
            
            end_time = time.time()
            processing_time = end_time - start_time
            
            return {
                "result": result,
                "model_used": model_name,
                "vector_db": vector_database,
                "processing_time": f"{processing_time:.2f} seconds",
                "status": "success"
            }
            
        except Exception as e:
            return {
                "error": f"Failed to install embeddings: {str(e)}",
                "status": "error"
            }
    
    def semantic_search(self, 
                       query: str, 
                       result_count: int = None,
                       distance_threshold: float = None) -> List[Dict[str, Any]]:
        """Perform semantic search using embeddings"""
        try:
            if not self.library:
                return []
            
            result_count = result_count or config.RETRIEVAL_COUNT
            distance_threshold = distance_threshold or config.EMBEDDING_DISTANCE_THRESHOLD
            
            query_obj = Query(self.library)
            try:
                results = query_obj.semantic_query(
                    query,
                    result_count=result_count,
                    embedding_distance_threshold=distance_threshold
                )
            except Exception as e:
                # Attempt fallback: install embeddings if missing, then retry once
                status = self.check_embedding_status()
                if not status.get("has_embeddings"):
                    install_result = self.install_embeddings()
                    if install_result.get("status") == "success":
                        try:
                            results = query_obj.semantic_query(
                                query,
                                result_count=result_count,
                                embedding_distance_threshold=distance_threshold
                            )
                        except Exception:
                            print(f"Semantic search failed after installing embeddings: {str(e)}")
                            return []
                    else:
                        print("Embedding installation failed during fallback.")
                        return []
                else:
                    print(f"Semantic search error: {str(e)}")
                    return []
            
            return results
            
        except Exception as e:
            print(f"Semantic search error: {str(e)}")
            return []
    
    def hybrid_search(self,
                     query: str,
                     text_weight: float = 0.5,
                     semantic_weight: float = 0.5,
                     result_count: int = None) -> List[Dict[str, Any]]:
        """Perform hybrid search combining text and semantic search"""
        try:
            if not self.library:
                return []
            
            result_count = result_count or config.RETRIEVAL_COUNT
            
            query_obj = Query(self.library)
            
            # Get text search results
            text_results = query_obj.text_query(query, result_count=result_count)
            
            # Get semantic search results
            try:
                semantic_results = query_obj.semantic_query(
                    query, 
                    result_count=result_count,
                    embedding_distance_threshold=config.EMBEDDING_DISTANCE_THRESHOLD
                )
            except Exception as e:
                # Fallback logic similar to semantic_search
                status = self.check_embedding_status()
                if not status.get("has_embeddings"):
                    install_result = self.install_embeddings()
                    if install_result.get("status") == "success":
                        try:
                            semantic_results = query_obj.semantic_query(
                                query, 
                                result_count=result_count,
                                embedding_distance_threshold=config.EMBEDDING_DISTANCE_THRESHOLD
                            )
                        except Exception:
                            print(f"Hybrid semantic portion failed after install: {str(e)}")
                            semantic_results = []
                    else:
                        print("Hybrid fallback embedding install failed.")
                        semantic_results = []
                else:
                    print(f"Hybrid semantic search error: {str(e)}")
                    semantic_results = []
            
            # Combine and reweight results
            combined_results = self._combine_search_results(
                text_results, semantic_results, text_weight, semantic_weight
            )
            
            return combined_results[:result_count]
            
        except Exception as e:
            print(f"Hybrid search error: {str(e)}")
            return []
    
    def _combine_search_results(self,
                               text_results: List[Dict],
                               semantic_results: List[Dict],
                               text_weight: float,
                               semantic_weight: float) -> List[Dict]:
        """Combine and score results from different search methods"""
        
        # Create a dictionary to track unique documents
        combined = {}
        
        # Add text results with weighted scores
        for result in text_results:
            doc_id = result.get('block_id', result.get('text', ''))[:50]  # Use first 50 chars as ID
            score = result.get('score', 1.0) * text_weight
            
            combined[doc_id] = {
                **result,
                'combined_score': score,
                'text_score': result.get('score', 1.0),
                'semantic_score': 0.0
            }
        
        # Add semantic results with weighted scores
        for result in semantic_results:
            doc_id = result.get('block_id', result.get('text', ''))[:50]
            # Convert distance to similarity score (lower distance = higher similarity)
            distance = result.get('distance', 1.0)
            semantic_score = max(0, 1.0 - distance) * semantic_weight
            
            if doc_id in combined:
                combined[doc_id]['combined_score'] += semantic_score
                combined[doc_id]['semantic_score'] = max(0, 1.0 - distance)
            else:
                combined[doc_id] = {
                    **result,
                    'combined_score': semantic_score,
                    'text_score': 0.0,
                    'semantic_score': max(0, 1.0 - distance)
                }
        
        # Sort by combined score
        sorted_results = sorted(
            combined.values(), 
            key=lambda x: x['combined_score'], 
            reverse=True
        )
        
        return sorted_results
    
    def get_embedding_models(self) -> List[str]:
        """Get list of available embedding models"""
        try:
            embedding_models = ModelCatalog().list_embedding_models()
            return embedding_models
        except Exception as e:
            print(f"Error getting embedding models: {str(e)}")
            return []
    
    def check_embedding_status(self) -> Dict[str, Any]:
        """Check if library has embeddings installed"""
        try:
            if not self.library:
                return {"has_embeddings": False, "error": "No library loaded"}
            
            # Try to perform a simple semantic query to check if embeddings exist
            query_obj = Query(self.library)
            test_results = query_obj.semantic_query("test", result_count=1)
            
            if test_results:
                return {
                    "has_embeddings": True,
                    "embedding_count": len(test_results),
                    "status": "ready"
                }
            else:
                return {
                    "has_embeddings": False,
                    "status": "no_embeddings"
                }
                
        except Exception as e:
            return {
                "has_embeddings": False,
                "error": str(e),
                "status": "error"
            }
    
    def delete_embeddings(self) -> bool:
        """Delete existing embeddings from library"""
        try:
            if self.library:
                # Note: llmware doesn't have a direct delete embeddings method
                # This would typically require recreating the library
                print("Warning: To delete embeddings, you may need to recreate the library")
                return True
            return False
        except Exception as e:
            print(f"Error deleting embeddings: {str(e)}")
            return False
    
    def get_vector_db_info(self) -> Dict[str, Any]:
        """Get information about the vector database"""
        try:
            return {
                "vector_db": self.vector_db,
                "embedding_model": self.embedding_model_name,
                "supported_dbs": ["chromadb", "faiss", "milvus", "lancedb"],
                "current_config": {
                    "retrieval_count": config.RETRIEVAL_COUNT,
                    "distance_threshold": config.EMBEDDING_DISTANCE_THRESHOLD,
                    "top_k": config.TOP_K_RESULTS
                }
            }
        except Exception as e:
            return {"error": f"Failed to get vector DB info: {str(e)}"}

class RerankerManager:
    """Manages document reranking for improved search relevance"""
    
    def __init__(self, model_name: str = None):
        self.model_name = model_name or config.RERANKER_MODEL
        self.model = None
    
    def load_reranker(self) -> bool:
        """Load the reranking model"""
        try:
            self.model = ModelCatalog().load_model(self.model_name)
            print(f"✅ Loaded reranker model: {self.model_name}")
            return True
        except Exception as e:
            print(f"Error loading reranker: {str(e)}")
            return False
    
    def rerank_results(self, 
                      query: str, 
                      results: List[Dict[str, Any]], 
                      top_n: int = None,
                      relevance_threshold: float = None) -> List[Dict[str, Any]]:
        """Rerank search results based on relevance to query"""
        try:
            if not self.model:
                if not self.load_reranker():
                    return results  # Return original results if reranker fails
            
            top_n = top_n or config.TOP_K_RESULTS
            threshold = relevance_threshold or config.RERANK_THRESHOLD
            
            # Skip reranking if we have few results
            if len(results) <= 3:
                # Add rerank score of 0.0 to maintain consistency
                for result in results:
                    result["rerank_score"] = 0.0
                return results
            
            # Perform reranking
            reranked_results = self.model.inference(
                query, 
                results, 
                top_n=top_n, 
                relevance_threshold=threshold
            )
            
            return reranked_results
            
        except Exception as e:
            print(f"Reranking error: {str(e)}")
            # Return original results with zero rerank scores
            for result in results:
                result["rerank_score"] = 0.0
            return results