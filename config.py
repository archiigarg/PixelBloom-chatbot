"""
LLMWare Configuration Module

This module handles all configuration settings for the chatbot including:
- Model selection and parameters
- Vector database configuration  
- File processing settings
- UI customization options
"""

import os
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any
from llmware.configs import LLMWareConfig

try:
    from dotenv import load_dotenv  # optional, listed in requirements
    load_dotenv()  # load variables from a .env file if present
except Exception:
    # silently continue if python-dotenv is not available
    pass

@dataclass
class ChatbotConfig:
    """Main configuration class for the llmware chatbot"""
    
    # Database Configuration
    ACTIVE_DB: str = "sqlite"  # Options: sqlite, mongo, postgres
    VECTOR_DB: str = "chromadb"  # Options: chromadb, faiss, milvus, lancedb
    
    # Model Configuration
    PRIMARY_RAG_MODEL: str = "bling-phi-3-gguf"
    EMBEDDING_MODEL: str = "mini-lm-sbert"
    RERANKER_MODEL: str = "jina-reranker-turbo"
    SQL_MODEL: str = "slim-sql-tool"
    EXTRACT_MODEL: str = "slim-extract-tool"
    
    # Performance / Loading Behavior
    LAZY_MODEL_LOADING: bool = True
    LAZY_FUNCTION_MODELS: bool = True
    DISABLE_FUNCTION_AGENTS: bool = False
    
    # Model Parameters
    TEMPERATURE: float = 0.0
    MAX_OUTPUT_TOKENS: int = 500
    SAMPLE: bool = False
    
    # Document Processing
    CHUNK_SIZE: int = 400
    MAX_CHUNK_SIZE: int = 800
    SMART_CHUNKING: int = 1
    
    # Retrieval Settings
    RETRIEVAL_COUNT: int = 20
    TOP_K_RESULTS: int = 3
    EMBEDDING_DISTANCE_THRESHOLD: float = 1.0
    RERANK_THRESHOLD: float = 0.25
    
    # UI Settings
    APP_TITLE: str = "🤖 LLMWare Intelligent Chatbot"
    SIDEBAR_TITLE: str = "🔧 Configuration"
    MAX_FILE_SIZE: int = 200  # MB
    
    # File Processing
    SUPPORTED_FORMATS: List[str] = field(default_factory=lambda: [
        "pdf", "docx", "txt", "md", "csv", "json", "jsonl"
    ])
    
    # Paths
    UPLOAD_DIR: str = "uploads"
    LIBRARY_PATH: str = "libraries"
    DATA_DIR: str = "data"

    def __post_init__(self):
        """Initialize llmware configuration and apply environment overrides."""
        # Apply env overrides before initializing DB
        self._apply_env_overrides()
        LLMWareConfig().set_active_db(self.ACTIVE_DB)

        # Create necessary directories
        for directory in [self.UPLOAD_DIR, self.LIBRARY_PATH, self.DATA_DIR]:
            os.makedirs(directory, exist_ok=True)

    # --- internal helpers ---
    def _apply_env_overrides(self) -> None:
        """Override config attributes with environment variables if present.

        Supported pattern: CHATBOT_<ATTRIBUTE_NAME>
        Example: export CHATBOT_PRIMARY_RAG_MODEL=dragon-qwen-7b-gguf
        """
        prefix = "CHATBOT_"
        for key in list(asdict(self).keys()):
            env_key = prefix + key
            if env_key in os.environ:
                raw_val = os.environ[env_key]
                current_val = getattr(self, key)
                cast_val = _coerce_type(raw_val, type(current_val))
                setattr(self, key, cast_val)

    # --- public utility ---
    def export(self) -> Dict[str, Any]:
        """Return current configuration as a serializable dictionary."""
        return asdict(self)

# Global configuration instance
config = ChatbotConfig()

def get_available_models() -> Dict[str, List[str]]:
    """Return available models by category"""
    return {
        "rag_models": [
            "bling-phi-3-gguf",
            "bling-stablelm-3b-tool", 
            "dragon-qwen-7b-gguf",
            "dragon-llama-answer-tool",
            "llama-3-instruct-bartowski-gguf"
        ],
        "embedding_models": [
            "mini-lm-sbert",
            "jina-small-en-v2",
            "industry-bert-contracts",
            "text-embedding-ada-002"
        ],
        "function_models": [
            "slim-extract-tool",
            "slim-summary-tool", 
            "slim-sql-tool",
            "slim-boolean-tool",
            "slim-tags-tool"
        ],
        "reranking_models": [
            "jina-reranker-turbo",
            "ms-marco-reranker"
        ]
    }

def update_config(**kwargs):
    """Update configuration parameters dynamically"""
    global config
    for key, value in kwargs.items():
        if hasattr(config, key.upper()):
            setattr(config, key.upper(), value)
        else:
            print(f"Warning: Unknown configuration parameter: {key}")

def _coerce_type(value: str, target_type: type):
    """Best effort coercion of string env values to the target attribute type."""
    try:
        if target_type is bool:
            return value.lower() in {"1", "true", "yes", "on"}
        if target_type is int:
            return int(value)
        if target_type is float:
            return float(value)
        if target_type is list:
            # comma-separated list
            return [v.strip() for v in value.split(",") if v.strip()]
        return value
    except Exception:
        return value  # fallback to raw string

def get_model_config(model_type: str = "rag") -> Dict:
    """Get optimized configuration for different model types"""
    base_config = {
        "temperature": config.TEMPERATURE,
        "sample": config.SAMPLE,
        "max_output": config.MAX_OUTPUT_TOKENS
    }
    
    if model_type == "rag":
        return {**base_config, "temperature": 0.0, "sample": False}
    elif model_type == "chat":
        return {**base_config, "temperature": 0.3, "sample": True}
    elif model_type == "function":
        return {**base_config, "temperature": 0.0, "sample": False}
    else:
        return base_config