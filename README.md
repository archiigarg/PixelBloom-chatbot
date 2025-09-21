# LLMWare Intelligent Chatbot

An advanced RAG (Retrieval-Augmented Generation) chatbot built with llmware that can:

- Parse and understand documents (PDF, DOCX, TXT, etc.)
- Create semantic embeddings for intelligent document search
- Answer questions based on your documents using local LLMs
- Perform SQL queries on CSV data
- Execute function calls for specific tasks
- Provide fact-checking and source verification
- Run entirely locally for privacy and security

## Features

🤖 **Smart RAG System**: Upload documents and ask intelligent questions  
📊 **SQL Integration**: Query CSV files using natural language  
🔍 **Semantic Search**: Find relevant information using advanced embeddings  
🛡️ **Fact Checking**: Automatic verification of responses with source citations  
⚡ **Local Processing**: All models run locally - no API keys required  
🎨 **Web Interface**: User-friendly Streamlit-based chat interface  
🔧 **Function Calling**: Specialized AI models for specific tasks  

## Quick Start

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the chatbot:
```bash
streamlit run chatbot_ui.py
```

3. Upload documents and start chatting!

### Health Check

Run a quick validation of your environment:

```bash
python main.py --health
```

Exit code 0 = healthy, 1 = issues detected.

### Run Tests

Basic smoke tests:

```bash
python -m unittest tests/test_basic.py -v
```

### Environment Overrides

All configuration values can be overridden with environment variables using the `CHATBOT_` prefix. Example (PowerShell):

```powershell
$env:CHATBOT_PRIMARY_RAG_MODEL = "dragon-qwen-7b-gguf"
$env:CHATBOT_LAZY_MODEL_LOADING = "false"
python main.py --mode test
```

### Lazy Model Loading

By default models are loaded lazily on first use to reduce startup time. Disable by setting:

```powershell
$env:CHATBOT_LAZY_MODEL_LOADING = "false"
```

### Function Agent Performance

The SLIM function models (extract/summary/boolean/tags/sql) can be large. They now load lazily only when you call a related function. Control behavior with:

PowerShell examples:
```powershell
# Keep lazy loading (default)
$env:CHATBOT_LAZY_FUNCTION_MODELS = "true"

# Eagerly load all function models at startup
$env:CHATBOT_LAZY_FUNCTION_MODELS = "false"

# Disable function agents entirely (RAG only)
$env:CHATBOT_DISABLE_FUNCTION_AGENTS = "true"
```

## Architecture

- **Core Engine**: llmware framework with local LLMs
- **Vector Storage**: ChromaDB for semantic search
- **Models**: BLING/DRAGON models for RAG, SLIM models for functions
- **Interface**: Streamlit web application
- **Database**: SQLite for document metadata and CSV data
- **Lazy Loading**: Defers heavy model initialization until first request
- **Health Check**: Command-line sanity check (`--health`)

## Model Options

The chatbot supports various local models:
- `bling-phi-3-gguf` - Primary RAG model
- `dragon-qwen-7b-gguf` - Advanced reasoning
- `slim-extract-tool` - Information extraction
- `slim-sql-tool` - Text-to-SQL conversion
- `jina-reranker-turbo` - Document reranking

## Usage Examples

**Document Q&A:**
- "What are the key terms in this contract?"
- "Summarize the main points of this report"

**Data Analysis:**
- "Which customer has the highest revenue?"
- "Show me sales trends by region"

**Function Calls:**
- "Extract all dates from this document"
- "Generate tags for this content"