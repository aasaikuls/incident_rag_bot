# LLM Client Documentation

## Overview

The LLM client module provides two implementations for accessing language models:

1. **LLMClient** - Uses LangChain with Ollama (original implementation)
2. **LLMClientAPI** - Uses OpenAI library for API-based access (new, flexible implementation)

## Why Use API-based Access?

The `LLMClientAPI` class provides several advantages:

- ✅ **Provider Flexibility** - Easy switching between Ollama, OpenAI, Azure, and custom providers
- ✅ **OpenAI Compatibility** - Works with any OpenAI-compatible API
- ✅ **Future-Proof** - Simple to integrate new LLM providers
- ✅ **Standardized Interface** - Consistent API across all providers
- ✅ **Cost Control** - Easy to switch to cheaper models when needed

## Installation

```bash
# Install required packages
pip install openai>=1.0.0

# Already in requirements.txt:
# - langchain (for LLMClient)
# - langchain-ollama (for LLMClient)
# - openai (for LLMClientAPI)
```

## Quick Start

### Option 1: LangChain + Ollama (Original)

```python
from llm_client import LLMClient

# Initialize
client = LLMClient(model="llama3.2:3b")

# Extract filters
filters = client.extract_filters("Show me critical database incidents")
print(filters)  # {"priority": "P1", "category": "Database"}

# Generate answer
answer = client.generate_answer(query, context, chat_history, filters)
```

### Option 2: API + Ollama (Recommended)

```python
from llm_client import LLMClientAPI

# Initialize with Ollama
client = LLMClientAPI(provider="ollama")

# Or specify model
client = LLMClientAPI(provider="ollama", model="llama3.2:3b")

# Use same methods as LLMClient
filters = client.extract_filters("Show me critical database incidents")
answer = client.generate_answer(query, context, chat_history, filters)
```

## Provider Configurations

### 1. Ollama (Local, Free)

```python
# Default configuration (no setup needed)
client = LLMClientAPI(provider="ollama")

# Custom model
client = LLMClientAPI(provider="ollama", model="llama3.2:3b")

# Custom Ollama server
client = LLMClientAPI(
    provider="ollama",
    base_url="http://192.168.1.100:11434/v1"
)
```

**Requirements:**
- Ollama installed and running
- Model downloaded: `ollama pull llama3.2:3b`
- Default endpoint: `http://localhost:11434/v1`

### 2. OpenAI (Cloud, Paid)

```python
# Set API key via environment variable
# export OPENAI_API_KEY="sk-..."

client = LLMClientAPI(
    provider="openai",
    model="gpt-4o-mini"  # or "gpt-4", "gpt-3.5-turbo"
)

# Or pass API key directly
client = LLMClientAPI(
    provider="openai",
    model="gpt-4o-mini",
    api_key="sk-your-key-here"
)
```

**Requirements:**
- OpenAI API key
- Set `OPENAI_API_KEY` environment variable

**Models:**
- `gpt-4o-mini` - Fast, cheap, good quality
- `gpt-4o` - Latest GPT-4, best performance
- `gpt-4-turbo` - Cost-effective GPT-4
- `gpt-3.5-turbo` - Cheap, fast, older

### 3. Azure OpenAI (Enterprise)

```python
# Set environment variables
# export AZURE_OPENAI_ENDPOINT="https://your-resource.openai.azure.com/"
# export AZURE_OPENAI_API_KEY="your-key"

client = LLMClientAPI(
    provider="azure",
    model="gpt-4"  # Your deployment name
)

# Or pass directly
client = LLMClientAPI(
    provider="azure",
    base_url="https://your-resource.openai.azure.com/",
    api_key="your-key",
    model="gpt-4"
)
```

**Requirements:**
- Azure OpenAI service deployed
- Set `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY`

### 4. Custom Provider (Any OpenAI-compatible API)

```python
# Works with LM Studio, vLLM, LocalAI, Together AI, etc.
client = LLMClientAPI(
    provider="custom",
    base_url="http://localhost:1234/v1",  # Your endpoint
    api_key="your-api-key-if-needed",     # Optional
    model="your-model-name"
)
```

**Compatible Services:**
- **LM Studio** - Local GUI for running LLMs
  - Base URL: `http://localhost:1234/v1`
- **vLLM** - High-performance inference
  - Base URL: `http://localhost:8000/v1`
- **LocalAI** - Self-hosted OpenAI alternative
  - Base URL: `http://localhost:8080/v1`
- **Together AI** - Cloud inference platform
  - Base URL: `https://api.together.xyz/v1`
- **Anyscale** - Scalable inference
  - Base URL: `https://api.endpoints.anyscale.com/v1`
- **Perplexity AI** - Search-augmented LLMs
  - Base URL: `https://api.perplexity.ai`

## API Methods

### extract_filters(query: str) -> Dict

Extracts metadata filters from natural language query.

```python
# Examples
client.extract_filters("Show me critical database incidents")
# Returns: {"priority": "P1", "category": "Database"}

client.extract_filters("Login failures in authentication service")
# Returns: {"category": "Authentication", "service_name": "authentication service"}

client.extract_filters("What are common issues?")
# Returns: {} (no filters)
```

**Parameters:**
- `query` (str): User's natural language query

**Returns:**
- `dict`: Extracted filters (priority, category, service_name)

### generate_answer(query, context, chat_history, applied_filters) -> str

Generates answer based on retrieved incidents.

```python
answer = client.generate_answer(
    query="How were database timeouts resolved?",
    context=retrieved_documents,  # List of Document objects
    chat_history=[  # List of previous messages
        {"role": "user", "content": "Previous question"},
        {"role": "assistant", "content": "Previous answer"}
    ],
    applied_filters={"category": "Database"}
)
```

**Parameters:**
- `query` (str): Current user query
- `context` (list): Retrieved incident documents
- `chat_history` (list): Previous conversation messages
- `applied_filters` (dict): Filters that were applied

**Returns:**
- `str`: Generated answer in Markdown format

## Configuration Options

### Temperature Control

```python
# Low temperature (0.0-0.3) - More deterministic, focused
client = LLMClientAPI(provider="ollama", temperature=0.1)

# Medium temperature (0.4-0.7) - Balanced
client = LLMClientAPI(provider="ollama", temperature=0.5)

# High temperature (0.8-1.0) - More creative, varied
client = LLMClientAPI(provider="ollama", temperature=0.9)
```

**Guidelines:**
- **0.0-0.1** - Structured tasks (filter extraction, classification)
- **0.5-0.7** - Creative tasks (answer generation, summarization)
- **0.8-1.0** - Highly creative tasks (brainstorming, ideation)

## Switching Between Providers

### Easy Provider Switching

```python
# Development: Use Ollama (free, local)
if os.getenv("ENV") == "development":
    client = LLMClientAPI(provider="ollama")

# Production: Use OpenAI (reliable, fast)
else:
    client = LLMClientAPI(provider="openai", model="gpt-4o-mini")
```

### Cost Optimization

```python
# Start with cheap model for testing
client = LLMClientAPI(provider="openai", model="gpt-3.5-turbo")

# Upgrade to better model if needed
if needs_higher_quality:
    client = LLMClientAPI(provider="openai", model="gpt-4o")
```

## Environment Variables

```bash
# Ollama (optional - has defaults)
export OLLAMA_BASE_URL="http://localhost:11434"

# OpenAI
export OPENAI_API_KEY="sk-..."

# Azure OpenAI
export AZURE_OPENAI_ENDPOINT="https://your-resource.openai.azure.com/"
export AZURE_OPENAI_API_KEY="your-key"

# Custom provider
export CUSTOM_LLM_BASE_URL="http://your-endpoint/v1"
export CUSTOM_LLM_API_KEY="your-key"
```

## Error Handling

```python
try:
    client = LLMClientAPI(provider="openai")
    filters = client.extract_filters(query)
except ImportError:
    # OpenAI library not installed
    print("Install with: pip install openai")
except ValueError as e:
    # Invalid configuration
    print(f"Configuration error: {e}")
except Exception as e:
    # API call failed
    print(f"LLM call failed: {e}")
    filters = {}  # Fallback to semantic search
```

## Performance Comparison

| Provider | Speed | Cost | Quality | Use Case |
|----------|-------|------|---------|----------|
| Ollama (local) | Medium | Free | Good | Development, privacy |
| OpenAI GPT-4o-mini | Fast | Low | Very Good | Production, balance |
| OpenAI GPT-4o | Fast | High | Excellent | Critical tasks |
| Azure OpenAI | Fast | Medium | Excellent | Enterprise |
| LM Studio | Slow | Free | Good | Local testing |

## Best Practices

### 1. Start Local, Scale Global

```python
# Development
dev_client = LLMClientAPI(provider="ollama")

# Production
prod_client = LLMClientAPI(provider="openai", model="gpt-4o-mini")
```

### 2. Handle Failures Gracefully

```python
try:
    filters = client.extract_filters(query)
except Exception as e:
    logger.warning(f"Filter extraction failed: {e}")
    filters = {}  # Fall back to semantic search
```

### 3. Use Low Temperature for Structured Tasks

```python
# Filter extraction needs consistency
client = LLMClientAPI(provider="ollama", temperature=0.1)
```

### 4. Cache Clients (Don't Reinitialize)

```python
# BAD: Reinitializing every time
def process_query(query):
    client = LLMClientAPI()  # ❌ Slow
    return client.extract_filters(query)

# GOOD: Initialize once
client = LLMClientAPI()  # ✅ Fast
def process_query(query):
    return client.extract_filters(query)
```

## Testing

```bash
# Test LangChain implementation
python llm_client.py

# Test all examples
python llm_examples.py

# Test specific provider
python -c "from llm_client import LLMClientAPI; \
    client = LLMClientAPI(provider='ollama'); \
    print(client.extract_filters('critical database issues'))"
```

## Migration Guide

### From LLMClient to LLMClientAPI

```python
# Before (LangChain)
from llm_client import LLMClient
client = LLMClient(model="llama3.2:3b")

# After (API-based)
from llm_client import LLMClientAPI
client = LLMClientAPI(provider="ollama", model="llama3.2:3b")

# All methods remain the same!
filters = client.extract_filters(query)
answer = client.generate_answer(query, context, history, filters)
```

## Troubleshooting

### "OpenAI library not installed"
```bash
pip install openai>=1.0.0
```

### "Connection refused" with Ollama
```bash
# Check if Ollama is running
ollama serve

# Pull model if not available
ollama pull llama3.2:3b
```

### "Invalid API key" with OpenAI
```bash
# Check environment variable
echo $OPENAI_API_KEY

# Set if missing
export OPENAI_API_KEY="sk-..."
```

### "Model not found"
```bash
# Ollama: Pull the model
ollama pull llama3.2:3b

# OpenAI: Check model name
# Valid: gpt-4o-mini, gpt-4o, gpt-3.5-turbo
```

## Support

- **Ollama**: https://ollama.ai/docs
- **OpenAI**: https://platform.openai.com/docs
- **Azure OpenAI**: https://learn.microsoft.com/azure/ai-services/openai/
