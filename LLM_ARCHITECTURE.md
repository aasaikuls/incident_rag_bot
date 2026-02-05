# LLM Module - Modular Architecture

## 📁 File Structure

```
incident_rag_bot/
├── prompts.yaml          # 📝 All LLM prompts (externalized configuration)
├── llm_provider.py       # 🔌 Low-level LLM access (LangChain/API)
├── llm_service.py        # 🧠 High-level business logic
├── llm_client.py         # ↩️  Backward compatible wrapper
└── llm_examples.py       # 📚 Usage examples
```

## 🏗️ Architecture

### 1. **prompts.yaml** - Prompt Configuration
Externalizes all prompts for easy maintenance and versioning.

**Benefits:**
- ✅ Easy to update prompts without code changes
- ✅ Version control for prompt engineering
- ✅ Supports multiple languages/formats
- ✅ Clear separation of prompts and logic

**Sections:**
- `filter_extraction`: System prompt for extracting filters
- `answer_generation`: System prompt for generating answers
- `incident_format`: Template for formatting incidents
- `chat_history_format`: Configuration for chat history

### 2. **llm_provider.py** - LLM Access Layer
Low-level module for communicating with LLM APIs.

**Classes:**
- `BaseLLMProvider`: Abstract base class
- `LangChainProvider`: Uses LangChain with Ollama
- `APIProvider`: Uses OpenAI library (supports multiple providers)

**Factory:**
```python
provider = create_provider("langchain", model="llama3.2:3b")
provider = create_provider("api", provider="ollama")
provider = create_provider("api", provider="openai", model="gpt-4o-mini")
```

### 3. **llm_service.py** - Business Logic Layer
High-level module containing application-specific logic.

**Classes:**
- `PromptManager`: Loads and formats prompts from YAML
- `LLMService`: Implements business logic (filter extraction, answer generation)

**Factory:**
```python
service = create_llm_service("langchain")
service = create_llm_service("api", provider="openai")
```

### 4. **llm_client.py** - Compatibility Layer
Backward compatible wrapper for existing code.

**Classes:**
- `LLMClient`: Wraps LangChain provider (original interface)
- `LLMClientAPI`: Wraps API provider (original interface)

## 🚀 Usage Examples

### Option 1: New Modular Approach (Recommended)

```python
from llm_service import create_llm_service

# Create service with LangChain
service = create_llm_service("langchain", model="llama3.2:3b")

# Or with API provider
service = create_llm_service("api", provider="ollama")

# Use the service
filters = service.extract_filters("Show me critical database incidents")
answer = service.generate_answer(query, documents, chat_history, filters)
```

### Option 2: Direct Provider Access

```python
from llm_provider import create_provider
from llm_service import LLMService

# Create provider
provider = create_provider("api", provider="openai", model="gpt-4o-mini")

# Create service with provider
service = LLMService(provider)

# Use the service
filters = service.extract_filters(query)
```

### Option 3: Backward Compatible (Existing Code)

```python
from llm_client import LLMClient, LLMClientAPI

# LangChain approach (original)
client = LLMClient(model="llama3.2:3b")

# API approach (new)
client = LLMClientAPI(provider="ollama")

# Same interface as before
filters = client.extract_filters(query)
answer = client.generate_answer(query, context, history, filters)
```

## 🔧 Configuration

### Environment Variables

```bash
# OpenAI
export OPENAI_API_KEY="sk-..."

# Azure OpenAI
export AZURE_OPENAI_ENDPOINT="https://your-resource.openai.azure.com/"
export AZURE_OPENAI_API_KEY="your-key"
```

### Custom Prompts

Edit `prompts.yaml` to customize:

```yaml
filter_extraction:
  system_prompt: |
    Your custom system prompt here...
  
  examples:
    - query: "Your example query"
      output: '{"priority": "P1"}'

answer_generation:
  system_prompt: |
    Your custom system prompt here...
```

## 🎯 Benefits of Modular Architecture

### 1. Separation of Concerns
- **Prompts**: Managed in YAML (easy to update)
- **LLM Access**: Isolated in provider layer
- **Business Logic**: Separate from LLM details
- **Compatibility**: Backward compatible wrapper

### 2. Easy Provider Switching

```python
# Development: Local Ollama
service_dev = create_llm_service("langchain")

# Production: OpenAI
service_prod = create_llm_service("api", provider="openai")
```

### 3. Testability

```python
# Mock provider for testing
class MockProvider(BaseLLMProvider):
    def chat(self, messages):
        return '{"priority": "P1", "category": "Database"}'

service = LLMService(MockProvider())
```

### 4. Extensibility

Add new providers easily:

```python
class CustomProvider(BaseLLMProvider):
    def chat(self, messages):
        # Your custom implementation
        pass
```

## 📝 Prompt Management

### Loading Prompts

```python
from llm_service import PromptManager

pm = PromptManager("prompts.yaml")

# Get prompts
filter_prompt = pm.get_filter_extraction_prompt()
answer_prompt = pm.get_answer_generation_prompt()

# Format messages
user_msg = pm.format_user_message(query, context, history, filters)
```

### Updating Prompts

1. Edit `prompts.yaml`
2. Restart application
3. No code changes needed!

## 🧪 Testing

```bash
# Test provider layer
python llm_provider.py

# Test service layer
python llm_service.py

# Test backward compatibility
python llm_client.py

# Test all examples
python llm_examples.py
```

## 🔄 Migration Guide

### From Old Architecture

**Before:**
```python
from llm_client import LLMClient

client = LLMClient()
filters = client.extract_filters(query)
```

**After (Recommended):**
```python
from llm_service import create_llm_service

service = create_llm_service("langchain")
filters = service.extract_filters(query)
```

**After (Backward Compatible):**
```python
from llm_client import LLMClient

# Same code, new modular backend!
client = LLMClient()
filters = client.extract_filters(query)
```

## 📊 Provider Comparison

| Feature | LangChainProvider | APIProvider |
|---------|------------------|-------------|
| Local (Ollama) | ✅ | ✅ |
| OpenAI | ❌ | ✅ |
| Azure OpenAI | ❌ | ✅ |
| Custom APIs | ❌ | ✅ |
| Streaming | ✅ | ✅ |
| Async | ✅ | ✅ |
| Setup Complexity | Medium | Low |

## 🎓 Best Practices

### 1. Use Factory Functions

```python
# GOOD: Use factory
service = create_llm_service("api", provider="ollama")

# AVOID: Direct instantiation (unless testing)
provider = APIProvider(...)
service = LLMService(provider)
```

### 2. Externalize Configuration

```python
# GOOD: Load from YAML
pm = PromptManager("prompts.yaml")

# AVOID: Hardcoded prompts
system_prompt = "You are..."  # ❌
```

### 3. Handle Errors Gracefully

```python
try:
    filters = service.extract_filters(query)
except Exception as e:
    logger.warning(f"Filter extraction failed: {e}")
    filters = {}  # Fallback to semantic search
```

### 4. Cache Service Instances

```python
# GOOD: Initialize once
_service_cache = {}

def get_service(provider_type="langchain"):
    if provider_type not in _service_cache:
        _service_cache[provider_type] = create_llm_service(provider_type)
    return _service_cache[provider_type]
```

## 🔐 Security

### API Keys
- Never hardcode API keys
- Use environment variables
- Consider using secrets management (Azure Key Vault, AWS Secrets Manager)

### Prompt Injection
- Validate user inputs
- Use system messages to constrain behavior
- Monitor unusual patterns

## 📈 Performance Tips

1. **Reuse Connections**: Don't create new providers for each request
2. **Batch Requests**: Process multiple queries together when possible
3. **Cache Results**: Cache filter extraction for similar queries
4. **Temperature**: Use low temperature (0.1) for consistent results
5. **Model Selection**: Use smaller models when appropriate

## 🆘 Troubleshooting

### "Module not found: llm_provider"
```bash
# Make sure you're in the correct directory
cd incident_rag_bot
python llm_client.py
```

### "Failed to load prompts"
```bash
# Check prompts.yaml exists
ls prompts.yaml

# Check YAML syntax
python -c "import yaml; yaml.safe_load(open('prompts.yaml'))"
```

### "OpenAI library not installed"
```bash
pip install openai>=1.0.0
```

## 📚 Additional Resources

- [OpenAI API Documentation](https://platform.openai.com/docs)
- [LangChain Documentation](https://python.langchain.com/docs)
- [Ollama Documentation](https://ollama.ai/docs)
- [YAML Syntax Guide](https://yaml.org/spec/)

## 🤝 Contributing

When adding new features:
1. Update `prompts.yaml` for new prompts
2. Add provider support in `llm_provider.py` if needed
3. Implement business logic in `llm_service.py`
4. Maintain backward compatibility in `llm_client.py`
5. Update this README with examples
