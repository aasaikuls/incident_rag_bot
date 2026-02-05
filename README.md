# 🎯 Incident Knowledge Base RAG Chatbot

A fully offline, modular Retrieval-Augmented Generation (RAG) chatbot for incident management and knowledge retrieval, similar to ServiceNow. Built with **LangChain**, **ChromaDB**, and **Ollama** for local execution on CPU.

---

## 🌟 Features

- ✅ **100% Offline** - Runs entirely on local machine without external APIs
- 🤖 **Intelligent Filter Detection** - Automatically extracts filters from natural language queries
- 💬 **Conversation Memory** - Maintains context for follow-up questions (last 10 messages)
- 📊 **50K+ Synthetic Incidents** - Realistic ServiceNow-like incident dataset
- 🔍 **Semantic Search** - ChromaDB vector store with metadata filtering
- 🎨 **Interactive UI** - Streamlit-based conversational chat interface
- 🧩 **Modular Architecture** - Clean separation of concerns for easy maintenance

---

## 🏗️ Architecture

```
┌─────────────────┐
│   Streamlit UI  │  (app.py)
└────────┬────────┘
         │
┌────────▼────────────────┐
│  RAG Orchestrator       │  (rag_chatbot.py)
│  - Conversation Memory  │
│  - Workflow Coordinator │
└─────────┬───────────────┘
          │
    ┌─────┴─────┐
    │           │
┌───▼────┐  ┌──▼──────────┐
│ LLM    │  │ Vector Store│
│ Client │  │   Wrapper   │
└───┬────┘  └──┬──────────┘
    │          │
    │      ┌───▼────────┐
    │      │  ChromaDB  │
    │      │  (gte-large)│
    │      └────────────┘
    │
┌───▼────────────┐
│ Ollama LLM     │
│ (llama3.2:3b)  │
└────────────────┘
```

---

## 📋 Prerequisites

### 1. Install Ollama

Download and install Ollama from: https://ollama.ai

### 2. Pull Required Models

```bash
# Embedding model (gte-large)
ollama pull gte-large

# Chat LLM model (llama3.2:3b-instruct)
ollama pull llama3.2:3b-instruct
```

Verify models are installed:
```bash
ollama list
```

You should see:
- `gte-large`
- `llama3.2:3b-instruct`

### 3. Python Requirements

- Python 3.9 or higher
- 8GB+ RAM recommended for handling 50K+ incidents

---

## 🚀 Installation

### 1. Clone/Navigate to Project Directory

```bash
cd incident_rag_bot
```

### 2. Create Virtual Environment (Recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 📊 Usage Workflow

### Step 1: Generate Synthetic Dataset

Generate 50,000 realistic ServiceNow-like incidents:

```bash
python data_generator.py --count 50000
```

**Output:** `data/synthetic_incidents.csv`

**Options:**
- `--count`: Number of incidents to generate (default: 50000)
- `--output`: Output CSV file path (default: data/synthetic_incidents.csv)

**Example:** Generate 100,000 incidents
```bash
python data_generator.py --count 100000
```

**Dataset includes:**
- 5 categories: Network, Database, Authentication, Application, Deployment
- 4 priority levels: P1 (10%), P2 (20%), P3 (40%), P4 (30%)
- 14 different services
- Realistic descriptions, resolutions, and root causes

---

### Step 2: Build ChromaDB Index

Embed incidents and create vector store:

```bash
python embedder.py
```

**This will:**
1. Load incidents from CSV
2. Generate embeddings using Ollama gte-large
3. Store vectors in ChromaDB at `chroma_db/`
4. Process in batches of 1000

**⏱️ Time estimate:** 
- 50K incidents: ~10-20 minutes (depending on CPU)
- 100K incidents: ~20-40 minutes

**Options:**
```bash
# Rebuild existing index
python embedder.py --rebuild

# Use custom CSV path
python embedder.py --csv path/to/custom.csv
```

**Test the index:**
```bash
# Standalone test included in embedder.py
python embedder.py
```

---

### Step 3: Run Chatbot

Launch the Streamlit chat interface:

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

---

## 💬 Example Queries

### Filter Detection Examples

| Query | Detected Filters |
|-------|------------------|
| "Show me critical database incidents" | `priority=P1, category=Database` |
| "What are common network timeout issues?" | `category=Network` |
| "Login failures in authentication service" | `category=Authentication` |
| "High priority deployment problems" | `priority=P2, category=Deployment` |
| "P1 incidents in payment gateway" | `priority=P1, service_name=Payment Gateway` |

### Conversation Memory Examples

**Query 1:** "Show me critical database incidents"
- Response includes P1 database incidents with IDs and resolutions

**Query 2:** "How were these resolved?" (Follow-up)
- Uses conversation context to understand "these" refers to previous incidents
- Provides resolution steps from those specific incidents

**Query 3:** "What about network issues?" (Topic change)
- Maintains context but shifts to new topic
- Still remembers previous conversation

---

## 🎨 Chat Interface Features

### Main Chat
- 💬 **Conversational Input** - Natural language queries
- 🔄 **Streaming Responses** - Real-time response generation
- 📋 **Retrieved Incidents** - Expandable list of source incidents
- 🔍 **Filter Transparency** - Shows applied filters for each query

### Sidebar
- 🗑️ **Clear Conversation** - Reset chat history
- 📊 **Statistics** - Message count and exchanges
- ℹ️ **About** - Model info and capabilities

### Welcome Message
First-time users see a helpful welcome message explaining:
- What the chatbot can do
- Available filters and categories
- Example queries to try

---

## 🧪 Testing Individual Components

Each module can be tested independently:

### Test Data Generator
```bash
python data_generator.py --count 1000
```

### Test Embedder
```bash
python embedder.py
# Runs sample similarity search
```

### Test Vector Store
```bash
python vector_store.py
# Tests basic search, filtered search, multi-filter search
```

### Test LLM Client

**Run default tests:**
```bash
python llm_client.py
```

**Test with custom prompts:**
```bash
# Simple chat test
python llm_client.py --prompt "What is the capital of France?"

# Test filter extraction
python llm_client.py --prompt "Show me critical database incidents" --mode filter

# Use API provider instead of LangChain (shows token usage)
python llm_client.py --prompt "Hello world" --provider-type api

# Test with OpenAI (requires OPENAI_API_KEY) - displays tokens and estimated cost
python llm_client.py --prompt "Tell me a joke" --provider-type api --provider openai --model gpt-4o-mini

# Creative mode with higher temperature
python llm_client.py --prompt "Write a short poem" --temperature 0.8

# Custom model
python llm_client.py --prompt "Hello" --model llama3.2:1b
```

**Token Usage Tracking:**
When using API providers (Ollama, OpenAI, Azure), the tool automatically displays:
- 📊 Prompt tokens - tokens in your input
- 📊 Completion tokens - tokens in LLM response  
- 📊 Total tokens - sum of both
- 💰 Estimated cost - for OpenAI models

Example output:
```
💬 Response:
Hello! How can I help you today?

📊 Token Usage:
   Prompt tokens: 15
   Completion tokens: 8
   Total tokens: 23
   Estimated cost: $0.000007
```

**Available modes:**
- `chat` (default) - Simple conversational prompt/response
- `filter` - Extract incident filters from query
- `test` - Run predefined test queries

**All options:**
```bash
python llm_client.py --help
```

### Test RAG Orchestrator
```bash
python rag_chatbot.py
# Runs full RAG pipeline with test queries
```

---

## 📁 Project Structure

```
incident_rag_bot/
│
├── data/
│   └── synthetic_incidents.csv      # Generated incident data
│
├── chroma_db/                        # ChromaDB vector store (auto-created)
│
├── data_generator.py                 # Synthetic data generator
├── embedder.py                       # Embedding pipeline
├── vector_store.py                   # ChromaDB wrapper
├── llm_client.py                     # Ollama LLM interface
├── rag_chatbot.py                    # RAG orchestrator
├── app.py                            # Streamlit UI
│
├── requirements.txt                  # Python dependencies
├── .gitignore                        # Git ignore rules
└── README.md                         # This file
```

---

## 🔧 Configuration

### Adjustable Parameters

**In `embedder.py`:**
```python
BATCH_SIZE = 1000          # Embedding batch size
CHROMA_PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "incidents"
```

**In `vector_store.py`:**
```python
# Default search results
k = 5  # Number of similar incidents to retrieve
```

**In `llm_client.py`:**
```python
# LLM temperature
temperature = 0.1  # Lower = more focused, Higher = more creative
```

**In `rag_chatbot.py`:**
```python
max_history = 10   # Conversation memory (last N messages)
```

---

## 🐛 Troubleshooting

### Issue: "ChromaDB index not found"

**Solution:**
```bash
# Make sure you've built the index
python embedder.py
```

---

### Issue: "Ollama connection error"

**Solution:**
1. Check Ollama is running:
   ```bash
   ollama list
   ```

2. Verify models are pulled:
   ```bash
   ollama pull gte-large
   ollama pull llama3.2:3b-instruct
   ```

3. Test Ollama directly:
   ```bash
   ollama run llama3.2:3b-instruct "Hello"
   ```

---

### Issue: "Out of memory during embedding"

**Solution:**
1. Reduce batch size in `embedder.py`:
   ```python
   BATCH_SIZE = 500  # Reduced from 1000
   ```

2. Generate fewer incidents:
   ```bash
   python data_generator.py --count 10000
   ```

---

### Issue: "Slow response times"

**Possible causes:**
1. **Large dataset** - More incidents = longer search time
2. **CPU constraints** - Embedding generation is CPU-intensive
3. **Model size** - llama3.2:3b is lightweight, but still requires compute

**Solutions:**
- Reduce `k` value in vector_store.py (retrieve fewer incidents)
- Use smaller incident dataset
- Upgrade to faster CPU or add GPU support (requires Ollama GPU setup)

---

### Issue: "Filter extraction not working"

**Solution:**
The system uses simple prompt engineering. If filters aren't detected:
1. Try more explicit language:
   - Instead of: "urgent issues"
   - Try: "P1 priority incidents"

2. Check LLM response in console logs

3. The system automatically falls back to pure semantic search if filter extraction fails

---

## 🔒 Data Privacy

- ✅ **100% Local** - No data sent to external APIs
- ✅ **Offline** - Works without internet after setup
- ✅ **Private** - All processing happens on your machine

---

## 🚀 Scaling to Millions

Current setup handles 50K-100K incidents efficiently. To scale to millions:

### 1. Use Larger Batch Processing
```python
# In embedder.py
BATCH_SIZE = 5000  # Increase batch size
```

### 2. Parallel Processing
```python
# Use multiprocessing for data generation
from multiprocessing import Pool
```

### 3. Distributed ChromaDB
Consider ChromaDB client-server mode for very large datasets

### 4. Optimize Vector Search
```python
# Add HNSW parameters in ChromaDB
collection.modify(hnsw_space="cosine", hnsw_ef=100)
```

---

## 📚 Technology Stack

| Component | Technology |
|-----------|------------|
| **Embeddings** | Ollama gte-large |
| **LLM** | Ollama llama3.2:3b-instruct |
| **Vector DB** | ChromaDB |
| **Framework** | LangChain |
| **UI** | Streamlit |
| **Data Gen** | Faker, Pandas |
| **Language** | Python 3.9+ |

---

## 🎯 Use Cases

- 🔍 **Incident Search** - Find similar past incidents
- 💡 **Resolution Recommendations** - Get resolution steps from historical data
- 📊 **Pattern Analysis** - Identify common issues and root causes
- 🎓 **Knowledge Transfer** - Learn from past incident resolutions
- 🤖 **Automated Triage** - Suggest category and priority for new incidents

---

## 🛠️ Customization

### Add New Categories

Edit `data_generator.py`:
```python
CATEGORIES = {
    "Network": [...],
    "Database": [...],
    "YourNewCategory": ["Subcategory1", "Subcategory2"]
}
```

### Change LLM Model

Edit `llm_client.py`:
```python
self.llm = ChatOllama(model="your-model-name", temperature=0.1)
```

### Modify Filter Detection

Edit system prompt in `llm_client.py` → `extract_filters()` method

### Customize UI Theme

Edit `app.py`:
```python
st.set_page_config(
    page_title="Your Title",
    page_icon="🎯",
    layout="wide"
)
```

---

## 📝 License

This project is provided as-is for educational and commercial use.

---

## 🤝 Contributing

Contributions welcome! Areas for improvement:
- Multi-language support
- Advanced analytics dashboard
- Export conversation history
- Batch query processing
- REST API wrapper

---

## 📧 Support

For issues or questions:
1. Check troubleshooting section above
2. Review component test outputs
3. Verify Ollama models are properly installed
4. Check console logs for detailed error messages

---

## 🎉 Quick Start Summary

```bash
# 1. Pull Ollama models
ollama pull gte-large
ollama pull llama3.2:3b-instruct

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate data
python data_generator.py --count 50000

# 4. Build index
python embedder.py

# 5. Run chatbot
streamlit run app.py
```

**That's it! 🚀 Start chatting with your incident knowledge base!**

---

Built with ❤️ using LangChain, ChromaDB, and Ollama
