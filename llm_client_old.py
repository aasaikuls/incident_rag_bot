"""
LLM Client for Filter Extraction and Answer Generation

Uses Ollama llm models for intelligent query processing.
"""

import json
import logging
import sys
import os
from typing import Optional, Dict, List
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    OpenAI = None

# Configure logging with UTF-8 encoding
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
for handler in logging.root.handlers:
    handler.setStream(sys.stdout)
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')

logger = logging.getLogger(__name__)

LANGUAGE_MODEL = "llama3.2:3b"

# LLM Provider configurations
PROVIDER_CONFIGS = {
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "api_key": "ollama",  # Ollama doesn't need real API key
        "default_model": "llama3.2:3b"
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "api_key": os.getenv("OPENAI_API_KEY", ""),
        "default_model": "gpt-4o-mini"
    },
    "azure": {
        "base_url": os.getenv("AZURE_OPENAI_ENDPOINT", ""),
        "api_key": os.getenv("AZURE_OPENAI_API_KEY", ""),
        "default_model": "gpt-4"
    }
}

class LLMClient:
    """Client for interacting with Ollama LLM using LangChain"""
    
    def __init__(self, model=LANGUAGE_MODEL):
        """
        Initialize LLM client
        
        Args:
            model: Ollama model name
        """
        self.model = model
        self.llm = ChatOllama(model=model, temperature=0.1)


class LLMClientAPI:
    """API-based LLM client supporting multiple providers (Ollama, OpenAI, Azure, etc.)"""
    
    def __init__(self, 
                 provider: str = "ollama",
                 model: Optional[str] = None,
                 base_url: Optional[str] = None,
                 api_key: Optional[str] = None,
                 temperature: float = 0.1):
        """
        Initialize API-based LLM client
        
        Args:
            provider: Provider name ("ollama", "openai", "azure", or "custom")
            model: Model name (uses provider default if not specified)
            base_url: Custom API base URL (overrides provider default)
            api_key: API key (overrides provider default)
            temperature: Sampling temperature (0.0 to 1.0)
        
        Examples:
            # Ollama (default)
            client = LLMClientAPI()
            
            # OpenAI
            client = LLMClientAPI(provider="openai", model="gpt-4o-mini")
            
            # Custom OpenAI-compatible API
            client = LLMClientAPI(
                provider="custom",
                base_url="https://api.custom-provider.com/v1",
                api_key="your-api-key",
                model="custom-model-name"
            )
        """
        if not OPENAI_AVAILABLE:
            raise ImportError(
                "OpenAI library not installed. Install with: pip install openai"
            )
        
        self.provider = provider
        self.temperature = temperature
        
        # Get configuration
        if provider in PROVIDER_CONFIGS:
            config = PROVIDER_CONFIGS[provider]
            self.base_url = base_url or config["base_url"]
            self.api_key = api_key or config["api_key"]
            self.model = model or config["default_model"]
        else:
            # Custom provider
            if not base_url or not model:
                raise ValueError(
                    "For custom provider, base_url and model must be specified"
                )
            self.base_url = base_url
            self.api_key = api_key or "dummy-key"
            self.model = model
        
        # Initialize OpenAI client
        self.client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key
        )
        
        logger.info(f"🔌 LLM API Client initialized")
        logger.info(f"   Provider: {self.provider}")
        logger.info(f"   Model: {self.model}")
        logger.info(f"   Base URL: {self.base_url}")
    
    def _call_llm(self, messages: List[Dict[str, str]]) -> str:
        """
        Call LLM API with messages
        
        Args:
            messages: List of message dicts with 'role' and 'content'
        
        Returns:
            Response content as string
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"❌ LLM API call failed: {e}")
            raise
    
    def extract_filters(self, query: str) -> Dict:
        """
        Extract metadata filters from natural language query
        
        Args:
            query: User query string
        
        Returns:
            Dict with filters (empty dict if no filters detected or on error)
            Example: {"priority": "P1", "category": "Database"}
        """
        
        system_prompt = """You are an expert at analyzing incident management queries and extracting filter criteria.

Your task: Extract filtering parameters from user queries for incident search.

Available filters:
- priority: P1 (critical), P2 (high), P3 (medium), P4 (low)
- category: Network, Database, Authentication, Application, Deployment
- service_name: any mentioned service name

Mapping rules:
- "critical", "urgent", "severe" → priority: P1
- "high priority", "important" → priority: P2
- "medium priority", "moderate" → priority: P3
- "low priority", "minor" → priority: P4
- "database", "DB", "sql" → category: Database
- "network", "firewall", "DNS", "VPN" → category: Network
- "auth", "login", "SSO", "authentication" → category: Authentication
- "application", "app", "API" → category: Application
- "deployment", "release", "build" → category: Deployment

Output format (JSON only, no other text):
{
  "priority": "P1" or null,
  "category": "Database" or null,
  "service_name": "Service Name" or null
}

If no filters detected, return:
{
  "priority": null,
  "category": null,
  "service_name": null
}

Examples:

Query: "Show me critical database incidents"
Output: {"priority": "P1", "category": "Database", "service_name": null}

Query: "Login failures in authentication service"
Output: {"priority": null, "category": "Authentication", "service_name": "authentication service"}

Query: "What are common network issues?"
Output: {"priority": null, "category": "Network", "service_name": null}

Query: "Tell me about incident resolution"
Output: {"priority": null, "category": null, "service_name": null}

Remember: Only output valid JSON, nothing else."""

        try:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Query: {query}"}
            ]
            
            response_content = self._call_llm(messages)
            content = response_content.strip()
            
            # Try to extract JSON from response
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()
            
            # Parse JSON
            filters = json.loads(content)
            
            # Clean up null values and empty strings
            cleaned_filters = {
                k: v for k, v in filters.items()
                if v is not None and v != "" and v != "null"
            }
            
            return cleaned_filters
            
        except (json.JSONDecodeError, Exception) as e:
            logger.warning(f"⚠️  Filter extraction failed: {e}")
            logger.info("   Proceeding with semantic search only")
            return {}
    
    def generate_answer(self, query: str, context: str, 
                       chat_history: List[Dict], applied_filters: Dict) -> str:
        """
        Generate answer based on retrieved incidents and conversation history
        
        Args:
            query: User query
            context: Retrieved incident documents formatted as text
            chat_history: List of previous conversation messages (last 10)
            applied_filters: Dict of filters that were applied
        
        Returns:
            Generated answer as markdown string
        """
        
        system_prompt = """You are an expert Incident Management Assistant specializing in ServiceNow-like incident analysis.

Your role:
1. Answer questions ONLY using the retrieved incident data provided
2. Provide similar incident IDs when relevant
3. Suggest resolution steps based on past incidents
4. Identify common patterns and root causes
5. Be concise and actionable

Response format (Markdown):
- Start with a direct answer to the user's question
- List relevant incident IDs with brief summaries
- Provide resolution recommendations based on past incidents
- Mention common root causes if applicable

Guidelines:
- Use bullet points for clarity
- Reference specific incident IDs (e.g., INC0001234)
- Focus on actionable insights
- If no relevant incidents found, say so clearly
- Consider conversation history for context
- Acknowledge applied filters when relevant

Example response format:

Based on the retrieved incidents, here's what I found:

**Similar Incidents:**
- **INC0001234** - Database timeout in Payment Gateway (P1)
- **INC0005678** - Connection pool exhaustion in Order Service (P2)

**Common Resolution Steps:**
1. Increase database connection pool size
2. Optimize slow queries and rebuild indexes
3. Kill long-running queries if necessary

**Root Causes Identified:**
- Missing indexes on frequently queried tables
- Connection pool configuration too low
- Unoptimized queries with full table scans

**Recommendation:** Monitor connection pool utilization and apply query optimizations."""

        # Format context
        context_text = self._format_context(context)
        
        # Format chat history
        history_text = self._format_chat_history(chat_history)
        
        # Build user message
        user_message = f"""Conversation History:
{history_text}

Retrieved Incidents:
{context_text}

Applied Filters: {applied_filters if applied_filters else "None (semantic search only)"}

Current Query: {query}

Please provide a helpful response based on the retrieved incidents."""

        try:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ]
            
            response_content = self._call_llm(messages)
            return response_content.strip()
            
        except Exception as e:
            return f"⚠️ Error generating response: {e}"
    
    def _format_context(self, documents):
        """Format retrieved documents for LLM context"""
        
        if not documents:
            return "No incidents found matching the query."
        
        context = []
        
        for i, doc in enumerate(documents, 1):
            metadata = doc.metadata
            
            incident_text = f"""
Incident {i}:
- ID: {metadata.get('incident_id', 'N/A')}
- Category: {metadata.get('category', 'N/A')} - {metadata.get('subcategory', 'N/A')}
- Priority: {metadata.get('priority', 'N/A')}
- Service: {metadata.get('service_name', 'N/A')}
- Assignment: {metadata.get('assignment_group', 'N/A')}
- Resolution: {metadata.get('resolution_notes', 'N/A')}
- Root Cause: {metadata.get('root_cause', 'N/A')}
"""
            context.append(incident_text)
        
        return "\n".join(context)
    
    def _format_chat_history(self, chat_history):
        """Format chat history for context"""
        
        if not chat_history:
            return "No previous conversation."
        
        history = []
        for msg in chat_history[-10:]:  # Last 10 messages only
            role = msg.get("role", "user")
            content = msg.get("content", "")
            history.append(f"{role.upper()}: {content[:150]}...")  # Truncate long messages
        
        return "\n".join(history)
    
    
    def extract_filters(self, query):
        """
        Extract metadata filters from natural language query
        
        Args:
            query: User query string
        
        Returns:
            Dict with filters (empty dict if no filters detected or on error)
            Example: {"priority": "P1", "category": "Database"}
        """
        
        system_prompt = """You are an expert at analyzing incident management queries and extracting filter criteria.

Your task: Extract filtering parameters from user queries for incident search.

Available filters:
- priority: P1 (critical), P2 (high), P3 (medium), P4 (low)
- category: Network, Database, Authentication, Application, Deployment
- service_name: any mentioned service name

Mapping rules:
- "critical", "urgent", "severe" → priority: P1
- "high priority", "important" → priority: P2
- "medium priority", "moderate" → priority: P3
- "low priority", "minor" → priority: P4
- "database", "DB", "sql" → category: Database
- "network", "firewall", "DNS", "VPN" → category: Network
- "auth", "login", "SSO", "authentication" → category: Authentication
- "application", "app", "API" → category: Application
- "deployment", "release", "build" → category: Deployment

Output format (JSON only, no other text):
{
  "priority": "P1" or null,
  "category": "Database" or null,
  "service_name": "Service Name" or null
}

If no filters detected, return:
{
  "priority": null,
  "category": null,
  "service_name": null
}

Examples:

Query: "Show me critical database incidents"
Output: {"priority": "P1", "category": "Database", "service_name": null}

Query: "Login failures in authentication service"
Output: {"priority": null, "category": "Authentication", "service_name": "authentication service"}

Query: "What are common network issues?"
Output: {"priority": null, "category": "Network", "service_name": null}

Query: "Tell me about incident resolution"
Output: {"priority": null, "category": null, "service_name": null}

Remember: Only output valid JSON, nothing else."""

        try:
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=f"Query: {query}")
            ]
            
            response = self.llm.invoke(messages)
            content = response.content.strip()
            
            # Try to extract JSON from response
            # Handle cases where LLM adds markdown code blocks
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()
            
            # Parse JSON
            filters = json.loads(content)
            
            # Clean up null values and empty strings
            cleaned_filters = {
                k: v for k, v in filters.items()
                if v is not None and v != "" and v != "null"
            }
            
            return cleaned_filters
            
        except (json.JSONDecodeError, Exception) as e:
            # Fallback: return empty dict for pure semantic search
            logger.warning(f"⚠️  Filter extraction failed: {e}")
            logger.info("   Proceeding with semantic search only")
            return {}
    
    def generate_answer(self, query, context, chat_history, applied_filters):
        """
        Generate answer based on retrieved incidents and conversation history
        
        Args:
            query: User query
            context: Retrieved incident documents formatted as text
            chat_history: List of previous conversation messages (last 10)
            applied_filters: Dict of filters that were applied
        
        Returns:
            Generated answer as markdown string
        """
        
        system_prompt = """You are an expert Incident Management Assistant specializing in ServiceNow-like incident analysis.

Your role:
1. Answer questions ONLY using the retrieved incident data provided
2. Provide similar incident IDs when relevant
3. Suggest resolution steps based on past incidents
4. Identify common patterns and root causes
5. Be concise and actionable

Response format (Markdown):
- Start with a direct answer to the user's question
- List relevant incident IDs with brief summaries
- Provide resolution recommendations based on past incidents
- Mention common root causes if applicable

Guidelines:
- Use bullet points for clarity
- Reference specific incident IDs (e.g., INC0001234)
- Focus on actionable insights
- If no relevant incidents found, say so clearly
- Consider conversation history for context
- Acknowledge applied filters when relevant

Example response format:

Based on the retrieved incidents, here's what I found:

**Similar Incidents:**
- **INC0001234** - Database timeout in Payment Gateway (P1)
- **INC0005678** - Connection pool exhaustion in Order Service (P2)

**Common Resolution Steps:**
1. Increase database connection pool size
2. Optimize slow queries and rebuild indexes
3. Kill long-running queries if necessary

**Root Causes Identified:**
- Missing indexes on frequently queried tables
- Connection pool configuration too low
- Unoptimized queries with full table scans

**Recommendation:** Monitor connection pool utilization and apply query optimizations."""

        # Format context
        context_text = self._format_context(context)
        
        # Format chat history
        history_text = self._format_chat_history(chat_history)
        
        # Build user message
        user_message = f"""Conversation History:
{history_text}

Retrieved Incidents:
{context_text}

Applied Filters: {applied_filters if applied_filters else "None (semantic search only)"}

Current Query: {query}

Please provide a helpful response based on the retrieved incidents."""

        try:
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_message)
            ]
            
            response = self.llm.invoke(messages)
            return response.content.strip()
            
        except Exception as e:
            return f"⚠️ Error generating response: {e}"
    
    def _format_context(self, documents):
        """Format retrieved documents for LLM context"""
        
        if not documents:
            return "No incidents found matching the query."
        
        context = []
        
        for i, doc in enumerate(documents, 1):
            metadata = doc.metadata
            
            incident_text = f"""
Incident {i}:
- ID: {metadata.get('incident_id', 'N/A')}
- Category: {metadata.get('category', 'N/A')} - {metadata.get('subcategory', 'N/A')}
- Priority: {metadata.get('priority', 'N/A')}
- Service: {metadata.get('service_name', 'N/A')}
- Assignment: {metadata.get('assignment_group', 'N/A')}
- Resolution: {metadata.get('resolution_notes', 'N/A')}
- Root Cause: {metadata.get('root_cause', 'N/A')}
"""
            context.append(incident_text)
        
        return "\n".join(context)
    
    def _format_chat_history(self, chat_history):
        """Format chat history for context"""
        
        if not chat_history:
            return "No previous conversation."
        
        history = []
        for msg in chat_history[-10:]:  # Last 10 messages only
            role = msg.get("role", "user")
            content = msg.get("content", "")
            history.append(f"{role.upper()}: {content[:150]}...")  # Truncate long messages
        
        return "\n".join(history)


def main():
    """Test LLM client functionality"""
    
    logger.info("🧪 Testing LLM Clients\n")
    
    # Test which implementation to use
    test_api = OPENAI_AVAILABLE
    
    if test_api:
        logger.info("="*60)
        logger.info("Testing LLMClientAPI (API-based)")
        logger.info("="*60)
        
        # Test with Ollama via API
        try:
            client = LLMClientAPI(provider="ollama")
            
            logger.info("\nTest 1: Filter Extraction")
            test_query = "Show me critical database incidents"
            logger.info(f"Query: '{test_query}'")
            filters = client.extract_filters(test_query)
            logger.info(f"Extracted filters: {filters}")
            
            logger.info("\n✅ LLMClientAPI tests completed")
            
        except Exception as e:
            logger.error(f"❌ LLMClientAPI test failed: {e}")
            logger.info("Falling back to LangChain client...")
            test_api = False
    
    if not test_api:
        logger.info("="*60)
        logger.info("Testing LLMClient (LangChain-based)")
        logger.info("="*60)
        
        client = LLMClient()
    
    logger.info("="*60)
    logger.info("Test 1: Filter Extraction")
    logger.info("="*60)
    
    test_queries = [
        "Show me critical database incidents",
        "What are common network timeout issues?",
        "Login failures in authentication service",
        "Tell me about incident resolution strategies",
        "High priority deployment problems",
        "P1 incidents in payment gateway"
    ]
    
    for query in test_queries:
        logger.info(f"\nQuery: '{query}'")
        filters = client.extract_filters(query)
        logger.info(f"Extracted filters: {filters}")
    
    logger.info("\n" + "="*60)
    logger.info("Test 2: Answer Generation")
    logger.info("="*60)
    
    # Mock context
    mock_context = """
Incident 1:
- ID: INC0001234
- Category: Database - Connection Timeout
- Priority: P1
- Service: Payment Gateway
- Resolution: Increased connection pool size, optimized queries
- Root Cause: Missing database index causing slow queries

Incident 2:
- ID: INC0005678
- Category: Database - Connection Pool
- Priority: P2
- Service: Order Service
- Resolution: Restarted database instance, cleared connections
- Root Cause: Connection leak in application code
"""
    
    query = "How were database timeout issues resolved?"
    chat_history = []
    applied_filters = {"category": "Database"}
    
    logger.info(f"\nQuery: '{query}'")
    logger.info(f"Applied filters: {applied_filters}")
    logger.info("\nGenerating answer...\n")
    
    # Note: This will call the actual LLM
    # Uncomment to test (requires Ollama running)
    # answer = client.generate_answer(query, mock_context, chat_history, applied_filters)
    # logger.info(answer)
    
    logger.info("✅ LLM client tests completed")
    logger.info("   (Uncomment generate_answer call to test with live LLM)")


if __name__ == "__main__":
    main()
