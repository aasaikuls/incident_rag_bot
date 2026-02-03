"""
LLM Client for Filter Extraction and Answer Generation

Uses Ollama llm models for intelligent query processing.
"""

import json
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

LANGUAGE_MODEL = "llama3.2:3b"

class LLMClient:
    """Client for interacting with Ollama LLM"""
    
    def __init__(self, model=LANGUAGE_MODEL):
        """
        Initialize LLM client
        
        Args:
            model: Ollama model name
        """
        self.model = model
        self.llm = ChatOllama(model=model, temperature=0.1)
    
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
            print(f"⚠️  Filter extraction failed: {e}")
            print("   Proceeding with semantic search only")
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
    
    print("🧪 Testing LLM Client\n")
    
    client = LLMClient()
    
    print("="*60)
    print("Test 1: Filter Extraction")
    print("="*60)
    
    test_queries = [
        "Show me critical database incidents",
        "What are common network timeout issues?",
        "Login failures in authentication service",
        "Tell me about incident resolution strategies",
        "High priority deployment problems",
        "P1 incidents in payment gateway"
    ]
    
    for query in test_queries:
        print(f"\nQuery: '{query}'")
        filters = client.extract_filters(query)
        print(f"Extracted filters: {filters}")
    
    print("\n" + "="*60)
    print("Test 2: Answer Generation")
    print("="*60)
    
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
    
    print(f"\nQuery: '{query}'")
    print(f"Applied filters: {applied_filters}")
    print("\nGenerating answer...\n")
    
    # Note: This will call the actual LLM
    # Uncomment to test (requires Ollama running)
    # answer = client.generate_answer(query, mock_context, chat_history, applied_filters)
    # print(answer)
    
    print("✅ LLM client tests completed")
    print("   (Uncomment generate_answer call to test with live LLM)")


if __name__ == "__main__":
    main()
