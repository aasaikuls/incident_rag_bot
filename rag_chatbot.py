"""
RAG Chatbot Orchestrator

Coordinates the entire RAG workflow with conversation memory.
"""

import logging
import sys
from vector_store import VectorStore
from llm_client import LLMClient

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


class RAGChatbot:
    """Main orchestrator for RAG chatbot with conversation memory"""
    
    def __init__(self):
        """Initialize RAG chatbot components"""
        
        logger.info("🤖 Initializing RAG Chatbot...")
        
        # Initialize components
        self.vector_store = VectorStore()
        self.llm_client = LLMClient()
        
        # Conversation memory (last 10 messages)
        self.chat_history = []
        self.max_history = 10
        
        # Load vector store
        try:
            self.vector_store.load_index()
            logger.info("✅ RAG Chatbot ready!")
        except FileNotFoundError as e:
            logger.error(f"❌ Error: {e}")
            raise
    
    def chat(self, query):
        """
        Process user query through full RAG pipeline
        
        Args:
            query: User query string
        
        Returns:
            Dict with:
                - answer: Generated response
                - applied_filters: Filters that were applied
                - retrieved_incidents: List of incident IDs
        """
        
        logger.info(f"\n💬 Processing query: '{query}'")
        
        # Step 1: Extract filters from query
        logger.info("🔍 Extracting filters...")
        filters = self.llm_client.extract_filters(query)
        
        if filters:
            logger.info(f"   ✅ Filters detected: {filters}")
        else:
            logger.info("   ℹ️  No filters detected - using semantic search")
        
        # Step 2: Search vector store
        logger.info("📊 Searching incident database...")
        documents = self.vector_store.search(
            query=query,
            k=5,
            filters=filters
        )
        
        logger.info(f"   ✅ Retrieved {len(documents)} incidents")
        
        # Extract incident IDs
        incident_ids = [doc.metadata.get('incident_id', 'N/A') for doc in documents]
        
        # Step 3: Generate answer using LLM
        logger.info("💡 Generating response...")
        answer = self.llm_client.generate_answer(
            query=query,
            context=documents,
            chat_history=self.chat_history,
            applied_filters=filters
        )
        
        logger.info("   ✅ Response generated")
        
        # Step 4: Update conversation history
        self._update_history(query, answer)
        
        # Return structured response
        return {
            "answer": answer,
            "applied_filters": filters,
            "retrieved_incidents": incident_ids
        }
    
    def _update_history(self, query, answer):
        """
        Update conversation history (maintain last 10 messages)
        
        Args:
            query: User query
            answer: Bot response
        """
        
        # Add user message
        self.chat_history.append({
            "role": "user",
            "content": query
        })
        
        # Add assistant message
        self.chat_history.append({
            "role": "assistant",
            "content": answer
        })
        
        # Trim to last 10 messages (5 exchanges)
        if len(self.chat_history) > self.max_history:
            self.chat_history = self.chat_history[-self.max_history:]
    
    def get_history(self):
        """Get conversation history"""
        return self.chat_history.copy()
    
    def clear_history(self):
        """Clear conversation history"""
        self.chat_history = []
        logger.info("🗑️  Conversation history cleared")
    
    def get_incident_details(self, incident_id):
        """
        Get detailed information about a specific incident
        
        Args:
            incident_id: Incident ID (e.g., "INC0001234")
        
        Returns:
            Dict with incident details or None
        """
        
        doc = self.vector_store.get_incident_by_id(incident_id)
        
        if doc:
            return {
                "incident_id": doc.metadata.get('incident_id'),
                "category": doc.metadata.get('category'),
                "subcategory": doc.metadata.get('subcategory'),
                "priority": doc.metadata.get('priority'),
                "service_name": doc.metadata.get('service_name'),
                "assignment_group": doc.metadata.get('assignment_group'),
                "resolution_notes": doc.metadata.get('resolution_notes'),
                "root_cause": doc.metadata.get('root_cause'),
                "created_date": doc.metadata.get('created_date'),
                "resolved_date": doc.metadata.get('resolved_date'),
                "content": doc.page_content
            }
        
        return None


def main():
    """Test RAG chatbot functionality"""
    
    logger.info("🧪 Testing RAG Chatbot\n")
    
    try:
        # Initialize chatbot
        chatbot = RAGChatbot()
        
        logger.info("\n" + "="*60)
        logger.info("Interactive Test")
        logger.info("="*60)
        
        # Test queries
        test_queries = [
            "Show me critical database incidents",
            "How were these incidents resolved?",  # Follow-up using context
            "What about network timeout issues?",
            "Tell me about authentication failures"
        ]
        
        for i, query in enumerate(test_queries, 1):
            logger.info(f"\n{'='*60}")
            logger.info(f"Query {i}: {query}")
            logger.info("="*60)
            
            response = chatbot.chat(query)
            
            logger.info(f"\n📋 Applied Filters: {response['applied_filters']}")
            logger.info(f"🔖 Retrieved Incidents: {', '.join(response['retrieved_incidents'][:3])}...")
            logger.info(f"\n💬 Response:\n")
            logger.info(response['answer'])
            logger.info("")
        
        # Display conversation history
        logger.info("\n" + "="*60)
        logger.info("Conversation History")
        logger.info("="*60)
        
        history = chatbot.get_history()
        logger.info(f"\nTotal messages: {len(history)}")
        logger.info(f"Exchanges: {len(history) // 2}")
        
        for msg in history:
            logger.info(f"\n{msg['role'].upper()}: {msg['content'][:100]}...")
        
        logger.info("\n✅ RAG Chatbot test completed")
        
    except FileNotFoundError as e:
        logger.error(f"\n❌ Error: {e}")
        logger.info("\nPlease ensure you have:")
        logger.info("1. Generated synthetic data: python data_generator.py")
        logger.info("2. Built ChromaDB index: python embedder.py")


if __name__ == "__main__":
    main()
