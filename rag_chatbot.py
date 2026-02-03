"""
RAG Chatbot Orchestrator

Coordinates the entire RAG workflow with conversation memory.
"""

from vector_store import VectorStore
from llm_client import LLMClient


class RAGChatbot:
    """Main orchestrator for RAG chatbot with conversation memory"""
    
    def __init__(self):
        """Initialize RAG chatbot components"""
        
        print("🤖 Initializing RAG Chatbot...")
        
        # Initialize components
        self.vector_store = VectorStore()
        self.llm_client = LLMClient()
        
        # Conversation memory (last 10 messages)
        self.chat_history = []
        self.max_history = 10
        
        # Load vector store
        try:
            self.vector_store.load_index()
            print("✅ RAG Chatbot ready!")
        except FileNotFoundError as e:
            print(f"❌ Error: {e}")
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
        
        print(f"\n💬 Processing query: '{query}'")
        
        # Step 1: Extract filters from query
        print("🔍 Extracting filters...")
        filters = self.llm_client.extract_filters(query)
        
        if filters:
            print(f"   ✅ Filters detected: {filters}")
        else:
            print("   ℹ️  No filters detected - using semantic search")
        
        # Step 2: Search vector store
        print("📊 Searching incident database...")
        documents = self.vector_store.search(
            query=query,
            k=5,
            filters=filters
        )
        
        print(f"   ✅ Retrieved {len(documents)} incidents")
        
        # Extract incident IDs
        incident_ids = [doc.metadata.get('incident_id', 'N/A') for doc in documents]
        
        # Step 3: Generate answer using LLM
        print("💡 Generating response...")
        answer = self.llm_client.generate_answer(
            query=query,
            context=documents,
            chat_history=self.chat_history,
            applied_filters=filters
        )
        
        print("   ✅ Response generated")
        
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
        print("🗑️  Conversation history cleared")
    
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
    
    print("🧪 Testing RAG Chatbot\n")
    
    try:
        # Initialize chatbot
        chatbot = RAGChatbot()
        
        print("\n" + "="*60)
        print("Interactive Test")
        print("="*60)
        
        # Test queries
        test_queries = [
            "Show me critical database incidents",
            "How were these incidents resolved?",  # Follow-up using context
            "What about network timeout issues?",
            "Tell me about authentication failures"
        ]
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n{'='*60}")
            print(f"Query {i}: {query}")
            print("="*60)
            
            response = chatbot.chat(query)
            
            print(f"\n📋 Applied Filters: {response['applied_filters']}")
            print(f"🔖 Retrieved Incidents: {', '.join(response['retrieved_incidents'][:3])}...")
            print(f"\n💬 Response:\n")
            print(response['answer'])
            print()
        
        # Display conversation history
        print("\n" + "="*60)
        print("Conversation History")
        print("="*60)
        
        history = chatbot.get_history()
        print(f"\nTotal messages: {len(history)}")
        print(f"Exchanges: {len(history) // 2}")
        
        for msg in history:
            print(f"\n{msg['role'].upper()}: {msg['content'][:100]}...")
        
        print("\n✅ RAG Chatbot test completed")
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("\nPlease ensure you have:")
        print("1. Generated synthetic data: python data_generator.py")
        print("2. Built ChromaDB index: python embedder.py")


if __name__ == "__main__":
    main()
