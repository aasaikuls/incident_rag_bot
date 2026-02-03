"""
Vector Store Wrapper for ChromaDB

Provides high-level interface for similarity search with metadata filtering.
"""

from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
import os


CHROMA_PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "incidents"
EMBEDDING_MODEL = "qllama/bge-small-en-v1.5"

class VectorStore:
    """Wrapper class for ChromaDB vector store operations"""
    
    def __init__(self):
        """Initialize vector store"""
        self.vectorstore = None
        self.embeddings = None
    
    def load_index(self):
        """Load persisted ChromaDB index"""
        
        if not os.path.exists(CHROMA_PERSIST_DIR):
            raise FileNotFoundError(
                f"ChromaDB index not found at {CHROMA_PERSIST_DIR}. "
                "Please run embedder.py to build the index first."
            )
        
        print(f"📂 Loading ChromaDB index from: {CHROMA_PERSIST_DIR}")
        
        # Initialize embeddings
        self.embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
        
        # Load vectorstore
        self.vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=CHROMA_PERSIST_DIR
        )
        
        print("✅ Vector store loaded successfully")
        
        return self
    
    def search(self, query, k=5, filters=None):
        """
        Perform similarity search with optional metadata filtering
        
        Args:
            query: Search query string
            k: Number of results to return (default: 5)
            filters: Dict of metadata filters (e.g., {"priority": "P1", "category": "Database"})
        
        Returns:
            List of documents with metadata
        """
        
        if self.vectorstore is None:
            raise RuntimeError("Vector store not loaded. Call load_index() first.")
        
        # Convert filters to ChromaDB where clause
        where_clause = None
        
        if filters:
            where_clause = self._build_where_clause(filters)
        
        # Perform similarity search
        if where_clause:
            results = self.vectorstore.similarity_search(
                query,
                k=k,
                filter=where_clause
            )
        else:
            results = self.vectorstore.similarity_search(query, k=k)
        
        return results
    
    def _build_where_clause(self, filters):
        """
        Convert filter dict to ChromaDB where clause format
        
        Args:
            filters: Dict with filter conditions
                Examples:
                    {"priority": "P1"}
                    {"category": "Database", "priority": "P1"}
                    {"service_name": "Payment Gateway"}
        
        Returns:
            ChromaDB where clause dict or None
        """
        
        if not filters:
            return None
        
        where_conditions = {}
        
        for key, value in filters.items():
            if value:  # Only add non-empty filters
                # Handle single values
                if isinstance(value, str):
                    where_conditions[key] = {"$eq": value}
                # Handle list values (OR condition)
                elif isinstance(value, list):
                    where_conditions[key] = {"$in": value}
        
        # If multiple conditions, combine with AND
        if len(where_conditions) > 1:
            return {"$and": [
                {k: v} for k, v in where_conditions.items()
            ]}
        elif len(where_conditions) == 1:
            # Single condition - return as-is
            return where_conditions
        
        return None
    
    def get_incident_by_id(self, incident_id):
        """
        Retrieve specific incident by ID
        
        Args:
            incident_id: Incident ID (e.g., "INC0000001")
        
        Returns:
            Document or None
        """
        
        if self.vectorstore is None:
            raise RuntimeError("Vector store not loaded. Call load_index() first.")
        
        results = self.vectorstore.similarity_search(
            query="",
            k=1,
            filter={"incident_id": {"$eq": incident_id}}
        )
        
        return results[0] if results else None


def main():
    """Test vector store functionality"""
    
    print("🧪 Testing Vector Store\n")
    
    # Load vector store
    vs = VectorStore()
    vs.load_index()
    
    print("\n" + "="*60)
    print("Test 1: Basic similarity search")
    print("="*60)
    
    query1 = "database timeout and connection issues"
    print(f"\nQuery: '{query1}'")
    
    results = vs.search(query1, k=3)
    
    print(f"Found {len(results)} results:\n")
    for i, doc in enumerate(results, 1):
        print(f"{i}. Incident ID: {doc.metadata['incident_id']}")
        print(f"   Category: {doc.metadata['category']} - {doc.metadata['subcategory']}")
        print(f"   Priority: {doc.metadata['priority']}")
        print(f"   Service: {doc.metadata['service_name']}")
        print(f"   Content preview: {doc.page_content[:100]}...")
        print()
    
    print("\n" + "="*60)
    print("Test 2: Filtered search (Priority = P1)")
    print("="*60)
    
    query2 = "network issues"
    filters2 = {"priority": "P1"}
    print(f"\nQuery: '{query2}'")
    print(f"Filters: {filters2}")
    
    results = vs.search(query2, k=3, filters=filters2)
    
    print(f"Found {len(results)} results:\n")
    for i, doc in enumerate(results, 1):
        print(f"{i}. Incident ID: {doc.metadata['incident_id']}")
        print(f"   Category: {doc.metadata['category']}")
        print(f"   Priority: {doc.metadata['priority']}")
        print(f"   Service: {doc.metadata['service_name']}")
        print()
    
    print("\n" + "="*60)
    print("Test 3: Multi-filter search (Category + Priority)")
    print("="*60)
    
    query3 = "authentication problems"
    filters3 = {"category": "Authentication", "priority": "P2"}
    print(f"\nQuery: '{query3}'")
    print(f"Filters: {filters3}")
    
    results = vs.search(query3, k=3, filters=filters3)
    
    print(f"Found {len(results)} results:\n")
    for i, doc in enumerate(results, 1):
        print(f"{i}. Incident ID: {doc.metadata['incident_id']}")
        print(f"   Category: {doc.metadata['category']}")
        print(f"   Priority: {doc.metadata['priority']}")
        print(f"   Resolution: {doc.metadata['resolution_notes'][:80]}...")
        print()


if __name__ == "__main__":
    main()
