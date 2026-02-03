"""
Embedding Pipeline for ChromaDB

Loads incidents from CSV, generates embeddings using Ollama,
and stores in ChromaDB with persistence.
"""

import pandas as pd
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os


CHROMA_PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "incidents"
BATCH_SIZE = 500
EMBEDDING_MODEL = "qllama/bge-small-en-v1.5"

def combine_incident_text(row):
    """Combine relevant text fields into a single document for embedding"""
    
    text = f"{row['short_description']} | {row['detailed_description']} | "
    text += f"Category: {row['category']} - {row['subcategory']} | "
    text += f"Resolution: {row['resolution_notes']} | "
    text += f"Root Cause: {row['root_cause']}"
    
    return text


def build_chroma_index(csv_path="data/synthetic_incidents.csv"):
    """
    Build ChromaDB index from CSV file
    
    Args:
        csv_path: Path to CSV file containing incidents
    """
    
    print("🔧 Starting ChromaDB index build...")
    print(f"📂 Loading incidents from: {csv_path}")
    
    # Load CSV
    df = pd.read_csv(csv_path)
    total_incidents = len(df)
    print(f"✅ Loaded {total_incidents:,} incidents")
    
    # Initialize Ollama embeddings
    print(f"\n🤖 Initializing Ollama embeddings ({EMBEDDING_MODEL})...")
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    
    # Process incidents in batches
    print(f"\n📦 Processing in batches of {BATCH_SIZE}...")
    
    documents = []
    
    for idx, row in df.iterrows():
        # Combine text fields
        text = combine_incident_text(row)
        
        # Create metadata
        metadata = {
            "incident_id": row["incident_id"],
            "category": row["category"],
            "subcategory": row["subcategory"],
            "priority": row["priority"],
            "service_name": row["service_name"],
            "assignment_group": row["assignment_group"],
            "resolution_notes": row["resolution_notes"],
            "root_cause": row["root_cause"],
            "created_date": row["created_date"],
            "resolved_date": row["resolved_date"]
        }
        
        # Create Document
        doc = Document(page_content=text, metadata=metadata)
        documents.append(doc)
        
        # Progress indicator
        if (idx + 1) % BATCH_SIZE == 0:
            print(f"   Prepared {idx + 1:,} / {total_incidents:,} documents...")
    
    print(f"✅ Prepared {len(documents):,} documents for embedding")
    
    # Create ChromaDB index with batching
    print(f"\n💾 Creating ChromaDB index at: {CHROMA_PERSIST_DIR}")
    print("⚠️  This may take several minutes depending on dataset size...")
    
    # Process in batches to avoid memory issues
    vectorstore = None
    
    for i in range(0, len(documents), BATCH_SIZE):
        batch = documents[i:i + BATCH_SIZE]
        batch_num = (i // BATCH_SIZE) + 1
        total_batches = (len(documents) + BATCH_SIZE - 1) // BATCH_SIZE
        
        print(f"\n📊 Processing batch {batch_num}/{total_batches} ({len(batch)} documents)...")
        print(f"   ⏳ Generating embeddings with Ollama {EMBEDDING_MODEL} (this may take 2-5 minutes per batch)...")
        
        if vectorstore is None:
            # Create initial vectorstore
            vectorstore = Chroma.from_documents(
                documents=batch,
                embedding=embeddings,
                collection_name=COLLECTION_NAME,
                persist_directory=CHROMA_PERSIST_DIR
            )
        else:
            # Add to existing vectorstore
            vectorstore.add_documents(documents=batch)
        
        print(f"   ✅ Batch {batch_num}/{total_batches} completed")
    
    print(f"\n🎉 ChromaDB index successfully created!")
    print(f"   Location: {os.path.abspath(CHROMA_PERSIST_DIR)}")
    print(f"   Collection: {COLLECTION_NAME}")
    print(f"   Total documents: {len(documents):,}")


def load_chroma_index():
    """
    Load existing ChromaDB index
    
    Returns:
        Chroma vectorstore instance
    """
    
    if not os.path.exists(CHROMA_PERSIST_DIR):
        raise FileNotFoundError(
            f"ChromaDB index not found at {CHROMA_PERSIST_DIR}. "
            "Please run build_chroma_index() first."
        )
    
    print(f"📂 Loading ChromaDB index from: {CHROMA_PERSIST_DIR}")
    
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_PERSIST_DIR
    )
    
    print(f"✅ ChromaDB index loaded successfully")
    
    return vectorstore


def main():
    """Main function for standalone execution"""
    
    import argparse
    
    parser = argparse.ArgumentParser(description="Build or load ChromaDB index")
    parser.add_argument(
        "--csv",
        type=str,
        default="data/synthetic_incidents.csv",
        help="Path to CSV file (default: data/synthetic_incidents.csv)"
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild index even if it exists"
    )
    
    args = parser.parse_args()
    
    # Check if index exists
    if os.path.exists(CHROMA_PERSIST_DIR) and not args.rebuild:
        print(f"⚠️  ChromaDB index already exists at: {CHROMA_PERSIST_DIR}")
        print("   Use --rebuild flag to recreate the index")
        
        # Test loading
        print("\n🧪 Testing index load...")
        vectorstore = load_chroma_index()
        
        # Test query
        print("\n🔍 Testing sample query...")
        test_query = "database timeout issues"
        results = vectorstore.similarity_search(test_query, k=3)
        
        print(f"\n   Query: '{test_query}'")
        print(f"   Results found: {len(results)}")
        
        for i, doc in enumerate(results, 1):
            print(f"\n   Result {i}:")
            print(f"      Incident ID: {doc.metadata['incident_id']}")
            print(f"      Category: {doc.metadata['category']}")
            print(f"      Priority: {doc.metadata['priority']}")
            print(f"      Service: {doc.metadata['service_name']}")
        
    else:
        # Build index
        if args.rebuild and os.path.exists(CHROMA_PERSIST_DIR):
            print(f"🗑️  Removing existing index...")
            import shutil
            shutil.rmtree(CHROMA_PERSIST_DIR)
        
        build_chroma_index(args.csv)


if __name__ == "__main__":
    main()
