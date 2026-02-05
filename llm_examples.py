"""
LLM Client Usage Examples

Demonstrates how to use both LangChain and API-based LLM clients
with different providers (Ollama, OpenAI, Azure, Custom).
"""

from llm_client import LLMClient, LLMClientAPI


def example_langchain_ollama():
    """Example 1: Using LangChain with Ollama (Original approach)"""
    
    print("=" * 60)
    print("Example 1: LangChain + Ollama")
    print("=" * 60)
    
    # Simple initialization
    client = LLMClient(model="llama3.2:3b")
    
    # Extract filters from query
    query = "Show me critical database incidents"
    filters = client.extract_filters(query)
    print(f"\nQuery: {query}")
    print(f"Filters: {filters}")
    
    # Generate answer (mock context)
    # answer = client.generate_answer(query, mock_context, [], filters)
    # print(f"\nAnswer:\n{answer}")


def example_api_ollama():
    """Example 2: Using API with Ollama (OpenAI-compatible)"""
    
    print("\n" + "=" * 60)
    print("Example 2: API + Ollama (OpenAI-compatible)")
    print("=" * 60)
    
    # Initialize with default Ollama config
    client = LLMClientAPI(provider="ollama")
    
    # Or specify model explicitly
    # client = LLMClientAPI(provider="ollama", model="llama3.2:3b")
    
    query = "What are common network timeout issues?"
    filters = client.extract_filters(query)
    print(f"\nQuery: {query}")
    print(f"Filters: {filters}")


def example_api_openai():
    """Example 3: Using API with OpenAI"""
    
    print("\n" + "=" * 60)
    print("Example 3: API + OpenAI")
    print("=" * 60)
    
    # Requires OPENAI_API_KEY environment variable
    # export OPENAI_API_KEY="sk-..."
    
    try:
        client = LLMClientAPI(
            provider="openai",
            model="gpt-4o-mini"  # or "gpt-4", "gpt-3.5-turbo"
        )
        
        query = "Login failures in authentication service"
        filters = client.extract_filters(query)
        print(f"\nQuery: {query}")
        print(f"Filters: {filters}")
        
    except Exception as e:
        print(f"\n⚠️  OpenAI example skipped: {e}")
        print("   Set OPENAI_API_KEY environment variable to test")


def example_api_azure():
    """Example 4: Using API with Azure OpenAI"""
    
    print("\n" + "=" * 60)
    print("Example 4: API + Azure OpenAI")
    print("=" * 60)
    
    # Requires environment variables:
    # export AZURE_OPENAI_ENDPOINT="https://your-resource.openai.azure.com/"
    # export AZURE_OPENAI_API_KEY="your-key"
    
    try:
        client = LLMClientAPI(
            provider="azure",
            model="gpt-4"  # Your deployment name
        )
        
        query = "High priority deployment problems"
        filters = client.extract_filters(query)
        print(f"\nQuery: {query}")
        print(f"Filters: {filters}")
        
    except Exception as e:
        print(f"\n⚠️  Azure example skipped: {e}")
        print("   Set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY to test")


def example_api_custom():
    """Example 5: Using API with Custom OpenAI-compatible Provider"""
    
    print("\n" + "=" * 60)
    print("Example 5: API + Custom Provider")
    print("=" * 60)
    
    # Works with any OpenAI-compatible API:
    # - LM Studio (http://localhost:1234/v1)
    # - vLLM (http://localhost:8000/v1)
    # - LocalAI (http://localhost:8080/v1)
    # - Together AI (https://api.together.xyz/v1)
    # - Anyscale (https://api.endpoints.anyscale.com/v1)
    # - Perplexity (https://api.perplexity.ai)
    
    try:
        client = LLMClientAPI(
            provider="custom",
            base_url="http://localhost:1234/v1",  # Your custom endpoint
            api_key="your-api-key-if-needed",     # Optional
            model="local-model-name"               # Your model name
        )
        
        query = "P1 incidents in payment gateway"
        filters = client.extract_filters(query)
        print(f"\nQuery: {query}")
        print(f"Filters: {filters}")
        
    except Exception as e:
        print(f"\n⚠️  Custom provider example skipped: {e}")


def example_switching_providers():
    """Example 6: Easy switching between providers"""
    
    print("\n" + "=" * 60)
    print("Example 6: Switching Between Providers")
    print("=" * 60)
    
    query = "Show me critical database incidents"
    
    providers = [
        ("ollama", "llama3.2:3b"),
        # ("openai", "gpt-4o-mini"),
        # ("azure", "gpt-4"),
    ]
    
    for provider, model in providers:
        try:
            print(f"\nTesting with {provider} ({model})...")
            client = LLMClientAPI(provider=provider, model=model)
            filters = client.extract_filters(query)
            print(f"  Filters: {filters}")
        except Exception as e:
            print(f"  Skipped: {e}")


def example_temperature_control():
    """Example 7: Controlling response randomness with temperature"""
    
    print("\n" + "=" * 60)
    print("Example 7: Temperature Control")
    print("=" * 60)
    
    query = "What causes database timeouts?"
    
    # Low temperature (0.1) = More deterministic, focused
    client_focused = LLMClientAPI(provider="ollama", temperature=0.1)
    
    # Higher temperature (0.7) = More creative, varied
    client_creative = LLMClientAPI(provider="ollama", temperature=0.7)
    
    print("\nLow temperature (0.1) - Deterministic:")
    filters1 = client_focused.extract_filters(query)
    print(f"  Filters: {filters1}")
    
    print("\nHigher temperature (0.7) - Creative:")
    filters2 = client_creative.extract_filters(query)
    print(f"  Filters: {filters2}")


def main():
    """Run all examples"""
    
    print("\n🚀 LLM Client Usage Examples\n")
    
    # Run examples
    example_langchain_ollama()
    example_api_ollama()
    example_api_openai()
    example_api_azure()
    example_api_custom()
    example_switching_providers()
    example_temperature_control()
    
    print("\n" + "=" * 60)
    print("✅ All examples completed!")
    print("=" * 60)
    
    print("\n📝 Quick Reference:")
    print("\n1. LangChain + Ollama (Original):")
    print("   client = LLMClient(model='llama3.2:3b')")
    
    print("\n2. API + Ollama:")
    print("   client = LLMClientAPI(provider='ollama')")
    
    print("\n3. API + OpenAI:")
    print("   client = LLMClientAPI(provider='openai', model='gpt-4o-mini')")
    
    print("\n4. API + Azure OpenAI:")
    print("   client = LLMClientAPI(provider='azure', model='gpt-4')")
    
    print("\n5. API + Custom Provider:")
    print("   client = LLMClientAPI(")
    print("       provider='custom',")
    print("       base_url='http://localhost:1234/v1',")
    print("       model='your-model-name'")
    print("   )")


if __name__ == "__main__":
    main()
