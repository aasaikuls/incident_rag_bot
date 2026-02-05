"""
LLM Client - Backward Compatible Wrapper

Provides backward compatibility with existing code while using the new modular architecture:
- llm_provider.py: Low-level LLM access (LangChain/API)
- llm_service.py: High-level business logic (filter extraction, answer generation)
- prompts.yaml: Externalized prompts configuration

For new code, prefer using llm_service.create_llm_service() directly.
"""

import argparse
import logging
import sys
from typing import Dict, List, Optional
from llm_provider import LangChainProvider, APIProvider
from llm_service import LLMService

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
for handler in logging.root.handlers:
    handler.setStream(sys.stdout)
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')

logger = logging.getLogger(__name__)

LANGUAGE_MODEL = "llama3.2:3b"


class LLMClient:
    """
    Backward compatible LLM client using LangChain with Ollama
    
    This wraps the new modular architecture for backward compatibility.
    For new code, use: llm_service.create_llm_service("langchain")
    """
    
    def __init__(self, model: str = LANGUAGE_MODEL, temperature: float = 0.1):
        """
        Initialize LLM client with LangChain
        
        Args:
            model: Ollama model name
            temperature: Sampling temperature
        """
        self.model = model
        provider = LangChainProvider(model=model, temperature=temperature)
        self.service = LLMService(provider)
    
    def extract_filters(self, query: str) -> Dict:
        """
        Extract metadata filters from natural language query
        
        Args:
            query: User query string
        
        Returns:
            Dict with filters (empty dict if no filters detected)
        """
        return self.service.extract_filters(query)
    
    def generate_answer(self, query: str, context, 
                       chat_history: List[Dict], 
                       applied_filters: Dict) -> str:
        """
        Generate answer based on retrieved incidents
        
        Args:
            query: User query
            context: Retrieved incident documents (list of Document objects)
            chat_history: List of previous conversation messages
            applied_filters: Dict of filters that were applied
        
        Returns:
            Generated answer as markdown string
        """
        return self.service.generate_answer(query, context, chat_history, applied_filters)


class LLMClientAPI:
    """
    API-based LLM client supporting multiple providers
    
    This wraps the new modular architecture for backward compatibility.
    For new code, use: llm_service.create_llm_service("api", provider="...")
    """
    
    def __init__(self,
                 provider: str = "ollama",
                 model: Optional[str] = None,
                 base_url: Optional[str] = None,
                 api_key: Optional[str] = None,
                 temperature: float = 0.1):
        """
        Initialize API-based LLM client
        
        Args:
            provider: Provider name ("ollama", "openai", "azure", "custom")
            model: Model name (uses provider default if not specified)
            base_url: Custom API base URL
            api_key: API key
            temperature: Sampling temperature
        """
        provider_instance = APIProvider(
            provider=provider,
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=temperature
        )
        self.service = LLMService(provider_instance)
        self.provider = provider
        self.model = provider_instance.model
    
    def extract_filters(self, query: str) -> Dict:
        """
        Extract metadata filters from natural language query
        
        Args:
            query: User query string
        
        Returns:
            Dict with filters (empty dict if no filters detected)
        """
        return self.service.extract_filters(query)
    
    def generate_answer(self, query: str, context,
                       chat_history: List[Dict],
                       applied_filters: Dict) -> str:
        """
        Generate answer based on retrieved incidents
        
        Args:
            query: User query
            context: Retrieved incident documents (list of Document objects)
            chat_history: List of previous conversation messages
            applied_filters: Dict of filters that were applied
        
        Returns:
            Generated answer as markdown string
        """
        return self.service.generate_answer(query, context, chat_history, applied_filters)


def main():
    """Test LLM clients with command-line arguments"""
    
    parser = argparse.ArgumentParser(
        description='Test LLM client with custom prompts',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Simple prompt test
  python llm_client.py --prompt "What is the capital of France?"
  
  # Filter extraction test
  python llm_client.py --prompt "Show me critical database incidents" --mode filter
  
  # Use API provider (Ollama)
  python llm_client.py --prompt "Hello" --provider-type api
  
  # Use OpenAI
  python llm_client.py --prompt "Hello" --provider-type api --provider openai --model gpt-4o-mini
  
  # Custom temperature
  python llm_client.py --prompt "Write a creative story" --temperature 0.8
        """
    )
    
    parser.add_argument(
        '--prompt', '-p',
        type=str,
        help='Prompt to test with the LLM'
    )
    
    parser.add_argument(
        '--mode', '-m',
        choices=['chat', 'filter', 'test'],
        default='chat',
        help='Mode: chat (simple chat), filter (extract filters), test (run default tests)'
    )
    
    parser.add_argument(
        '--provider-type',
        choices=['langchain', 'api'],
        default='langchain',
        help='Provider type: langchain or api (default: langchain)'
    )
    
    parser.add_argument(
        '--provider',
        default='ollama',
        help='API provider name (ollama, openai, azure, custom) - only for api type'
    )
    
    parser.add_argument(
        '--model',
        help='Model name (default: llama3.2:3b for ollama, provider default for others)'
    )
    
    parser.add_argument(
        '--temperature', '-t',
        type=float,
        default=0.1,
        help='Temperature for response generation (0.0-1.0, default: 0.1)'
    )
    
    args = parser.parse_args()
    
    # If no prompt and mode is not test, run default tests
    if not args.prompt and args.mode != 'test':
        args.mode = 'test'
    
    logger.info("🧪 LLM Client Test\n")
    
    try:
        # Create client based on provider type
        if args.provider_type == 'langchain':
            logger.info("Using LangChain Provider (Ollama)")
            model = args.model or LANGUAGE_MODEL
            client = LLMClient(model=model, temperature=args.temperature)
        else:  # api
            logger.info(f"Using API Provider: {args.provider}")
            client = LLMClientAPI(
                provider=args.provider,
                model=args.model,
                temperature=args.temperature
            )
        
        if args.mode == 'test':
            # Run default tests
            logger.info("="*60)
            logger.info("Running Default Tests")
            logger.info("="*60)
            
            test_queries = [
                "Show me critical database incidents",
                "What are common network timeout issues?",
                "Login failures in authentication service"
            ]
            
            for query in test_queries:
                logger.info(f"\nQuery: '{query}'")
                filters = client.extract_filters(query)
                logger.info(f"Filters: {filters}")
            
            logger.info("\n✅ Tests completed")
            
        elif args.mode == 'filter':
            # Test filter extraction
            logger.info("="*60)
            logger.info("Filter Extraction Mode")
            logger.info("="*60)
            logger.info(f"\nPrompt: {args.prompt}")
            
            filters = client.extract_filters(args.prompt)
            
            logger.info(f"\n📋 Extracted Filters:")
            if filters:
                for key, value in filters.items():
                    logger.info(f"   {key}: {value}")
            else:
                logger.info("   No filters detected (will use semantic search)")
        
        else:  # chat mode
            # Test simple chat with raw provider
            logger.info("="*60)
            logger.info("Chat Mode")
            logger.info("="*60)
            logger.info(f"\nPrompt: {args.prompt}")
            
            # Access the provider directly for simple chat
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": args.prompt}
            ]
            
            response = client.service.provider.chat(messages)
            
            logger.info(f"\n💬 Response:\n{response}")
            
            # Display token usage if available
            token_usage = client.service.provider.get_token_usage()
            if token_usage:
                logger.info(f"\n📊 Token Usage:")
                logger.info(f"   Prompt tokens: {token_usage['prompt_tokens']}")
                logger.info(f"   Completion tokens: {token_usage['completion_tokens']}")
                logger.info(f"   Total tokens: {token_usage['total_tokens']}")
                
                # Estimate cost for OpenAI (if applicable)
                if args.provider == 'openai':
                    # Rough estimates for gpt-4o-mini (as of 2024)
                    prompt_cost = token_usage['prompt_tokens'] * 0.00015 / 1000
                    completion_cost = token_usage['completion_tokens'] * 0.0006 / 1000
                    total_cost = prompt_cost + completion_cost
                    logger.info(f"   Estimated cost: ${total_cost:.6f}")

        
        logger.info("\n✅ Test completed successfully")
        
    except Exception as e:
        logger.error(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
