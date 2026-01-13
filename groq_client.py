"""
Groq Client Module
Handles interactions with Groq API for LLM responses
"""

from groq import Groq
import os
from typing import List, Dict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GroqClient:
    """Client for interacting with Groq API"""
    
    def __init__(self, api_key: str = None):
        """
        Initialize Groq client
        
        Args:
            api_key (str): Groq API key (uses env var if not provided)
        """
        self.api_key = api_key or os.getenv('GROQ_API_KEY')
        if not self.api_key:
            raise ValueError("GROQ_API_KEY not found in environment variables")
        
        self.client = Groq(api_key=self.api_key)
        logger.info("Groq client initialized")
    
    def generate_rag_response(
        self,
        query: str,
        context_chunks: List[Dict],
        model: str = "llama-3.1-8b-instant"
    ) -> str:
        """
        Generate response using RAG context
        
        Args:
            query (str): User query
            context_chunks (List[Dict]): Retrieved context chunks
            model (str): Groq model to use
            
        Returns:
            str: Generated response
        """
        # Prepare context from chunks
        context = "\n\n".join([
            f"Context {i+1}:\n{chunk['text']}"
            for i, chunk in enumerate(context_chunks)
        ])
        
        # Create prompt
        prompt = f"""You are a helpful AI assistant. Use the following context to answer the user's question. 
If the context doesn't contain enough information to answer the question, say so clearly.

Context:
{context}

Question: {query}

Answer:"""
        
        logger.info(f"Generating RAG response using model: {model}")
        
        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful AI assistant that provides accurate answers based on the given context."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.7,
                max_tokens=1024
            )
            
            answer = response.choices[0].message.content
            logger.info("RAG response generated successfully")
            return answer
            
        except Exception as e:
            logger.error(f"Error generating RAG response: {e}")
            raise
    
    def generate_fallback_response(
        self,
        query: str,
        model: str = "openai/gpt-oss-120b"
    ) -> str:
        """
        Generate response without context (fallback when similarity is low)
        
        Args:
            query (str): User query
            model (str): Groq model to use (default: gpt-oss-120b)
            
        Returns:
            str: Generated response
        """
        logger.info(f"Generating fallback response using model: {model}")
        
        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful AI assistant that provides accurate and comprehensive answers."
                    },
                    {
                        "role": "user",
                        "content": query
                    }
                ],
                temperature=0.7,
                max_tokens=1024
            )
            
            answer = response.choices[0].message.content
            logger.info("Fallback response generated successfully")
            return answer
            
        except Exception as e:
            logger.error(f"Error generating fallback response: {e}")
            raise
    
    def generate_response_with_tool_calling(
        self,
        query: str,
        tools: List[Dict] = None,
        model: str = "openai/gpt-oss-120b"
    ) -> Dict:
        """
        Generate response with tool calling capabilities
        
        Args:
            query (str): User query
            tools (List[Dict]): Available tools
            model (str): Groq model to use
            
        Returns:
            Dict: Response with potential tool calls
        """
        if tools is None:
            tools = []
        
        logger.info(f"Generating response with tool calling using model: {model}")
        
        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful AI assistant."
                    },
                    {
                        "role": "user",
                        "content": query
                    }
                ],
                tools=tools if tools else None,
                temperature=0.7,
                max_tokens=1024
            )
            
            return {
                'content': response.choices[0].message.content,
                'tool_calls': response.choices[0].message.tool_calls if hasattr(response.choices[0].message, 'tool_calls') else None
            }
            
        except Exception as e:
            logger.error(f"Error in tool calling: {e}")
            raise


if __name__ == "__main__":
    # Test the Groq client
    from dotenv import load_dotenv
    load_dotenv()
    
    client = GroqClient()
    
    # Test RAG response
    test_chunks = [
        {
            'text': 'Machine learning is a subset of AI that enables computers to learn from data.',
            'source_question': 'What is ML?'
        }
    ]
    
    response = client.generate_rag_response(
        query="What is machine learning?",
        context_chunks=test_chunks
    )
    
    print("RAG Response:")
    print(response)
    
    # Test fallback response
    print("\n" + "="*50)
    fallback_response = client.generate_fallback_response(
        query="What is quantum computing?"
    )
    
    print("\nFallback Response:")
    print(fallback_response)