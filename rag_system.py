"""
RAG System Main Module
Orchestrates the entire RAG pipeline with fallback mechanism
"""

import os
from typing import Dict, List, Tuple
import logging
from dotenv import load_dotenv

from document_processor import DocumentProcessor
from vector_store import VectorStore
from groq_client import GroqClient
from email_sender import EmailSender

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGSystem:
    """
    Complete RAG system with:
    - Document processing and chunking (2000 characters)
    - FAISS vector database
    - Groq LLM integration
    - Similarity threshold with fallback
    - Email response delivery
    """
    
    def __init__(
        self,
        corpus_path: str = 'qa_corpus.xlsx',
        chunk_size: int = 2000,
        similarity_threshold: float = 0.7,
        top_k: int = 3
    ):
        """
        Initialize RAG system
        
        Args:
            corpus_path (str): Path to Excel corpus
            chunk_size (int): Character count for chunks
            similarity_threshold (float): Minimum similarity score (0-1)
            top_k (int): Number of chunks to retrieve
        """
        logger.info("Initializing RAG System...")
        
        # Load environment variables
        load_dotenv()
        
        # Configuration
        self.corpus_path = corpus_path
        self.chunk_size = chunk_size
        self.similarity_threshold = similarity_threshold
        self.top_k = top_k
        
        # Initialize components
        self.document_processor = DocumentProcessor(chunk_size=chunk_size)
        self.vector_store = VectorStore()
        self.groq_client = GroqClient()
        self.email_sender = EmailSender()
        
        logger.info(f"RAG System initialized with threshold={similarity_threshold}")
    
    def build_index(self):
        """Build the vector database from corpus"""
        logger.info("Building vector index...")
        
        # Load corpus
        df = self.document_processor.load_excel_corpus(self.corpus_path)
        
        # Process and chunk documents
        chunks = self.document_processor.process_corpus(df)
        
        # Get statistics
        stats = self.document_processor.get_chunk_statistics(chunks)
        logger.info(f"Chunk statistics: {stats}")
        
        # Create vector index
        self.vector_store.create_index(chunks)
        
        # Save index
        self.vector_store.save_index()
        
        logger.info("Vector index built and saved successfully")
        return stats
    
    def load_index(self):
        """Load existing vector index"""
        logger.info("Loading existing vector index...")
        self.vector_store.load_index()
        logger.info("Vector index loaded successfully")
    
    def query(self, user_query: str, send_email: bool = True) -> Dict:
        """
        Process user query through RAG pipeline
        
        Args:
            user_query (str): User's question
            send_email (bool): Whether to send response via email
            
        Returns:
            Dict: Response details
        """
        logger.info(f"Processing query: '{user_query}'")
        
        try:
            # Step 1: Retrieve relevant chunks
            results = self.vector_store.search(user_query, k=self.top_k)
            
            if not results:
                logger.warning("No results found in vector store")
                return self._handle_no_results(user_query, send_email)
            
            # Extract chunks and scores
            chunks = [chunk for chunk, score in results]
            scores = [score for chunk, score in results]
            max_score = max(scores)
            
            logger.info(f"Top similarity score: {max_score:.4f}")
            
            # Step 2: Check similarity threshold
            if max_score < self.similarity_threshold:
                logger.info(f"Similarity {max_score:.4f} below threshold {self.similarity_threshold}")
                return self._handle_low_similarity(user_query, max_score, send_email)
            
            # Step 3: Generate RAG response
            logger.info("Generating RAG response...")
            response = self.groq_client.generate_rag_response(
                query=user_query,
                context_chunks=chunks,
                model="llama-3.1-8b-instant"
            )
            
            # Step 4: Send email
            if send_email:
                self.email_sender.send_response_email(
                    query=user_query,
                    response=response,
                    method="RAG",
                    similarity_score=max_score
                )
            
            return {
                'query': user_query,
                'response': response,
                'method': 'RAG',
                'similarity_score': max_score,
                'chunks_used': len(chunks),
                'email_sent': send_email
            }
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            if send_email:
                self.email_sender.send_error_email(str(e))
            raise
    
    def _handle_low_similarity(
        self,
        query: str,
        similarity_score: float,
        send_email: bool
    ) -> Dict:
        """
        Handle queries with low similarity scores using fallback LLM
        
        Args:
            query (str): User query
            similarity_score (float): Best similarity score
            send_email (bool): Whether to send email
            
        Returns:
            Dict: Response details
        """
        logger.info("Using fallback LLM (gpt-oss-120b)...")
        
        # Generate response using fallback model
        response = self.groq_client.generate_fallback_response(
            query=query,
            model="openai/gpt-oss-120b"
        )
        
        # Send email
        if send_email:
            self.email_sender.send_response_email(
                query=query,
                response=response,
                method="Fallback (gpt-oss-120b)",
                similarity_score=similarity_score
            )
        
        return {
            'query': query,
            'response': response,
            'method': 'Fallback',
            'similarity_score': similarity_score,
            'reason': 'Below similarity threshold',
            'email_sent': send_email
        }
    
    def _handle_no_results(self, query: str, send_email: bool) -> Dict:
        """
        Handle case when no results are found
        
        Args:
            query (str): User query
            send_email (bool): Whether to send email
            
        Returns:
            Dict: Response details
        """
        logger.warning("No results found, using fallback...")
        
        response = self.groq_client.generate_fallback_response(
            query=query,
            model="gpt-oss-120b"
        )
        
        if send_email:
            self.email_sender.send_response_email(
                query=query,
                response=response,
                method="Fallback (No Results)",
                similarity_score=0.0
            )
        
        return {
            'query': query,
            'response': response,
            'method': 'Fallback',
            'similarity_score': 0.0,
            'reason': 'No results found',
            'email_sent': send_email
        }
    
    def batch_query(self, queries: List[str], send_email: bool = True) -> List[Dict]:
        """
        Process multiple queries
        
        Args:
            queries (List[str]): List of queries
            send_email (bool): Whether to send emails
            
        Returns:
            List[Dict]: List of responses
        """
        logger.info(f"Processing {len(queries)} queries...")
        results = []
        
        for query in queries:
            try:
                result = self.query(query, send_email=send_email)
                results.append(result)
            except Exception as e:
                logger.error(f"Error processing query '{query}': {e}")
                results.append({
                    'query': query,
                    'error': str(e)
                })
        
        return results


if __name__ == "__main__":
    # Initialize RAG system
    rag = RAGSystem(
        corpus_path='qa_corpus.xlsx',
        chunk_size=2000,
        similarity_threshold=0.7,
        top_k=3
    )
    
    # Build index (first time only)
    print("Building vector index...")
    stats = rag.build_index()
    print(f"\nIndex Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Or load existing index
    # rag.load_index()
    
    # Test queries
    test_queries = [
        "What is machine learning?",
        "Explain neural networks",
        "What is quantum entanglement?"  # This should trigger fallback
    ]
    
    print("\n" + "="*60)
    print("Testing RAG System")
    print("="*60)
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        result = rag.query(query, send_email=False)
        print(f"Method: {result['method']}")
        print(f"Similarity: {result.get('similarity_score', 'N/A')}")
        print(f"Response: {result['response'][:200]}...")
        print("-"*60)