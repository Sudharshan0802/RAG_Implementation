"""
Vector Store Module
Handles embedding and FAISS vector database operations
"""

import faiss
import numpy as np
import pickle
from typing import List, Dict, Tuple
from sentence_transformers import SentenceTransformer
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorStore:
    """Manages embeddings and FAISS vector database"""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        """
        Initialize the vector store
        
        Args:
            model_name (str): Name of the sentence transformer model
        """
        logger.info(f"Loading embedding model: {model_name}")
        self.embedding_model = SentenceTransformer(model_name)
        self.dimension = self.embedding_model.get_sentence_embedding_dimension()
        self.index = None
        self.chunks = []
        logger.info(f"Embedding model loaded. Dimension: {self.dimension}")
    
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts
        
        Args:
            texts (List[str]): List of texts to embed
            
        Returns:
            np.ndarray: Array of embeddings
        """
        logger.info(f"Embedding {len(texts)} texts...")
        embeddings = self.embedding_model.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        return embeddings
    
    def create_index(self, chunks: List[Dict[str, str]]):
        """
        Create FAISS index from chunks
        
        Args:
            chunks (List[Dict]): List of chunk dictionaries
        """
        logger.info("Creating FAISS index...")
        
        # Store chunks
        self.chunks = chunks
        
        # Extract texts for embedding
        texts = [chunk['text'] for chunk in chunks]
        
        # Generate embeddings
        embeddings = self.embed_texts(texts)
        
        # Create FAISS index (using L2 distance)
        self.index = faiss.IndexFlatL2(self.dimension)
        
        # Add embeddings to index
        self.index.add(embeddings.astype('float32'))
        
        logger.info(f"FAISS index created with {self.index.ntotal} vectors")
    
    def search(self, query: str, k: int = 3) -> List[Tuple[Dict, float]]:
        """
        Search for similar chunks using query
        
        Args:
            query (str): Search query
            k (int): Number of results to return
            
        Returns:
            List[Tuple[Dict, float]]: List of (chunk, similarity_score) tuples
        """
        if self.index is None:
            raise ValueError("Index not created. Call create_index first.")
        
        logger.info(f"Searching for: '{query}'")
        
        # Embed query
        query_embedding = self.embed_texts([query])
        
        # Search in FAISS
        distances, indices = self.index.search(
            query_embedding.astype('float32'),
            k
        )
        
        # Convert L2 distances to similarity scores (0-1 range)
        # Smaller distance = higher similarity
        # Using inverse distance as similarity
        max_distance = np.max(distances[0]) if np.max(distances[0]) > 0 else 1.0
        similarities = 1 - (distances[0] / (max_distance + 1e-6))
        
        # Prepare results
        results = []
        for idx, similarity in zip(indices[0], similarities):
            if idx < len(self.chunks):
                results.append((self.chunks[idx], float(similarity)))
        
        logger.info(f"Found {len(results)} results")
        return results
    
    def save_index(self, index_path: str = 'faiss_index', chunks_path: str = 'chunks.pkl'):
        """
        Save FAISS index and chunks to disk
        
        Args:
            index_path (str): Path to save FAISS index
            chunks_path (str): Path to save chunks
        """
        if self.index is None:
            raise ValueError("No index to save")
        
        logger.info(f"Saving index to {index_path}")
        faiss.write_index(self.index, index_path)
        
        logger.info(f"Saving chunks to {chunks_path}")
        with open(chunks_path, 'wb') as f:
            pickle.dump(self.chunks, f)
        
        logger.info("Index and chunks saved successfully")
    
    def load_index(self, index_path: str = 'faiss_index', chunks_path: str = 'chunks.pkl'):
        """
        Load FAISS index and chunks from disk
        
        Args:
            index_path (str): Path to FAISS index
            chunks_path (str): Path to chunks file
        """
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Index file not found: {index_path}")
        if not os.path.exists(chunks_path):
            raise FileNotFoundError(f"Chunks file not found: {chunks_path}")
        
        logger.info(f"Loading index from {index_path}")
        self.index = faiss.read_index(index_path)
        
        logger.info(f"Loading chunks from {chunks_path}")
        with open(chunks_path, 'rb') as f:
            self.chunks = pickle.load(f)
        
        logger.info(f"Index and chunks loaded. Total vectors: {self.index.ntotal}")


if __name__ == "__main__":
    # Test the vector store
    from document_processor import DocumentProcessor
    
    # Load and process documents
    processor = DocumentProcessor(chunk_size=2000)
    df = processor.load_excel_corpus('qa_corpus.xlsx')
    chunks = processor.process_corpus(df)
    
    # Create vector store
    vector_store = VectorStore()
    vector_store.create_index(chunks)
    
    # Test search
    query = "What is machine learning?"
    results = vector_store.search(query, k=3)
    
    print(f"\nSearch results for: '{query}'")
    for idx, (chunk, score) in enumerate(results, 1):
        print(f"\n{idx}. Similarity: {score:.4f}")
        print(f"   Source: {chunk['source_question']}")
        print(f"   Text preview: {chunk['text'][:150]}...")
    
    # Save index
    vector_store.save_index()
    print("\nIndex saved successfully")