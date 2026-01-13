"""
Document Processor Module
Handles loading Excel corpus and chunking text by character count
"""

import pandas as pd
from typing import List, Dict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Processes documents and creates chunks based on character count"""
    
    def __init__(self, chunk_size: int = 2000):
        """
        Initialize the document processor
        
        Args:
            chunk_size (int): Size of each chunk in characters (default: 2000)
        """
        self.chunk_size = chunk_size
        logger.info(f"DocumentProcessor initialized with chunk_size={chunk_size}")
    
    def load_excel_corpus(self, file_path: str) -> pd.DataFrame:
        """
        Load Q&A corpus from Excel file
        
        Args:
            file_path (str): Path to the Excel file
            
        Returns:
            pd.DataFrame: DataFrame containing Questions and Answers
        """
        try:
            df = pd.read_excel(file_path)
            logger.info(f"Loaded {len(df)} Q&A pairs from {file_path}")
            
            # Validate columns
            if 'Questions' not in df.columns or 'Answers' not in df.columns:
                raise ValueError("Excel must contain 'Questions' and 'Answers' columns")
            
            return df
        except Exception as e:
            logger.error(f"Error loading Excel file: {e}")
            raise
    
    def chunk_text_by_characters(self, text: str) -> List[str]:
        """
        Split text into chunks based on character count
        
        Args:
            text (str): Text to chunk
            
        Returns:
            List[str]: List of text chunks
        """
        chunks = []
        
        # If text is shorter than chunk_size, return as single chunk
        if len(text) <= self.chunk_size:
            return [text]
        
        # Split text into chunks of chunk_size characters
        for i in range(0, len(text), self.chunk_size):
            chunk = text[i:i + self.chunk_size]
            chunks.append(chunk)
        
        return chunks
    
    def process_corpus(self, df: pd.DataFrame) -> List[Dict[str, str]]:
        """
        Process corpus and create chunks with metadata
        
        Args:
            df (pd.DataFrame): DataFrame with Questions and Answers
            
        Returns:
            List[Dict]: List of chunks with metadata
        """
        all_chunks = []
        
        for idx, row in df.iterrows():
            question = str(row['Questions'])
            answer = str(row['Answers'])
            
            # Combine question and answer
            combined_text = f"Question: {question}\n\nAnswer: {answer}"
            
            # Chunk the combined text
            chunks = self.chunk_text_by_characters(combined_text)
            
            # Add metadata to each chunk
            for chunk_idx, chunk in enumerate(chunks):
                chunk_data = {
                    'text': chunk,
                    'source_question': question,
                    'qa_pair_id': idx,
                    'chunk_id': chunk_idx,
                    'total_chunks': len(chunks)
                }
                all_chunks.append(chunk_data)
        
        logger.info(f"Created {len(all_chunks)} chunks from {len(df)} Q&A pairs")
        return all_chunks
    
    def get_chunk_statistics(self, chunks: List[Dict[str, str]]) -> Dict:
        """
        Get statistics about the chunks
        
        Args:
            chunks (List[Dict]): List of chunks
            
        Returns:
            Dict: Statistics about chunks
        """
        chunk_lengths = [len(chunk['text']) for chunk in chunks]
        
        stats = {
            'total_chunks': len(chunks),
            'avg_chunk_length': sum(chunk_lengths) / len(chunk_lengths) if chunks else 0,
            'min_chunk_length': min(chunk_lengths) if chunks else 0,
            'max_chunk_length': max(chunk_lengths) if chunks else 0,
            'total_characters': sum(chunk_lengths)
        }
        
        return stats


if __name__ == "__main__":
    # Test the document processor
    processor = DocumentProcessor(chunk_size=2000)
    
    # Load corpus
    df = processor.load_excel_corpus('qa_corpus.xlsx')
    print(f"\nLoaded {len(df)} Q&A pairs")
    
    # Process corpus
    chunks = processor.process_corpus(df)
    print(f"\nCreated {len(chunks)} chunks")
    
    # Get statistics
    stats = processor.get_chunk_statistics(chunks)
    print("\nChunk Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Display first chunk
    print("\nFirst chunk preview:")
    print(chunks[0]['text'][:200] + "...")