# """
# Main Application
# Entry point for the RAG system
# """

# import argparse
# import sys
# from rag_system import RAGSystem
# from dotenv import load_dotenv

# def main():
#     """Main application entry point"""
    
#     # Load environment variables
#     load_dotenv()
    
#     # Parse command line arguments
#     parser = argparse.ArgumentParser(description='RAG System with FAISS and Groq')
#     parser.add_argument('--build-index', action='store_true', help='Build vector index from corpus')
#     parser.add_argument('--query', type=str, help='Query to process')
#     parser.add_argument('--no-email', action='store_true', help='Do not send email')
#     parser.add_argument('--corpus', type=str, default='qa_corpus.xlsx', help='Path to corpus Excel file')
#     parser.add_argument('--threshold', type=float, default=0.7, help='Similarity threshold (0-1)')
#     parser.add_argument('--chunk-size', type=int, default=2000, help='Chunk size in characters')
#     parser.add_argument('--interactive', action='store_true', help='Run in interactive mode')
    
#     args = parser.parse_args()
    
#     # Initialize RAG system
#     print("="*60)
#     print("RAG System - FAISS + Groq")
#     print("="*60)
    
#     rag = RAGSystem(
#         corpus_path=args.corpus,
#         chunk_size=args.chunk_size,
#         similarity_threshold=args.threshold,
#         top_k=3
#     )
    
#     # Build index if requested
#     if args.build_index:
#         print("\nBuilding vector index...")
#         stats = rag.build_index()
#         print("\nIndex Statistics:")
#         for key, value in stats.items():
#             print(f"  {key}: {value}")
#         print("\nIndex built successfully!")
#         return
    
#     # Load existing index
#     try:
#         rag.load_index()
#         print("Vector index loaded successfully\n")
#     except FileNotFoundError:
#         print("\nError: Vector index not found!")
#         print("Please run with --build-index first to create the index.")
#         sys.exit(1)
    
#     # Interactive mode
#     if args.interactive:
#         print("\nInteractive Mode (type 'exit' to quit)")
#         print("-"*60)
        
#         while True:
#             try:
#                 query = input("\nYour question: ").strip()
                
#                 if query.lower() in ['exit', 'quit', 'q']:
#                     print("Goodbye!")
#                     break
                
#                 if not query:
#                     continue
                
#                 print("\nProcessing...")
#                 result = rag.query(query, send_email=not args.no_email)
                
#                 print(f"\n{'='*60}")
#                 print(f"Method: {result['method']}")
#                 print(f"Similarity Score: {result.get('similarity_score', 'N/A'):.4f}")
#                 if 'reason' in result:
#                     print(f"Reason: {result['reason']}")
#                 print(f"{'='*60}")
#                 print(f"\nResponse:\n{result['response']}")
#                 print(f"{'='*60}")
                
#                 if result['email_sent']:
#                     print("\n✓ Response sent via email")
                
#             except KeyboardInterrupt:
#                 print("\n\nGoodbye!")
#                 break
#             except Exception as e:
#                 print(f"\nError: {e}")
    
#     # Single query mode
#     elif args.query:
#         print(f"Query: {args.query}\n")
#         print("Processing...")
        
#         result = rag.query(args.query, send_email=not args.no_email)
        
#         print(f"\n{'='*60}")
#         print(f"Method: {result['method']}")
#         print(f"Similarity Score: {result.get('similarity_score', 'N/A'):.4f}")
#         if 'reason' in result:
#             print(f"Reason: {result['reason']}")
#         print(f"{'='*60}")
#         print(f"\nResponse:\n{result['response']}")
#         print(f"{'='*60}")
        
#         if result['email_sent']:
#             print("\n✓ Response sent via email")
    
#     else:
#         parser.print_help()
#         print("\nExamples:")
#         print("  python main.py --build-index")
#         print("  python main.py --query 'What is machine learning?'")
#         print("  python main.py --interactive")
#         print("  python main.py --query 'What is AI?' --no-email")


# if __name__ == "__main__":
#     main()


"""
Main Application (Simplified)
- On start:
  1) Load .env
  2) Initialize RAGSystem
  3) Try to load FAISS index
     - If missing: build embeddings + create vector DB (build_index)
  4) Prompt user for ONE question
  5) Run retrieval
     - If similarity >= threshold -> normal RAG model (llama-3.1-8b-instant)
     - Else -> use tool-calling model (openai/gpt-oss-120b) via GroqClient tool-calling method
  6) Always send email with the final output
"""

import sys
import argparse
from dotenv import load_dotenv
from rag_system import RAGSystem


def main():
    # Load environment variables
    load_dotenv()

    parser = argparse.ArgumentParser(description="RAG System (Auto-load/build index, single question)")
    parser.add_argument("--corpus", type=str, default="qa_corpus.xlsx", help="Path to corpus Excel file")
    parser.add_argument("--threshold", type=float, default=0.7, help="Similarity threshold (0-1)")
    parser.add_argument("--chunk-size", type=int, default=2000, help="Chunk size in characters")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve")
    args = parser.parse_args()

    print("=" * 60)
    print("RAG System - FAISS + Groq (Single Question Mode)")
    print("=" * 60)

    # Initialize RAG system
    rag = RAGSystem(
        corpus_path=args.corpus,
        chunk_size=args.chunk_size,
        similarity_threshold=args.threshold,
        top_k=args.top_k
    )

    # Load index; if missing, build it automatically
    try:
        rag.load_index()
        print("✓ Vector index loaded successfully\n")
    except FileNotFoundError:
        print("⚠ Vector index not found. Building index now (embeddings + FAISS)...")
        stats = rag.build_index()
        print("✓ Index built successfully")
        print("Index Statistics:")
        for k, v in stats.items():
            print(f"  {k}: {v}")
        print()

    # Ask user for a single question
    try:
        user_query = input("Enter your question: ").strip()
        if not user_query:
            print("No question provided. Exiting.")
            return
    except KeyboardInterrupt:
        print("\nExiting.")
        return

    print("\nProcessing...\n")

    # We will override the default rag.query behavior to match your new requirement:
    # - If similarity >= threshold -> normal RAG model
    # - Else -> tool-calling GPT model
    #
    # Assumption: your rag_system.py has access to:
    #   rag.vector_store.search(...)
    #   rag.groq_client.generate_rag_response(...)
    #   rag.groq_client.generate_response_with_tool_calling(...)
    #   rag.email_sender.send_response_email(...)
    #
    # If your class uses different attribute names, adjust accordingly.

    try:
        results = rag.vector_store.search(user_query, k=rag.top_k)

        if not results:
            # If nothing retrieved, we treat as below threshold -> tool-calling GPT model
            max_score = 0.0
            method = "ToolCalling (No Results)"

            # Minimal tool list example (empty). You can plug real tools here later.
            tool_resp = rag.groq_client.generate_response_with_tool_calling(
                query=user_query,
                tools=[],
                model="openai/gpt-oss-120b"
            )
            final_answer = tool_resp.get("content", "") or "No response generated."

        else:
            chunks = [chunk for chunk, score in results]
            scores = [score for chunk, score in results]
            max_score = max(scores)

            if max_score >= rag.similarity_threshold:
                method = "RAG (llama-3.1-8b-instant)"
                final_answer = rag.groq_client.generate_rag_response(
                    query=user_query,
                    context_chunks=chunks,
                    model="llama-3.1-8b-instant"
                )
            else:
                method = "ToolCalling (openai/gpt-oss-120b)"
                # Minimal tool list example (empty). You can plug real tools here later.
                tool_resp = rag.groq_client.generate_response_with_tool_calling(
                    query=user_query,
                    tools=[],
                    model="openai/gpt-oss-120b"
                )
                final_answer = tool_resp.get("content", "") or "No response generated."

        # Print output
        print("=" * 60)
        print(f"Method: {method}")
        print(f"Similarity Score: {max_score:.4f}")
        print("=" * 60)
        print(final_answer)
        print("=" * 60)

        # Always send email
        email_sent = rag.email_sender.send_response_email(
            query=user_query,
            response=final_answer,
            method=method,
            similarity_score=max_score
        )

        if email_sent:
            print("\n✓ Response sent via email")
        else:
            print("\n✗ Email not sent (check email configuration / logs)")

    except Exception as e:
        print(f"\nError: {e}")
        # Attempt to email the error as well
        try:
            rag.email_sender.send_error_email(str(e))
        except Exception:
            pass
        sys.exit(1)


if __name__ == "__main__":
    main()
