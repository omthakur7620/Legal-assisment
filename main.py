"""
Main script: Run the complete RAG pipeline
"""
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from retriever import LegalCaseRetriever
from generator import LegalResponseGenerator


class LegalAssistant:
    def __init__(self):
        """Initialize the complete RAG system"""
        print("\n" + "="*70)
        print("INITIALIZING AI LEGAL RESEARCH ASSISTANT")
        print("="*70 + "\n")
        
        self.retriever = LegalCaseRetriever()
        self.generator = LegalResponseGenerator()
        
        print("="*70)
        print("✓ SYSTEM READY")
        print("="*70 + "\n")
    
    def answer_query(self, query: str, top_k: int = 5, show_retrieved: bool = False):
        """
        Complete pipeline: retrieve cases → generate response
        
        Args:
            query: User's legal question
            top_k: Number of cases to retrieve
            show_retrieved: Whether to display retrieved cases separately
        """
        print(f"\n{'='*70}")
        print(f"PROCESSING QUERY")
        print(f"{'='*70}\n")
        
        # Step 1: Retrieve relevant cases
        print("STEP 1: Searching for relevant cases...")
        cases = self.retriever.search(query, top_k=top_k)
        
        # Optional: Display retrieved cases
        if show_retrieved and cases:
            self.retriever.display_results(cases)
            print()
        
        # Step 2: Generate response
        print("STEP 2: Generating legal analysis...\n")
        response = self.generator.generate_response(query, cases)
        
        # Step 3: Format and display
        final_output = self.generator.format_final_output(query, cases, response)
        print(final_output)
        
        return response


def run_demo_queries():
    """Run demonstration with 3 example queries"""
    assistant = LegalAssistant()
    
    # Demo queries covering different legal areas
    demo_queries = [
        {
            "query": "A tenant in Mumbai has been living in an apartment for 10 years. The landlord wants to evict without proper notice. What are the tenant's rights?",
            "description": "Property Law - Tenant Rights"
        },
        {
            "query": "Can an employer terminate an employee without notice period or severance pay? What are the legal protections?",
            "description": "Labor Law - Employment Termination"
        },
        {
            "query": "What are the legal requirements for property sale agreement? Can buyer back out after signing?",
            "description": "Contract Law - Property Sale"
        }
    ]
    
    print("\n" + "🎯 "*25)
    print("RUNNING DEMO QUERIES")
    print("🎯 "*25 + "\n")
    
    for i, demo in enumerate(demo_queries, 1):
        print(f"\n{'#'*70}")
        print(f"DEMO QUERY {i}: {demo['description']}")
        print(f"{'#'*70}")
        
        assistant.answer_query(demo['query'], top_k=5, show_retrieved=False)
        
        # Pause between queries
        if i < len(demo_queries):
            print("\n\n" + "⏸️  "*25)
            input("Press Enter to continue to next query...")
            print("⏸️  "*25 + "\n\n")
    
    print("\n" + "✅ "*25)
    print("DEMO COMPLETE!")
    print("✅ "*25 + "\n")


def interactive_mode():
    """Interactive mode for custom queries"""
    assistant = LegalAssistant()
    
    print("\n" + "💬 "*25)
    print("INTERACTIVE MODE")
    print("💬 "*25)
    print("\nType your legal questions. Type 'exit' or 'quit' to stop.\n")
    
    while True:
        try:
            query = input("\n🔍 Your Question: ").strip()
            
            if query.lower() in ['exit', 'quit', 'q']:
                print("\n👋 Thank you for using the Legal Research Assistant!\n")
                break
            
            if not query:
                print("⚠️  Please enter a question.")
                continue
            
            assistant.answer_query(query, top_k=5, show_retrieved=False)
            
        except KeyboardInterrupt:
            print("\n\n👋 Thank you for using the Legal Research Assistant!\n")
            break
        except Exception as e:
            print(f"\n❌ Error: {str(e)}\n")


def main():
    """Main entry point"""
    print("\n" + "⚖️  "*25)
    print("AI LEGAL RESEARCH ASSISTANT FOR INDIAN CASE LAW")
    print("⚖️  "*25)
    
    if len(sys.argv) > 1:
        # Command line query
        query = " ".join(sys.argv[1:])
        assistant = LegalAssistant()
        assistant.answer_query(query, top_k=5, show_retrieved=True)
    else:
        # Choose mode
        print("\nChoose mode:")
        print("1. Run demo queries (3 examples)")
        print("2. Interactive mode (ask your own questions)")
        print("3. Exit")
        
        choice = input("\nEnter choice (1/2/3): ").strip()
        
        if choice == '1':
            run_demo_queries()
        elif choice == '2':
            interactive_mode()
        else:
            print("\n👋 Goodbye!\n")


if __name__ == "__main__":
    main()