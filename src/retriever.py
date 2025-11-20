"""
Retriever: Search for relevant cases using FAISS
"""
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Tuple


class LegalCaseRetriever:
    def __init__(self, 
                 index_path: str = 'vector_db/faiss.index',
                 metadata_path: str = 'vector_db/metadata.pkl',
                 model_name: str = 'sentence-transformers/all-MiniLM-L6-v2'):
        """Initialize retriever with saved index and metadata"""
        print("Loading retriever...")
        
        # Load embedding model (same as indexer)
        self.model = SentenceTransformer(model_name)
        
        # Load FAISS index
        print(f"Loading index from: {index_path}")
        self.index = faiss.read_index(index_path)
        
        # Load metadata
        print(f"Loading metadata from: {metadata_path}")
        with open(metadata_path, 'rb') as f:
            self.metadata = pickle.load(f)
        
        print(f"✓ Loaded {self.index.ntotal} cases\n")
    
    def search(self, query: str, top_k: int = 5, 
               min_similarity: float = 0.3) -> List[Dict]:
        """
        Search for relevant cases
        
        Args:
            query: User's legal scenario/question
            top_k: Number of cases to retrieve
            min_similarity: Minimum similarity threshold (0-1)
        
        Returns:
            List of relevant cases with metadata and scores
        """
        print(f"Searching for: '{query}'")
        
        # Create query embedding
        query_embedding = self.model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_embedding)
        
        # Search in FAISS
        similarities, indices = self.index.search(query_embedding, top_k)
        
        # Prepare results
        results = []
        for idx, score in zip(indices[0], similarities[0]):
            # Filter by minimum similarity
            if score >= min_similarity:
                case = self.metadata[idx].copy()
                case['similarity_score'] = float(score)
                results.append(case)
        
        print(f"✓ Found {len(results)} relevant cases (similarity >= {min_similarity})\n")
        return results
    
    def format_case_for_display(self, case: Dict) -> str:
        """Format a single case for readable display"""
        lines = []
        lines.append(f"📋 {case['case_name']}")
        lines.append(f"   Court: {case['court']} | Year: {case['year']}")
        
        if case.get('citation'):
            lines.append(f"   Citation: {case['citation']}")
        
        lines.append(f"   Similarity: {case['similarity_score']:.3f}")
        
        if case.get('category'):
            lines.append(f"   Category: {case['category']}")
        
        if case.get('summary'):
            summary = case['summary'][:200] + "..." if len(case['summary']) > 200 else case['summary']
            lines.append(f"   Summary: {summary}")
        
        return "\n".join(lines)
    
    def format_case_for_llm(self, case: Dict) -> str:
        """Format case for LLM consumption (more complete info)"""
        parts = [
            f"Case Name: {case['case_name']}",
            f"Court: {case['court']}",
            f"Year: {case['year']}",
        ]
        
        if case.get('citation'):
            parts.append(f"Citation: {case['citation']}")
        
        if case.get('petitioner') and case.get('respondent'):
            parts.append(f"Parties: {case['petitioner']} vs {case['respondent']}")
        
        if case.get('summary'):
            parts.append(f"Summary: {case['summary']}")
        
        if case.get('key_legal_issues'):
            parts.append(f"Legal Issues: {case['key_legal_issues']}")
        
        if case.get('sections_involved'):
            parts.append(f"Sections Involved: {case['sections_involved']}")
        
        if case.get('ruling'):
            parts.append(f"Ruling: {case['ruling']}")
        
        if case.get('legal_principles'):
            parts.append(f"Legal Principles: {case['legal_principles']}")
        
        if case.get('precedents_cited'):
            parts.append(f"Precedents Cited: {case['precedents_cited']}")
        
        return "\n".join(parts)
    
    def display_results(self, results: List[Dict]):
        """Print results in a nice format"""
        if not results:
            print("❌ No relevant cases found.")
            return
        
        print("="*70)
        print(f"RETRIEVED {len(results)} RELEVANT CASES")
        print("="*70)
        
        for i, case in enumerate(results, 1):
            print(f"\n[{i}] {self.format_case_for_display(case)}")
        
        print("\n" + "="*70)


if __name__ == "__main__":
    # Test retrieval
    retriever = LegalCaseRetriever()
    
    # Test query
    query = "tenant eviction without proper notice rights protection"
    results = retriever.search(query, top_k=5)
    retriever.display_results(results)