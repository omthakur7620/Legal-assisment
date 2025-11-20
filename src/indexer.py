"""
Indexer: Load cases, create embeddings, save to FAISS
"""
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import os
from typing import Tuple, List, Dict


class LegalCaseIndexer:
    def __init__(self, model_name: str = 'sentence-transformers/all-MiniLM-L6-v2'):
        """Initialize with embedding model"""
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = 384  # all-MiniLM-L6-v2 produces 384-dim embeddings
        
    def load_cases(self, csv_path: str) -> pd.DataFrame:
        """Load cases from CSV"""
        print(f"\nLoading cases from: {csv_path}")
        df = pd.read_csv(csv_path)
        print(f"✓ Loaded {len(df)} cases")
        return df
    
    def prepare_text_for_embedding(self, row: pd.Series) -> str:
        """Combine relevant fields for better retrieval"""
        # Build rich text from multiple fields
        parts = []
        
        if pd.notna(row.get('case_name')):
            parts.append(f"Case: {row['case_name']}")
        
        if pd.notna(row.get('summary')):
            parts.append(f"Summary: {row['summary']}")
        
        if pd.notna(row.get('key_legal_issues')):
            parts.append(f"Issues: {row['key_legal_issues']}")
        
        if pd.notna(row.get('legal_principles')):
            parts.append(f"Principles: {row['legal_principles']}")
        
        if pd.notna(row.get('ruling')):
            parts.append(f"Ruling: {row['ruling']}")
        
        return " ".join(parts)
    
    def create_embeddings(self, df: pd.DataFrame) -> Tuple[np.ndarray, List[Dict]]:
        """Create embeddings and metadata for all cases"""
        print("\nCreating embeddings...")
        
        # Prepare texts
        texts = [self.prepare_text_for_embedding(row) for _, row in df.iterrows()]
        
        # Create embeddings
        embeddings = self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        
        # Prepare metadata (everything we need for citation and display)
        metadata = []
        for _, row in df.iterrows():
            meta = {
                'case_id': row.get('case_id', ''),
                'case_name': row.get('case_name', ''),
                'court': row.get('court', ''),
                'year': row.get('year', ''),
                'date': row.get('date', ''),
                'category': row.get('category', ''),
                'citation': row.get('citation', ''),
                'petitioner': row.get('petitioner', ''),
                'respondent': row.get('respondent', ''),
                'summary': row.get('summary', ''),
                'key_legal_issues': row.get('key_legal_issues', ''),
                'sections_involved': row.get('sections_involved', ''),
                'ruling': row.get('ruling', ''),
                'legal_principles': row.get('legal_principles', ''),
                'precedents_cited': row.get('precedents_cited', ''),
                'full_text_excerpt': row.get('full_text_excerpt', '')
            }
            metadata.append(meta)
        
        print(f"✓ Created {len(embeddings)} embeddings")
        return embeddings, metadata
    
    def build_faiss_index(self, embeddings: np.ndarray) -> faiss.IndexFlatIP:
        """Build FAISS index for fast similarity search"""
        print("\nBuilding FAISS index...")
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        
        # Create index (Inner Product = cosine similarity when normalized)
        index = faiss.IndexFlatIP(self.embedding_dim)
        index.add(embeddings)
        
        print(f"✓ Index built with {index.ntotal} vectors")
        return index
    
    def save_index(self, index: faiss.IndexFlatIP, metadata: List[Dict], 
                   index_path: str = 'vector_db/faiss.index',
                   metadata_path: str = 'vector_db/metadata.pkl'):
        """Save FAISS index and metadata"""
        # Create directory if needed
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        
        print(f"\nSaving index to: {index_path}")
        faiss.write_index(index, index_path)
        
        print(f"Saving metadata to: {metadata_path}")
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata, f)
        
        print("✓ Index and metadata saved successfully!")
    
    def build_and_save(self, csv_path: str):
        """Main pipeline: load → embed → index → save"""
        print("="*60)
        print("BUILDING LEGAL CASE INDEX")
        print("="*60)
        
        # Load data
        df = self.load_cases(csv_path)
        
        # Create embeddings
        embeddings, metadata = self.create_embeddings(df)
        
        # Build FAISS index
        index = self.build_faiss_index(embeddings)
        
        # Save everything
        self.save_index(index, metadata)
        
        print("\n" + "="*60)
        print("✓ INDEX BUILD COMPLETE!")
        print("="*60)


if __name__ == "__main__":
    # Build the index
    indexer = LegalCaseIndexer()
    indexer.build_and_save('data/indian_legal_cases_175.csv')