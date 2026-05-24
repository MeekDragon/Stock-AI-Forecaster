import os
import pypdf
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("[vector_store] Warning: faiss-cpu not found. Falling back to NumPy-based cosine similarity.")

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    print("[vector_store] Warning: sentence-transformers not found. Text search will use keyword matching.")

class PDFProcessor:
    """
    Utility module to read and process PDF documents.
    Extracts text contents and divides it into coherent chunks with overlap.
    """
    @staticmethod
    def extract_text_from_pdf(pdf_path: str) -> str:
        """
        Extract raw text content from a local PDF file.
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found at: {pdf_path}")
            
        print(f"[PDFProcessor] Extracting text from PDF: {pdf_path}")
        text = ""
        try:
            with open(pdf_path, 'rb') as f:
                reader = pypdf.PdfReader(f)
                num_pages = len(reader.pages)
                print(f"[PDFProcessor] Pages detected: {num_pages}")
                for page_num in range(num_pages):
                    page = reader.pages[page_num]
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            return text
        except Exception as e:
            print(f"[PDFProcessor] Error reading PDF {pdf_path}: {e}")
            raise e

    @staticmethod
    def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
        """
        Split a block of text into smaller overlapping chunks based on words.
        
        Args:
            text: Raw document text string.
            chunk_size: Target number of words per chunk.
            overlap: Word overlap between adjacent chunks.
        """
        words = text.split()
        chunks = []
        if len(words) <= chunk_size:
            return [text] if len(text.strip()) > 0 else []
            
        i = 0
        while i < len(words):
            chunk_words = words[i:i + chunk_size]
            chunk = " ".join(chunk_words)
            chunks.append(chunk)
            i += (chunk_size - overlap)
            
        print(f"[PDFProcessor] Created {len(chunks)} text chunks.")
        return chunks

class VectorStore:
    """
    Retrieval-Augmented Generation (RAG) Database utilizing sentence-transformers and FAISS.
    Saves document chunks as vector embeddings and performs context retrieval.
    """
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2', save_dir: str = 'rag_storage'):
        self.save_dir = save_dir
        self.model_name = model_name
        self.chunks: List[str] = []
        self.metadata: List[Dict[str, Any]] = []
        self.embeddings: Optional[np.ndarray] = None
        self.index = None
        
        # Create output directory
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
            
        # Lazy load embedding model to speed up interface load time
        self.model = None

    def _load_model(self):
        if self.model is None:
            if SENTENCE_TRANSFORMERS_AVAILABLE:
                print(f"[VectorStore] Loading SentenceTransformer: {self.model_name} (this will execute once)")
                self.model = SentenceTransformer(self.model_name)
            else:
                print("[VectorStore] SentenceTransformer is not installed. Models cannot be loaded.")

    def add_document(self, file_path: str, document_name: str):
        """
        Process a PDF document, chunk it, generate embeddings, and index into FAISS.
        """
        self._load_model()
        
        # 1. Extract text and chunk
        text = PDFProcessor.extract_text_from_pdf(file_path)
        chunks = PDFProcessor.chunk_text(text)
        
        if not chunks:
            print(f"[VectorStore] No text chunks extracted from {document_name}. Skipping indexing.")
            return
            
        # 2. Add chunks to local collection
        start_idx = len(self.chunks)
        self.chunks.extend(chunks)
        
        # Add metadata for retrieval references
        for i, chunk in enumerate(chunks):
            self.metadata.append({
                'source': document_name,
                'chunk_index': start_idx + i,
                'snippet': chunk[:100] + "..."
            })
            
        # 3. Generate embeddings
        print(f"[VectorStore] Generating embeddings for {len(chunks)} new chunks...")
        if SENTENCE_TRANSFORMERS_AVAILABLE and self.model is not None:
            new_embeddings = self.model.encode(chunks, show_progress_bar=False)
            new_embeddings = np.array(new_embeddings, dtype=np.float32)
            
            if self.embeddings is None:
                self.embeddings = new_embeddings
            else:
                self.embeddings = np.vstack([self.embeddings, new_embeddings])
                
            # 4. Build or update FAISS Index
            d = self.embeddings.shape[1]
            if FAISS_AVAILABLE:
                self.index = faiss.IndexFlatL2(d)
                self.index.add(self.embeddings)
                print(f"[VectorStore] FAISS index created/updated with {self.index.ntotal} total entries.")
            else:
                print(f"[VectorStore] Index updated with {len(self.chunks)} entries (using Numpy fallback search).")
        else:
            print("[VectorStore] Embeddings generation skipped (libraries missing). Local keywords will be used.")

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Query the vector index to retrieve the most semantically relevant text chunks.
        """
        if not self.chunks:
            return []
            
        self._load_model()
        
        results = []
        # Case A: Semantic vector search using FAISS or numpy fallback
        if SENTENCE_TRANSFORMERS_AVAILABLE and self.model is not None and self.embeddings is not None:
            query_vector = self.model.encode([query], show_progress_bar=False)
            query_vector = np.array(query_vector, dtype=np.float32)
            
            if FAISS_AVAILABLE and self.index is not None:
                distances, indices = self.index.search(query_vector, min(top_k, len(self.chunks)))
                for dist, idx in zip(distances[0], indices[0]):
                    if idx != -1 and idx < len(self.chunks):
                        results.append({
                            'text': self.chunks[idx],
                            'score': float(1.0 / (1.0 + dist)),  # map L2 distance to score
                            'metadata': self.metadata[idx]
                        })
            else:
                # Cosine Similarity numpy fallback
                norms_embeddings = np.linalg.norm(self.embeddings, axis=1)
                norm_query = np.linalg.norm(query_vector[0])
                if norm_query > 0:
                    similarities = np.dot(self.embeddings, query_vector[0]) / (norms_embeddings * norm_query + 1e-8)
                    top_indices = np.argsort(similarities)[::-1][:top_k]
                    for idx in top_indices:
                        results.append({
                            'text': self.chunks[idx],
                            'score': float(similarities[idx]),
                            'metadata': self.metadata[idx]
                        })
                        
        # Case B: Standard TF-IDF / Keyword search fallback if models are missing
        if not results:
            # Keyword matching fallback
            query_words = query.lower().split()
            matched_scores = []
            for idx, chunk in enumerate(self.chunks):
                chunk_lower = chunk.lower()
                matches = sum(1 for w in query_words if w in chunk_lower)
                if matches > 0:
                    matched_scores.append((matches, idx))
            
            matched_scores.sort(reverse=True, key=lambda x: x[0])
            for score, idx in matched_scores[:top_k]:
                results.append({
                    'text': self.chunks[idx],
                    'score': float(score / len(query_words)),
                    'metadata': self.metadata[idx]
                })
                
        return results

    def get_context_sentiment_vector(self, ticker: str, top_k: int = 5) -> np.ndarray:
        """
        Generate a qualitative context embedding for a given stock ticker.
        This provides the Fusion Engine with a semantic feature representing the RAG state.
        
        Returns:
            np.ndarray: Vector of size [embedding_dimension] or a sentiment feature vector.
        """
        self._load_model()
        
        # Vector size defaults to sentence transformer output (384 for all-MiniLM-L6-v2) or fallback of 8 features
        d = 384 if SENTENCE_TRANSFORMERS_AVAILABLE else 8
        default_vector = np.zeros(d, dtype=np.float32)
        
        if not self.chunks:
            return default_vector
            
        # Search the vector database for terms related to ticker health, financial growth, and market risks
        queries = [f"{ticker} quarterly earnings growth financial outlook", f"{ticker} risk factors debt revenue", "market sentiment management insights"]
        all_embeddings = []
        
        for q in queries:
            hits = self.search(q, top_k=top_k)
            for hit in hits:
                if SENTENCE_TRANSFORMERS_AVAILABLE and self.embeddings is not None:
                    chunk_idx = hit['metadata']['chunk_index']
                    all_embeddings.append(self.embeddings[chunk_idx])
                else:
                    # In mock environment, simulate some context values
                    score = hit['score']
                    all_embeddings.append(np.random.uniform(-score, score, d))
                    
        if all_embeddings:
            # Return mean context semantic vector to serve as features for prediction network
            return np.mean(all_embeddings, axis=0)
        return default_vector
