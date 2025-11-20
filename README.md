# AI Legal Research Assistant for Indian Case Law

A RAG (Retrieval-Augmented Generation) system that helps users find relevant Indian court judgments for their legal scenarios.

## 📊 Dataset

**Source:** Indian Legal Cases Dataset (175 cases)
- **Courts:** Supreme Court and various High Courts across India
- **Year Range:** 1973-2024
- **Categories:** Property Law, Constitutional Law, Criminal Law, Civil Law, Labor Law, Family Law, Tax Law, Consumer Law, and more
- **Format:** CSV with 19 fields including case details, summaries, rulings, and legal principles

## 🏗️ System Architecture

### 3-Step RAG Pipeline:

1. **Indexing** (`src/indexer.py`)
   - Loads cases from CSV
   - Creates embeddings using Sentence-BERT
   - Builds FAISS vector index for fast similarity search

2. **Retrieval** (`src/retriever.py`)
   - Takes user query
   - Searches FAISS index with cosine similarity
   - Returns top 5 most relevant cases with metadata

3. **Generation** (`src/generator.py`)
   - Uses Groq API (Llama 3.1 70B)
   - Generates grounded responses citing specific cases
   - Prevents hallucination through strict prompting

## 🛠️ Technical Stack

- **Language:** Python 3.13.5
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (384-dim, local)
- **Vector DB:** FAISS (Facebook AI Similarity Search)
- **LLM:** Groq API with Llama 3.1 70B Versatile
- **Libraries:** pandas, sentence-transformers, faiss-cpu, groq, python-dotenv

## 🚀 Setup & Installation

### 1. Clone/Download the project

### 2. Install dependencies:
```bash
pip install -r requirements.txt
```

### 3. Set up environment:
Create a `.env` file:
```
GROQ_API_KEY=your_groq_api_key_here
```

### 4. Prepare data:
Place your `indian_legal_cases_175.csv` in the `data/` folder

### 5. Build the index:
```bash
python src/indexer.py
```
This creates FAISS index and metadata in `vector_db/` folder (takes ~2-3 minutes)

## 📖 Usage

### Run demo queries:
```bash
python main.py
# Choose option 1 for demo
```

### Interactive mode:
```bash
python main.py
# Choose option 2 for interactive
```

### Command line query:
```bash
python main.py "tenant eviction rights in Mumbai"
```

## 🎯 Example Query & Output

**Input:**
```
A tenant in Mumbai has been living in an apartment for 10 years. 
The landlord wants to evict without proper notice. What are the tenant's rights?
```

**Output:**
```
📝 YOUR QUERY:
A tenant in Mumbai has been living in an apartment for 10 years...

🔍 CASES RETRIEVED: 3

**Relevant Cases Found:**
1. Delhi Rent Control Act vs. Tenant Rights (Supreme Court, 1995)
2. Mumbai Tenancy Protection (Bombay High Court, 2010)

**Analysis:**
According to Delhi Rent Control Act vs. Tenant Rights, long-term tenants 
with over 5 years of continuous occupation have enhanced protection rights...

**Key Takeaways:**
- Long-term tenants require minimum 3 months notice
- Specific grounds needed for eviction
- Tenant can challenge in court

**Important Note:**
This is based on similar cases. Your specific circumstances may vary...
```

## 🔒 Preventing Hallucination

Our system prevents LLM hallucinations through:

1. **Strict Prompting:** Instructions to use ONLY retrieved cases
2. **Citation Requirements:** Must cite specific case names
3. **Structured Output:** Forces consistent format with citations
4. **No-Cases Handling:** Explicit response when no relevant cases found
5. **Low Temperature:** Set to 0.3 for factual responses

## 🎓 How Retrieval Works

1. User query converted to 384-dim embedding
2. FAISS performs cosine similarity search
3. Returns cases with similarity score > 0.3
4. Cases ranked by relevance
5. Top 5 passed to LLM with full metadata

**Text for embedding combines:**
- Case name
- Summary
- Key legal issues
- Legal principles
- Ruling

This ensures comprehensive matching.

## ⚠️ Limitations

- **Small Dataset:** Only 175 cases (real-world systems need thousands)
- **No Metadata Filtering:** Can't filter by court, year, or category yet
- **Basic Retrieval:** No hybrid search or reranking
- **General Guidance:** Not a substitute for professional legal advice
- **Limited Coverage:** May not cover all legal scenarios

## 🚀 Future Improvements

1. **Larger Dataset:** Scale to 10,000+ cases
2. **Metadata Filtering:** Filter by court, year, category, jurisdiction
3. **Hybrid Search:** Combine vector + keyword search (BM25)
4. **Reranking:** Use cross-encoder for better relevance
5. **Query Enhancement:** Extract legal concepts, expand queries
6. **Confidence Scoring:** Show retrieval confidence levels
7. **Citation Verification:** Cross-check case citations
8. **Multi-turn Conversations:** Remember context across queries

## 📁 Project Structure

```
legal-assistant/
├── data/
│   └── indian_legal_cases_175.csv
├── vector_db/
│   ├── faiss.index
│   └── metadata.pkl
├── src/
│   ├── indexer.py          # Build index
│   ├── retriever.py        # Search cases
│   └── generator.py        # Generate responses
├── main.py                 # Main entry point
├── .env                    # API keys
├── requirements.txt        # Dependencies
└── README.md              # This file
```

## 🤝 Contributing

This is a demonstration project. For production use:
- Expand dataset significantly
- Add comprehensive testing
- Implement error handling for all edge cases
- Add logging and monitoring
- Consider legal compliance requirements

## ⚖️ Disclaimer

This tool is for **educational and research purposes only**. It does not constitute legal advice. For actual legal matters, always consult with a qualified legal professional.

---

**Built with:** Python 3.13.5 | Sentence-BERT | FAISS | Groq API
**Time to build:** ~3-4 hours