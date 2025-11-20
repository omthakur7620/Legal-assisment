"""
Generator: Create grounded responses using Groq LLM
"""
from groq import Groq
import os
from dotenv import load_dotenv
from typing import List, Dict


class LegalResponseGenerator:
    def __init__(self):
        """Initialize Groq client"""
        load_dotenv()
        api_key = os.getenv('GROQ_API_KEY')
        
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in .env file")
        
        self.client = Groq(api_key=api_key)
        self.model = "llama-3.3-70b-versatile"
        
        print("✓ Groq LLM initialized\n")
    
    def build_prompt(self, query: str, cases: List[Dict]) -> str:
        """Build a prompt that forces grounded responses"""
        
        # Format retrieved cases
        cases_text = ""
        for i, case in enumerate(cases, 1):
            cases_text += f"\n--- CASE {i} ---\n"
            cases_text += f"Case Name: {case['case_name']}\n"
            cases_text += f"Court: {case['court']}\n"
            cases_text += f"Year: {case['year']}\n"
            
            if case.get('citation'):
                cases_text += f"Citation: {case['citation']}\n"
            
            if case.get('summary'):
                cases_text += f"Summary: {case['summary']}\n"
            
            if case.get('key_legal_issues'):
                cases_text += f"Legal Issues: {case['key_legal_issues']}\n"
            
            if case.get('ruling'):
                cases_text += f"Ruling: {case['ruling']}\n"
            
            if case.get('legal_principles'):
                cases_text += f"Legal Principles: {case['legal_principles']}\n"
            
            cases_text += "\n"
        
        # Build the complete prompt
        prompt = f"""You are an AI legal research assistant for Indian case law. Your job is to help users understand relevant legal precedents.

CRITICAL RULES:
1. Use ONLY the cases provided below - never invent case names or citations
2. Always cite specific case names when making claims
3. If the provided cases don't fully answer the query, clearly state this
4. Use phrases like "According to [Case Name]..." or "In [Case Name], the court held..."
5. Distinguish between facts from cases vs. your interpretation
6. Be helpful but remind users this is not legal advice

RETRIEVED CASES:
{cases_text}

USER QUERY:
{query}

Please provide a response in the following format:

**Relevant Cases Found:**
[List the case names with courts and years]

**Analysis:**
[Analyze the query based on the retrieved cases. Always cite specific case names.]

**Key Takeaways:**
[Summarize the main points in 2-3 bullet points]

**Important Note:**
[Mention limitations and that this is general information, not legal advice]

Now provide your response:"""
        
        return prompt
    
    def generate_response(self, query: str, cases: List[Dict]) -> str:
        """Generate a grounded response using retrieved cases"""
        
        if not cases:
            return self._no_cases_response(query)
        
        print("Generating response with LLM...")
        
        # Build prompt
        prompt = self.build_prompt(query, cases)
        
        # Call Groq API
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a legal research assistant. Always cite sources and never invent case names."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.3,  # Lower temperature for more factual responses
                max_tokens=2000
            )
            
            answer = response.choices[0].message.content
            print("✓ Response generated\n")
            return answer
            
        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    def _no_cases_response(self, query: str) -> str:
        """Response when no relevant cases are found"""
        return f"""**No Relevant Cases Found**

I searched the database but couldn't find cases closely matching your query:
"{query}"

**Suggestions:**
- Try rephrasing your query with different legal terms
- Search for broader legal concepts (e.g., "property dispute" instead of specific details)
- The database contains 175 Indian court cases - your specific scenario might not be covered

**Important Note:**
This is a limited database for demonstration purposes. For actual legal matters, please consult with a qualified legal professional who can research comprehensively and provide proper legal advice."""
    
    def format_final_output(self, query: str, cases: List[Dict], response: str) -> str:
        """Format the complete output nicely"""
        output = []
        output.append("="*70)
        output.append("LEGAL RESEARCH ASSISTANT - RESPONSE")
        output.append("="*70)
        output.append(f"\n📝 YOUR QUERY:\n{query}\n")
        output.append(f"🔍 CASES RETRIEVED: {len(cases)}\n")
        output.append("-"*70)
        output.append(response)
        output.append("\n" + "="*70)
        output.append("⚠️  DISCLAIMER: This is for informational purposes only and does not")
        output.append("constitute legal advice. Consult a qualified lawyer for your specific situation.")
        output.append("="*70)
        
        return "\n".join(output)


if __name__ == "__main__":
    # Test generator with dummy data
    generator = LegalResponseGenerator()
    
    test_query = "tenant rights in eviction case"
    test_cases = [
        {
            'case_name': 'Test Case vs. Example',
            'court': 'Supreme Court',
            'year': '2020',
            'citation': 'Test 123',
            'summary': 'This is a test case about tenant rights.',
            'ruling': 'Tenant has protection rights.'
        }
    ]
    
    response = generator.generate_response(test_query, test_cases)
    print(generator.format_final_output(test_query, test_cases, response))