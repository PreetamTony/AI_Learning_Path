import os
import json
import requests
from typing import List, Dict, Any, Optional
from groq import Groq
from datetime import datetime, timedelta
import time
from abc import ABC, abstractmethod
from dotenv import load_dotenv

# ==================== CONFIGURATION ====================
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

class Config:
    GROQ_API_KEY = GROQ_API_KEY
    GROQ_MODEL = GROQ_MODEL
    PUBMED_API_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    CLINICAL_TRIALS_URL = "https://clinicaltrials.gov/api/v2/studies"

# ==================== TOOLS ====================
class MedicalTools:
    @staticmethod
    def search_pubmed(query: str, max_results: int = 10) -> List[Dict]:
        """Search PubMed for articles matching query"""
        try:
            # Search for article IDs
            search_url = f"{Config.PUBMED_API_URL}/esearch.fcgi"
            params = {
                "db": "pubmed",
                "term": query,
                "retmax": max_results,
                "retmode": "json",
                "sort": "relevance"
            }
            response = requests.get(search_url, params=params)
            data = response.json()
            
            id_list = data.get("esearchresult", {}).get("idlist", [])
            
            if not id_list:
                return []
            
            # Get article details
            fetch_url = f"{Config.PUBMED_API_URL}/efetch.fcgi"
            params = {
                "db": "pubmed",
                "id": ",".join(id_list),
                "retmode": "xml"
            }
            response = requests.get(fetch_url, params=params)
            
            # Parse XML (simplified - in production use proper XML parser)
            articles = []
            for article_id in id_list[:5]:  # Limit to top 5
                articles.append({
                    "id": article_id,
                    "title": f"Article {article_id} - {query} related",  # Simplified
                    "abstract": f"Abstract content for {article_id}",
                    "url": f"https://pubmed.ncbi.nlm.nih.gov/{article_id}/"
                })
            
            return articles
        except Exception as e:
            print(f"PubMed search error: {e}")
            return []
    
    @staticmethod
    def get_article_details(pubmed_id: str) -> Dict:
        """Get detailed information about a specific article"""
        try:
            fetch_url = f"{Config.PUBMED_API_URL}/efetch.fcgi"
            params = {
                "db": "pubmed",
                "id": pubmed_id,
                "retmode": "xml"
            }
            response = requests.get(fetch_url, params=params)
            return {
                "id": pubmed_id,
                "title": f"Article {pubmed_id} details",
                "abstract": "Detailed abstract...",
                "authors": ["Author 1", "Author 2"],
                "journal": "Journal Name",
                "publication_date": "2024-01-01"
            }
        except Exception as e:
            print(f"Article details error: {e}")
            return {}
    
    @staticmethod
    def search_clinical_trials(condition: str) -> List[Dict]:
        """Search clinical trials for a condition"""
        try:
            params = {
                "query.term": condition,
                "fields": "NCTId,BriefTitle,Status,Phase,Condition",
                "pageSize": 5
            }
            response = requests.get(Config.CLINICAL_TRIALS_URL, params=params)
            data = response.json()
            
            trials = data.get("studies", [])
            results = []
            for trial in trials[:5]:
                protocol = trial.get("protocolSection", {})
                results.append({
                    "nct_id": protocol.get("identificationModule", {}).get("nctId", ""),
                    "title": protocol.get("identificationModule", {}).get("briefTitle", ""),
                    "status": protocol.get("statusModule", {}).get("overallStatus", ""),
                    "phase": protocol.get("designModule", {}).get("phases", [])
                })
            return results
        except Exception as e:
            print(f"Clinical trials search error: {e}")
            return []
    
    @staticmethod
    def check_drug_interactions(drug1: str, drug2: str) -> Dict:
        """Check interactions between two drugs"""
        # Simplified - in production, use DrugBank or similar API
        interactions = {
            "drug1": drug1,
            "drug2": drug2,
            "interaction_level": "Moderate",
            "description": f"Potential interaction between {drug1} and {drug2}",
            "recommendation": "Monitor patient closely"
        }
        return interactions
    
    @staticmethod
    def get_medical_guidelines(condition: str) -> Dict:
        """Get treatment guidelines for a condition"""
        # Simplified - in production, use clinical guidelines API
        guidelines = {
            "condition": condition,
            "guidelines": [
                f"First-line treatment for {condition}: Standard therapy",
                f"Second-line options for {condition}: Alternative treatments",
                "Consider patient-specific factors"
            ],
            "updated": "2024"
        }
        return guidelines

# ==================== BASE CLASS ====================
class MedicalResearchSystem(ABC):
    def __init__(self):
        self.client = Groq(api_key=Config.GROQ_API_KEY)
        self.tools = MedicalTools()
        self.conversation_history = []
    
    @abstractmethod
    def process_query(self, query: str) -> str:
        pass

# ==================== WORKFLOW IMPLEMENTATION ====================
class MedicalWorkflow(MedicalResearchSystem):
    """Fixed, predictable steps: Step 1 → Step 2 → Step 3"""
    
    def process_query(self, query: str) -> str:
        print("\n" + "="*50)
        print("WORKFLOW MODE - Fixed Steps")
        print("="*50)
        
        # Step 1: Parse query
        print("\n[STEP 1] Parsing query...")
        parsed = self._parse_query(query)
        print(f"Extracted terms: {parsed}")
        
        # Step 2: Search PubMed
        print("\n[STEP 2] Searching PubMed...")
        articles = self.tools.search_pubmed(query, max_results=5)
        print(f"Found {len(articles)} articles")
        
        # Step 3: Analyze results
        print("\n[STEP 3] Analyzing results...")
        analysis = self._analyze_articles(articles, parsed)
        
        # Step 4: Generate summary
        print("\n[STEP 4] Generating summary...")
        summary = self._generate_summary(query, articles, analysis)
        
        # Step 5: Clinical recommendations
        print("\n[STEP 5] Generating recommendations...")
        recommendations = self._generate_recommendations(query, articles)
        
        # Combine results
        final_response = {
            "query": query,
            "parsed_terms": parsed,
            "articles": articles,
            "analysis": analysis,
            "summary": summary,
            "recommendations": recommendations,
            "mode": "workflow"
        }
        
        return self._format_response(final_response)
    
    def _parse_query(self, query: str) -> Dict:
        """Parse medical query to extract key terms"""
        prompt = f"""
        Parse this medical query and extract key terms:
        Query: {query}
        
        Extract:
        1. Main condition/disease
        2. Symptoms (if any)
        3. Treatment mentioned (if any)
        4. Population (if any)
        5. Timeframe (if any)
        
        Return as JSON.
        """
        
        response = self.client.chat.completions.create(
            model=Config.GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1
        )
        
        try:
            result = json.loads(response.choices[0].message.content)
        except:
            result = {
                "condition": query[:50],
                "symptoms": "Not specified",
                "treatment": "Not specified",
                "population": "General",
                "timeframe": "Last 5 years"
            }
        
        return result
    
    def _analyze_articles(self, articles: List[Dict], parsed: Dict) -> List[Dict]:
        """Analyze articles for relevance"""
        analysis_results = []
        
        for article in articles:
            # Simplified relevance scoring
            relevance_score = 8  # Default high relevance
            analysis_results.append({
                "article_id": article.get("id", ""),
                "title": article.get("title", ""),
                "relevance_score": relevance_score,
                "relevance_reason": f"Matches {parsed.get('condition', 'query')}",
                "confidence": "High"
            })
        
        return analysis_results
    
    def _generate_summary(self, query: str, articles: List[Dict], analysis: List[Dict]) -> str:
        """Generate summary using LLM"""
        prompt = f"""
        Generate a concise medical summary based on:
        Query: {query}
        Articles found: {len(articles)}
        Analysis: {json.dumps(analysis[:3], indent=2)}
        
        Provide a 3-4 sentence summary of the current evidence.
        """
        
        response = self.client.chat.completions.create(
            model=Config.GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=150
        )
        
        return response.choices[0].message.content
    
    def _generate_recommendations(self, query: str, articles: List[Dict]) -> str:
        """Generate clinical recommendations"""
        prompt = f"""
        Based on the following query and research, provide clinical recommendations:
        Query: {query}
        Articles found: {len(articles)}
        
        Provide 3 evidence-based recommendations.
        """
        
        response = self.client.chat.completions.create(
            model=Config.GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=150
        )
        
        return response.choices[0].message.content
    
    def _format_response(self, data: Dict) -> str:
        """Format workflow response"""
        output = "\n" + "="*50 + "\n"
        output += "📋 WORKFLOW RESULTS\n"
        output += "="*50 + "\n\n"
        
        output += f"🔍 Query: {data['query']}\n\n"
        
        output += "📊 Query Analysis:\n"
        for key, value in data['parsed_terms'].items():
            output += f"   - {key}: {value}\n"
        
        output += f"\n📄 Articles Found: {len(data['articles'])}\n"
        
        if data['articles']:
            output += "\n📑 Top Articles:\n"
            for idx, article in enumerate(data['articles'][:3], 1):
                output += f"   {idx}. {article.get('title', 'No title')}\n"
                output += f"      ID: {article.get('id', 'N/A')}\n"
        
        output += f"\n📝 Summary:\n{data['summary']}\n\n"
        output += f"💊 Recommendations:\n{data['recommendations']}\n"
        
        return output

# ==================== AGENT IMPLEMENTATION ====================
class MedicalAgent(MedicalResearchSystem):
    """LLM dynamically decides: 'Based on situation X, I'll use tools Y and Z'"""
    
    def __init__(self):
        super().__init__()
        self.tool_functions = {
            "search_pubmed": self.tools.search_pubmed,
            "get_article_details": self.tools.get_article_details,
            "search_clinical_trials": self.tools.search_clinical_trials,
            "check_drug_interactions": self.tools.check_drug_interactions,
            "get_medical_guidelines": self.tools.get_medical_guidelines
        }
        
        self.tool_descriptions = {
            "search_pubmed": "Search for peer-reviewed medical articles on PubMed. Use when you need research evidence.",
            "get_article_details": "Get detailed information about a specific PubMed article. Use when you need full abstract.",
            "search_clinical_trials": "Search for ongoing or completed clinical trials. Use when evaluating treatment options.",
            "check_drug_interactions": "Check for interactions between medications. Use when multiple drugs are mentioned.",
            "get_medical_guidelines": "Get official treatment guidelines. Use for established treatment protocols."
        }
    
    def process_query(self, query: str, max_iterations: int = 3) -> str:
        print("\n" + "="*50)
        print("🤖 AGENT MODE - Dynamic Decision Making")
        print("="*50)
        
        # Initialize agent state
        state = {
            "query": query,
            "information": {},
            "tools_used": [],
            "iterations": 0,
            "final_answer": ""
        }
        
        # Agent thinking loop
        while state["iterations"] < max_iterations:
            state["iterations"] += 1
            print(f"\n[AGENT CYCLE {state['iterations']}]")
            
            # Agent decides which tools to use
            decision = self._agent_decision(state)
            
            # If agent decides to provide final answer
            if decision.get("action") == "final_answer":
                state["final_answer"] = self._generate_final_answer(state)
                break
            
            # Execute tool calls
            tool_results = self._execute_tools(decision, state)
            state["information"].update(tool_results)
        
        # Fallback if no final answer generated
        if not state["final_answer"]:
            state["final_answer"] = self._generate_final_answer(state)
        
        return self._format_agent_response(state)
    
    def _agent_decision(self, state: Dict) -> Dict:
        """Agent decides what to do next"""
        tool_list = "\n".join([
            f"- {name}: {desc}" 
            for name, desc in self.tool_descriptions.items()
        ])
        
        prompt = f"""
        You are a medical research agent. Based on the current state, decide what to do next.
        
        Query: {state['query']}
        
        Tools Available:
        {tool_list}
        
        Information already gathered:
        {json.dumps(state['information'], indent=2)}
        
        Tools used so far: {state['tools_used']}
        
        Decide:
        1. Which tool(s) to use next (can be multiple)
        2. What specific query/parameters to pass
        3. If you have enough information, provide final answer
        
        Return JSON:
        {{
            "action": "use_tools" or "final_answer",
            "tools": [
                {{"name": "tool_name", "params": {{"param1": "value"}}}}
            ],
            "reasoning": "Why you chose this action",
            "confidence": 1-10
        }}
        """
        
        response = self.client.chat.completions.create(
            model=Config.GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            response_format={"type": "json_object"}
        )
        
        try:
            decision = json.loads(response.choices[0].message.content)
        except:
            # Fallback decision
            if not state["information"]:
                decision = {
                    "action": "use_tools",
                    "tools": [{"name": "search_pubmed", "params": {"query": state["query"]}}],
                    "reasoning": "Initial search for evidence",
                    "confidence": 8
                }
            else:
                decision = {
                    "action": "final_answer",
                    "reasoning": "Sufficient information gathered",
                    "confidence": 9
                }
        
        print(f"🧠 Agent reasoning: {decision.get('reasoning', 'No reasoning provided')}")
        print(f"🎯 Action: {decision.get('action', 'unknown')}")
        
        return decision
    
    def _execute_tools(self, decision: Dict, state: Dict) -> Dict:
        """Execute the tools chosen by the agent"""
        results = {}
        tools_to_use = decision.get("tools", [])
        
        for tool_call in tools_to_use:
            tool_name = tool_call.get("name")
            params = tool_call.get("params", {})
            
            if tool_name in self.tool_functions:
                print(f"🔧 Executing: {tool_name} with params: {params}")
                try:
                    result = self.tool_functions[tool_name](**params)
                    results[tool_name] = result
                    state["tools_used"].append(tool_name)
                    print(f"✅ {tool_name} completed successfully")
                except Exception as e:
                    print(f"❌ Error executing {tool_name}: {e}")
                    results[tool_name] = {"error": str(e)}
        
        return results
    
    def _generate_final_answer(self, state: Dict) -> str:
        """Generate final comprehensive answer"""
        prompt = f"""
        Based on all gathered information, provide a comprehensive medical answer.
        
        Original Query: {state['query']}
        
        Information gathered:
        {json.dumps(state['information'], indent=2, default=str)}
        
        Tools used: {', '.join(state['tools_used'])}
        
        Provide a detailed, evidence-based response including:
        1. Summary of findings
        2. Key evidence from sources
        3. Clinical implications
        4. Limitations and uncertainties
        5. Recommendations
        """
        
        response = self.client.chat.completions.create(
            model=Config.GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=500
        )
        
        return response.choices[0].message.content
    
    def _format_agent_response(self, state: Dict) -> str:
        """Format agent response"""
        output = "\n" + "="*50 + "\n"
        output += "🤖 AGENT RESULTS\n"
        output += "="*50 + "\n\n"
        
        output += f"🔍 Query: {state['query']}\n\n"
        
        output += f"🛠️ Tools Used ({len(state['tools_used'])}):\n"
        for tool in state['tools_used']:
            output += f"   ✓ {tool}\n"
        
        output += f"\n📊 Information Gathered:\n"
        for tool_name, data in state['information'].items():
            if data:
                output += f"   • {tool_name}: "
                if isinstance(data, list):
                    output += f"{len(data)} items found\n"
                else:
                    output += f"{type(data).__name__}\n"
        
        output += f"\n📝 Final Answer:\n{state['final_answer']}\n"
        
        return output

# ==================== MAIN APPLICATION ====================
class MedicalResearchApp:
    def __init__(self):
        self.workflow = MedicalWorkflow()
        self.agent = MedicalAgent()
        
    def run(self):
        print("\n" + "="*60)
        print("🏥 MEDICAL RESEARCH SYSTEM")
        print("="*60)
        print("\nChoose mode:")
        print("1. Workflow Mode (Fixed Steps)")
        print("2. Agent Mode (Dynamic Decision Making)")
        print("3. Compare Both")
        print("4. Exit")
        
        while True:
            try:
                choice = input("\nSelect mode (1-4): ").strip()
                
                if choice == "4":
                    print("Goodbye!")
                    break
                
                query = input("Enter your medical query: ").strip()
                if not query:
                    print("Please enter a valid query.")
                    continue
                
                if choice == "1":
                    result = self.workflow.process_query(query)
                    print(result)
                
                elif choice == "2":
                    result = self.agent.process_query(query)
                    print(result)
                
                elif choice == "3":
                    print("\n" + "🔬 COMPARING BOTH APPROACHES 🔬".center(60, "="))
                    
                    print("\n" + "WORKFLOW APPROACH".center(60, "-"))
                    workflow_result = self.workflow.process_query(query)
                    print(workflow_result)
                    
                    print("\n" + "AGENT APPROACH".center(60, "-"))
                    agent_result = self.agent.process_query(query)
                    print(agent_result)
                    
                    self._show_comparison()
                
                else:
                    print("Invalid choice. Please select 1-4.")
                    
            except KeyboardInterrupt:
                print("\nExiting...")
                break
            except Exception as e:
                print(f"Error: {e}")
    
    def _show_comparison(self):
        """Show comparison between workflow and agent approaches"""
        comparison = """
        📊 COMPARISON SUMMARY
        =====================
        
        WORKFLOW:
        ✓ Predictable and consistent
        ✓ Easy to debug
        ✓ Guarantees all steps are executed
        ✗ Rigid - cannot adapt to unique situations
        ✗ May do unnecessary work
        
        AGENT:
        ✓ Adaptive and flexible
        ✓ Uses only necessary tools
        ✓ Can handle complex, multi-faceted queries
        ✗ Less predictable
        ✗ May require multiple iterations
        ✗ Higher computational cost
        
        Best Use Cases:
        - Workflow: Routine queries, regulatory compliance, standard protocols
        - Agent: Complex queries, research discovery, personalized medicine
        """
        print(comparison)

# ==================== EXAMPLE USAGE ====================
if __name__ == "__main__":
    # Initialize the application
    app = MedicalResearchApp()
    
    # Example queries to test
    test_queries = [
        "What are the latest treatments for type 2 diabetes?",
        "What is the efficacy of immunotherapy for lung cancer?",
        "Are there drug interactions between metformin and insulin?"
    ]
    
    # Quick demo with a sample query
    print("\n" + "🚀 DEMO MODE".center(60, "="))
    sample_query = "What are the latest treatments for type 2 diabetes?"
    
    print(f"\n📝 Sample Query: {sample_query}")
    
    # Run workflow
    print("\n" + "WORKFLOW EXECUTION".center(60, "-"))
    workflow = MedicalWorkflow()
    result_wf = workflow.process_query(sample_query)
    print(result_wf)
    
    # Run agent
    print("\n" + "AGENT EXECUTION".center(60, "-"))
    agent = MedicalAgent()
    result_agent = agent.process_query(sample_query)
    print(result_agent)
    
    # Interactive mode
    print("\n" + "="*60)
    print("To run in interactive mode, call: app.run()")
    print("="*60)