import os
from typing import TypedDict
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_community.tools.tavily_search import TavilySearchResults
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END

load_dotenv()

# 1. Initialize the Brain and the Hands
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0) # Temperature 0 makes it analytical, not creative
search_tool = TavilySearchResults(max_results=3)

# 2. Define the Agent's Short-Term Memory
class AgentState(TypedDict):
    question: str          # What the user asked
    search_query: str      # What the agent decides to type into the search engine
    context: str           # The raw text Tavily returns
    answer: str            # The final answer written to the user
    is_relevant: str       # "yes" or "no" (The Grader's output)

# 3. Force the LLM to output a strict JSON with a 'binary_score'
class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""
    binary_score: str = Field(description="Documents are relevant to the question, 'yes' or 'no'")


# 4. The Action Nodes
def planner_node(state: AgentState):
    """Takes the user's question and creates a search query."""
    # For now, we'll keep it simple and just use the exact question.
    # Later, we can prompt the LLM to optimize this string.
    return {"search_query": state["question"]}

def retriever_node(state: AgentState):
    """Uses Tavily to pull live data from the web."""
    print("---SEARCHING THE WEB---")
    docs = search_tool.invoke(state["search_query"])
    # Combine the search results into one big text block
    context = "\n".join([doc["content"] for doc in docs])
    return {"context": context}

def grader_node(state: AgentState):
    """Reads the search results and grades if they actually answer the question."""
    print("---GRADING SEARCH RESULTS---")
    
    # Bind the Pydantic model to GPT-4o
    structured_llm_grader = llm.with_structured_output(GradeDocuments)
    
    prompt = f"Question: {state['question']}\n\nContext: {state['context']}\n\nDoes this context contain the exact answer to the question? Return 'yes' or 'no'."
    
    # The LLM reads the prompt and returns our Pydantic object
    result = structured_llm_grader.invoke(prompt)
    
    print(f"Relevance Grade: {result.binary_score}")
    return {"is_relevant": result.binary_score}


# 5. The Synthesizer Node
def synthesizer_node(state: AgentState):
    """Writes the final answer using ONLY the retrieved context."""
    print("---SYNTHESIZING FINAL ANSWER---")
    
    # We use a strict prompt to prevent "hallucinations"
    prompt = (
        f"You are a helpful expert assistant.\n"
        f"Answer the question based strictly on the following context.\n"
        f"If the context doesn't contain the answer, say you don't know.\n\n"
        f"Question: {state['question']}\n\n"
        f"Context: {state['context']}"
    )
    
    response = llm.invoke(prompt)
    return {"answer": response.content}

# 6. The Conditional Edge
def decide_to_generate(state: AgentState):
    """Reads the Grader's output and routes the graph."""
    print("---ASSESSING RELEVANCE---")
    
    if state["is_relevant"] == "yes":
        print("---DECISION: CONTEXT IS RELEVANT. GENERATING ANSWER.---")
        return "generate"
    else:
        print("---DECISION: CONTEXT IS IRRELEVANT. RE-SEARCHING.---")
        # If the search failed, we send the agent back to the planner to try again
        return "research"
    
# 7. Compiling the Graph
workflow = StateGraph(AgentState)

# Add all our "Cities" (Nodes)
workflow.add_node("planner", planner_node)
workflow.add_node("retriever", retriever_node)
workflow.add_node("grader", grader_node)
workflow.add_node("synthesizer", synthesizer_node)

# Define the standard path (The Highways)
workflow.set_entry_point("planner")
workflow.add_edge("planner", "retriever")
workflow.add_edge("retriever", "grader")

# Add the Conditional Edge (The Traffic Cop)
workflow.add_conditional_edges(
    "grader",             # The node right before the decision
    decide_to_generate,   # The function that makes the decision
    {
        "generate": "synthesizer", # If function says "generate", go to Synthesizer
        "research": "planner"      # If function says "research", loop back to Planner
    }
    
)

# Finish the graph
workflow.add_edge("synthesizer", END)

# Compile the engine into a runnable application
app_graph = workflow.compile()