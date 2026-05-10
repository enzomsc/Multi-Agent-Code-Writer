"""
Builds and compiles the LangGraph StateGraph.

Each node is a callable agent class that:
  1. Receives the full AgentState dict
  2. Returns a partial dict merged back into state by LangGraph

The conditional edge after [evaluator] calls `should_retry_or_finish()`
which inspects state["evaluation"]["passed"] and state["attempt"].
"""

from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END

from graph.state import AgentState
from graph.conditions import should_retry_or_finish
from agents.planner import PlannerAgent
from agents.executor import ExecutorAgent
from agents.evaluator import EvaluatorAgent
import os


def build_graph(
    model: str = "gemini-3-flash-preview",
    temperature: float = 1.0,
) -> StateGraph:
    """
    Instantiate all agents, wire them as nodes, connect edges,
    and return a compiled LangGraph app ready to invoke.

    Args:
        model:       Anthropic model string
        temperature: LLM temperature (low = more deterministic code)

    Returns:
        Compiled LangGraph StateGraph (a Runnable)
    """

    # LLM instance shared by all agents
    llm = ChatGoogleGenerativeAI(model=model, api_key=os.getenv("LLM_API_KEY"), temperature=temperature)

    # Agent instances
    planner = PlannerAgent(llm)
    executor = ExecutorAgent(llm)
    evaluator = EvaluatorAgent(llm)

    #  Build the graph
    graph = StateGraph(AgentState)

    # Register nodes 
    graph.add_node("planner",   planner)
    graph.add_node("executor",  executor)
    graph.add_node("evaluator", evaluator)

    # Edges 

    # Entry point: START → planner
    graph.set_entry_point("planner")

    # Planner always flows to executor
    graph.add_edge("planner", "executor")

    # Executor always flows to evaluator
    graph.add_edge("executor", "evaluator")

    # Evaluator → conditional edge
    #   "END"      if passed or max retries hit
    #   "executor" if failed and retries remain
    graph.add_conditional_edges(
        "evaluator",
        should_retry_or_finish,
        {
            "executor": "executor",  
            "END":      END,          
        },
    )

    # Compile the graph into a Runnable app and return it 
    return graph.compile()


def get_initial_state(task: str, max_attempts: int = 3) -> AgentState:
    """
    Build the initial AgentState to pass into graph.invoke().

    Args:
        task:         The user's task description
        max_attempts: How many Executor runs are allowed before giving up
    """
    return AgentState(
        task             = task,
        plan             = None,
        output           = None,
        evaluation       = None,
        attempt          = 0,
        max_attempts     = max_attempts,
        feedback_history = [],
    )
