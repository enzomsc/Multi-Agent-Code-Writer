"""
Shared state that flows through every node in the LangGraph StateGraph.
All agents read from and write to this single state object.
"""

from typing import Optional
from typing_extensions import TypedDict


class Plan(TypedDict):
    """Structured output from the Planner node."""
    language: str           # e.g. "python"
    approach: str           # One-sentence algorithm description
    steps: list[str]        # Ordered list of implementation steps
    edge_cases: list[str]   # Edge cases the executor must handle


class Evaluation(TypedDict):
    """Structured output from the Evaluator node."""
    score: int              # 1–10
    verdict: str            # "pass" | "needs_work" | "fail"
    bugs: list[str]         # Critical bugs found (empty = none)
    improvements: list[str] # Suggested improvements
    passed: bool            # True if score >= 7 and no bugs


class AgentState(TypedDict):
    """
    The single source of truth shared across all graph nodes.

    LangGraph passes this dict between nodes automatically.
    Each node receives the full state and returns a partial update.
    """
    task: str   # Input
    plan: Optional[Plan]    # Set by Planner node
    output: Optional[str]   # Set by Executor node
    output_file: Optional[str] # Set by FileWriterNode — absolute path of the saved code file
    evaluation: Optional[Evaluation]    # Set by Evaluator node

    attempt: int            # How many times Executor has run
    max_attempts: int       # Retry ceiling (default: 3)
    
    feedback_history: list[str]     # Accumulates feedback across retries for the Executor
