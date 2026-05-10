"""
Conditional edge functions for the LangGraph StateGraph.

LangGraph uses these to decide which node to route to next
based on the current state. Each function returns a node name string.
"""

from graph.state import AgentState


def should_retry_or_finish(state: AgentState) -> str:
    """
    Called after the Evaluator node.

    Returns:
        "executor"  → retry (evaluation failed and attempts remain)
        "END"       → finish (passed, or max retries exhausted)
    """
    evaluation = state.get("evaluation")
    attempt = state.get("attempt", 1)
    max_att = state.get("max_attempts", 3)

    if evaluation is None:
        return "END"

    if evaluation["passed"]:
        return "END"

    if attempt >= max_att:
        return "END"

    return "executor"
