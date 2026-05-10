"""
Entry point for the Multi-Agent LangGraph pipeline.

Usage:
    export LLM_API_KEY=your_key_here
    python main.py
"""

import os
from dotenv import load_dotenv

from graph.builder import build_graph, get_initial_state
from utils.display import print_header, print_result

load_dotenv()  


# TASK = "Write a Python function that finds all prime numbers up to N using the Sieve of Eratosthenes"

MAX_ATTEMPTS = 3    # The number of excecutor retry
STREAM = False  # Set True to print each node's output


#  runner function
def run_task(task: str, max_attempts: int = MAX_ATTEMPTS, stream: bool = STREAM) -> None:
    """
    Build the graph, run it on a task, and print the final result.

    Args:
        task:         Natural language description of what to build
        max_attempts: Maximum Executor runs (1 = no retry)
        stream:       If True, print partial state after each node
    """
    if not os.environ.get("LLM_API_KEY"):
        raise EnvironmentError(
            "\n  LLM_API_KEY not set.\n"
            "  Export it: export LLM_API_KEY=your_key_here\n"
            "  Or add it to a .env file in this directory."
        )

    print_header(task)
    print(os.environ.get("LLM_API_KEY"))

    app           = build_graph()
    initial_state = get_initial_state(task, max_attempts=max_attempts)

    if stream:
        print("treaming node-by-node updates...\n")
        final_state = None
        for chunk in app.stream(initial_state):
            # chunk is a dict: { node_name: partial_state_update }
            for node_name, update in chunk.items():
                print(f"  [{node_name}] updated keys: {list(update.keys())}")
            final_state = chunk
        final_state = app.invoke(initial_state)
    else:
        final_state = app.invoke(initial_state)

    # print_result(final_state)


# Entry point

if __name__ == "__main__":
    TASK = input("Please enter a task description:")
    while not TASK.strip():
        TASK = input("Please enter a task description: ")
    run_task(TASK)

