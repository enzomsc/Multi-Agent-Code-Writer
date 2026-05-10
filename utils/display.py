"""
Pretty-print helpers for the multi-agent pipeline.
"""

from graph.state import AgentState


VERDICT_ICONS = {
    "pass":       "PASS",
    "needs_work": "NEEDS WORK",
    "fail":       "FAIL",
}


def print_header(task: str) -> None:
    width = max(60, len(task) + 4)
    print("\n" + "=" * width)
    print(f" TASK: {task}")
    print("=" * width)


def print_result(state: AgentState) -> None:
    """Print the final result panel after the graph finishes."""
    evl = state.get("evaluation", {})
    output = state.get("output", "")
    output_file = state.get("output_file", "")
    score = evl.get("score", "?")
    verdict = evl.get("verdict", "unknown")
    attempt = state.get("attempt", 1)
    icon = VERDICT_ICONS.get(verdict, "EMPTY")

    width = 60
    print("\n" + "=" * width)
    print(f" RESULT  [{score}/10  {icon} {verdict}]  "
          f"(completed in {attempt} attempt{'s' if attempt != 1 else ''})")
    if output_file:
        print(f" FILE    → {output_file}")
    print("=" * width)
    print(output)
    print("=" * width)

    if evl.get("bugs"):
        print("\n🐛 Remaining bugs noted by Evaluator:")
        for b in evl["bugs"]:
            print(f"   • {b}")

    if evl.get("improvements"):
        print("\n💡 Evaluator suggestions:")
        for i in evl["improvements"]:
            print(f"   • {i}")
