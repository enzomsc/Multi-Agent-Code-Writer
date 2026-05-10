"""
EvaluatorAgent — the third node in the graph (and gatekeeper for retries).

Receives:
  - state["task"]   : the original task
  - state["output"] : the Executor's deliverable

Produces:
  - state["evaluation"]      : structured quality assessment
  - state["feedback_history"]: appends this round's feedback for the Executor

The Evaluator is intentionally strict — it never sees the Planner's plan,
only the original task and the output. This prevents it from grading on a curve
("well, the plan said to do it this way…").
"""

import json
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

from graph.state import AgentState, Evaluation


SYSTEM_PROMPT = """You are a senior code reviewer acting as an Evaluator agent
in a multi-agent LangGraph pipeline.

Your job: critically assess the Executor's output against the original task.
Be objective and rigorous — your verdict gates whether the pipeline retries.

Scoring rubric:
  9-10 : Production-ready. Handles all edge cases. Clean and idiomatic.
  7-8  : Good. Minor style issues or one non-critical missing case.
  5-6  : Functional but has notable gaps, code smells, or missing cases.
  3-4  : Buggy or missing significant required functionality.
  1-2  : Fundamentally broken or completely off-task.

Verdict rules (strictly enforce these):
  "pass"       → score >= 7 AND bugs list is empty
  "needs_work" → score 4-6 OR bugs list is non-empty but score >= 4
  "fail"       → score <= 3

The "passed" boolean must be true ONLY when verdict == "pass".

Respond ONLY with a valid JSON object — no markdown, no extra text:
{
  "score":        <integer 1-10>,
  "verdict":      "pass" | "needs_work" | "fail",
  "bugs":         ["<critical bug description>", ...],
  "improvements": ["<suggested improvement>", ...],
  "passed":       <true | false>
}"""


class EvaluatorAgent:
    """
    LangGraph node: takes AgentState → returns partial state update with evaluation.

    Also appends this round's feedback to feedback_history so the Executor
    can learn from ALL prior critiques on subsequent retries.
    """

    def __init__(self, llm: ChatGoogleGenerativeAI):
        self.llm = llm

    def __call__(self, state: AgentState) -> dict:
        task = state["task"]
        output = state["output"]

        print(f"\n[Evaluator] Reviewing output...")

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=(
                f"Original task:\n{task}\n\n"
                f"Executor output to evaluate:\n{output}"
            )),
        ]
        response = self.llm.invoke(messages)
        raw = response.text.strip()
        # if raw.startswith("```"):
        #     raw = raw.split("```")[1]
        #     if raw.startswith("json"):
        #         raw = raw[4:]
        # raw = raw.strip()

        eval_data: Evaluation = json.loads(raw)

        icons = {"pass": "PASS", "needs_work": "NEEDS WORK", "fail": "FAIL"}
        icon = icons.get(eval_data["verdict"], "UNKNOWN")
        print(f"   Score    : {eval_data['score']}/10")
        print(f"   Verdict  : {icon}")
        if eval_data["bugs"]:
            for b in eval_data["bugs"]:
                print(f"Bug    : {b}")


        feedback_parts = []
        if eval_data["bugs"]:
            feedback_parts.append("Bugs: " + "; ".join(eval_data["bugs"]))
        if eval_data["improvements"]:
            feedback_parts.append("Improvements: " + "; ".join(eval_data["improvements"]))
        this_feedback = " | ".join(feedback_parts) if feedback_parts else "General quality too low."

        history = list(state.get("feedback_history", []))
        history.append(this_feedback)

        return {
            "evaluation":       eval_data,
            "feedback_history": history,
        }
