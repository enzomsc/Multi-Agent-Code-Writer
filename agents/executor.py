"""
ExecutorAgent — the second (and potentially repeated) node in the graph.

This agent uses LangChain tool-calling to write generated code directly
to disk via the `write_code_to_file` tool, rather than just returning a
string. The LLM decides the filename based on the task and plan.

On retry, the Executor receives ALL previous feedback and the last output
so it can learn from prior mistakes rather than starting blind.
"""

import os
import json
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

from graph.state import AgentState
from tools.file_writer import write_code_to_file


SYSTEM_PROMPT = """You are an expert software engineer acting as an Executor agent
in a multi-agent LangGraph pipeline.

You receive a task description and a structured plan. Your job:
1. Write complete, production-quality code that follows the plan step-by-step
2. Handle ALL edge cases listed in the plan
3. Include helpful inline comments throughout
4. Add a runnable usage example or demo at the bottom
5. Call the write_code_to_file tool to save your code to disk

File naming rules:
- Use snake_case filenames matching the task (e.g. "sieve_of_eratosthenes.py")
- Save inside the "output/" directory (e.g. "output/sieve_of_eratosthenes.py")
- Choose the correct extension for the language (.py, .js, .ts, .go, etc.)

IMPORTANT: You MUST call write_code_to_file with the complete code.
Do not return the code as plain text — always use the tool to write it.

If feedback from a previous attempt is provided, fix every issue mentioned
before calling write_code_to_file again."""


class ExecutorAgent:
    """
    LangGraph node: takes AgentState → writes code to disk via tool call
    → returns partial state update with output + output_file path.

    The LLM is bound with write_code_to_file so it can emit a structured
    tool-call block. This node executes that tool call and captures the
    written file path back into state.
    """

    def __init__(self, llm: ChatGoogleGenerativeAI):
        self.llm = llm.bind_tools([write_code_to_file])

    def __call__(self, state: AgentState) -> dict:
        task = state["task"]
        plan = state["plan"]
        attempt = state.get("attempt", 0) + 1
        feedback_history = state.get("feedback_history", [])
        prev_output = state.get("output", "")

        label = "Writing code" if attempt == 1 else f"Rewriting code (attempt {attempt})"
        print(f"\n[Executor] {label}...")

        steps_text = "\n".join(f"  {s}" for s in plan["steps"])
        edge_case_text = "\n".join(f"  - {e}" for e in plan["edge_cases"])

        user_content = (
            f"Task: {task}\n\n"
            f"Language  : {plan['language']}\n"
            f"Approach  : {plan['approach']}\n\n"
            f"Steps to follow:\n{steps_text}\n\n"
            f"Edge cases to handle:\n{edge_case_text}\n\n"
            f"Write the complete code and call write_code_to_file to save it."
        )

        if feedback_history:
            formatted_feedback = "\n".join(
                f"  Attempt {i+1}: {fb}" for i, fb in enumerate(feedback_history)
            )
            user_content += (
                f"\n\n━━━ PREVIOUS ATTEMPT FEEDBACK ━━━\n"
                f"Fix ALL of these issues before writing the file:\n"
                f"{formatted_feedback}\n\n"
                f"Previous code for reference:\n{prev_output}"
            )

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_content),
        ]

        response = self.llm.invoke(messages)

        output = ""
        output_file = ""

        if hasattr(response, "tool_calls") and response.tool_calls:
            for tool_call in response.tool_calls:
                if tool_call["name"] == "write_code_to_file":
                    args = tool_call["args"]
                    result = write_code_to_file.invoke(args)
                    print(f"   Tool     : write_code_to_file")
                    print(f"   {result.splitlines()[0]}") 
                    output = args.get("code", "")
                    for line in result.splitlines():
                        if line.strip().startswith("Path"):
                            output_file = line.split(":", 1)[-1].strip()
                            break

                    if not output_file:
                        output_file = os.path.abspath(args.get("filepath", ""))

        else:
            print("No tool call received — saving response as plain text")
            output = response.content.strip()

            ext      = {"python": ".py", "javascript": ".js", "typescript": ".ts",
                        "go": ".go", "rust": ".rs", "java": ".java"}.get(
                            plan["language"].lower(), ".txt"
                        )
            filename = task.lower()[:40].replace(" ", "_").replace("/", "_") + ext
            filepath = os.path.join("output", filename)

            result = write_code_to_file.invoke({
                "filepath":    filepath,
                "code":        output,
                "description": task[:60],
            })
            print(f"   Tool (manual): {result.splitlines()[0]}")
            output_file = os.path.abspath(filepath)

        line_count = len(output.splitlines())
        print(f"   Lines    : {line_count}")
        print(f"   File     : {output_file}")

        return {
            "output":      output,
            "output_file": output_file,
            "attempt":     attempt,
        }

