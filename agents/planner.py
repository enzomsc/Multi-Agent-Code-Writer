"""
PlannerAgent — the first node in the graph.
 
Receives the raw task and produces a structured Plan:
  - language     : what language/tech to use
  - approach     : one-sentence algorithm description
  - steps        : ordered implementation checklist
  - edge_cases   : things the executor must handle
 
The Planner uses a large, capable model because it only runs once
and determines the quality of everything downstream.
"""
 
import json
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
 
from graph.state import AgentState, Plan
 
 
SYSTEM_PROMPT = """You are a senior software architect acting as a Planner agent
in a multi-agent LangGraph pipeline.
 
Your job: analyze the user's task and produce a concise, structured implementation plan
that an Executor agent will follow step-by-step.
 
Rules:
- Choose the most appropriate programming language for the task
- Keep the approach to one clear sentence
- List 3-5 concrete, ordered implementation steps
- List 2-4 edge cases the executor must handle
- Be specific enough that a junior developer could follow the plan
 
Respond ONLY with a valid JSON object — no markdown fences, no extra text:
{
  "language":   "<language>",
  "approach":   "<one-sentence algorithm or design description>",
  "steps":      ["Step 1: ...", "Step 2: ...", ...],
  "edge_cases": ["<edge case 1>", "<edge case 2>", ...]
}"""
 
 
class PlannerAgent:
    """
    LangGraph node: takes AgentState → returns partial state update with plan.
    """
 
    def __init__(self, llm: ChatGoogleGenerativeAI):
        self.llm = llm
 
    def __call__(self, state: AgentState) -> dict:
        """
        Node callable. LangGraph calls this with the current state dict
        and merges the returned dict back into the state.
        """
        task = state["task"]
        print(f"\n[Planner]  Analyzing task...")
 
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"Task: {task}"),
        ]
 
        response = self.llm.invoke(messages)
        raw = response.text.strip()
 
        # # Strip accidental markdown fences
        # if raw.startswith("```"):
        #     raw = raw.split("```")[1]
        #     if raw.startswith("json"):
        #         raw = raw[4:]
        # raw = raw.strip()
 
        plan_data: Plan = json.loads(raw)
 
        print(f"   Language : {plan_data['language']}")
        print(f"   Approach : {plan_data['approach']}")
        print(f"   Steps    : {len(plan_data['steps'])} steps planned")
        print(f"   Edges    : {len(plan_data['edge_cases'])} edge cases")
 
        return {"plan": plan_data}
