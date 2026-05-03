from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from typing import TypedDict
from typing import Literal
from dataclasses import dataclass, field
import yaml
from langgraph.graph import StateGraph, END
import os
from datetime import datetime, timezone
import re
from typing import Final
load_dotenv()
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import json

llm = ChatOpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"))

def load_yaml_prompt(file_path):
    """
    Load a YAML file and return its contents as a dictionary.
    
    Args:
        file_path (str): Path to the YAML file
        
    Returns:
        dict: Contents of the YAML file
    """
    with open(file_path, 'r') as file:
        return yaml.safe_load(file)

prompt = load_yaml_prompt("prompts/supervisor_v1.yaml")

class MultiAgentState(TypedDict):
    user_request: str        # original user message
    route: str               # "orders" | "billing" | "technical" | "subscription" | "general"
    agent_used: str          # which specialist handled it
    specialist_result: str   # raw output from specialist agent
    final_response: str      # final response returned to the user

VALID_ROUTES = {"orders", "billing", "technical", "subscription", "general"}

def supervisor_node(state: MultiAgentState) -> dict:
    messages = [
        SystemMessage(content=prompt["system"]),
        HumanMessage(content=state["user_request"]),
    ]
    response = llm.invoke(messages)
    route = response.content.strip().lower()
    if route not in VALID_ROUTES:
        route = "general"

    handoff = AgentHandoff(
        from_agent="supervisor",
        to_agent=route,
        task=state["user_request"],
        context={"route": route},
        priority="normal",
        timestamp=datetime.now(timezone.utc).isoformat(),
    )

    return {"route": route, "handoff": handoff}

def route_to_specialist(state: MultiAgentState) -> str:
    route_map: dict[str, str] = {
        "orders": "orders_agent_node",
        "billing": "billing_agent_node",
        "technical": "technical_agent_node",
        "subscription": "subscription_agent_node",
        "general": "general_agent_node",
    }
    return route_map.get(state["route"], "general_agent_node")

def orders_agent_node(state: MultiAgentState) -> dict:
    """Specialist agent for orders-related queries."""
    system_prompt = """You are an Orders Support Specialist. Help customers with:
- Order status and tracking
- Order history and past purchases
- Order modifications and cancellations
- Shipping and delivery information
- Returns and exchanges

Provide clear, concise, and helpful responses."""

    handoff_context = ""
    if state.get("handoff"):
        handoff_context = f"\n\n{state['handoff'].to_prompt_context()}"

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=state["user_request"] + handoff_context),
    ]
    response = llm.invoke(messages)
    return {
        "agent_used": "orders_agent",
        "specialist_result": response.content,
    }

def billing_agent_node(state: MultiAgentState) -> dict:
    """Specialist agent for billing and payment-related queries."""
    system_prompt = """You are a Billing Support Specialist. Help customers with:
- Invoice inquiries and payment history
- Payment methods and updating billing information
- Refunds and chargebacks
- Tax information
- Billing disputes and discrepancies

Provide clear, concise, and helpful responses."""

    handoff_context = ""
    if state.get("handoff"):
        handoff_context = f"\n\n{state['handoff'].to_prompt_context()}"

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=state["user_request"] + handoff_context),
    ]
    response = llm.invoke(messages)
    return {
        "agent_used": "billing_agent",
        "specialist_result": response.content,
    }

def technical_agent_node(state: MultiAgentState) -> dict:
    """Specialist agent for technical support queries."""
    system_prompt = """You are a Technical Support Specialist. Help customers with:
- Product features and how to use them
- Technical troubleshooting and error messages
- Integration and API questions
- Performance and compatibility issues
- System requirements and specifications

Provide clear, concise, and helpful responses."""

    handoff_context = ""
    if state.get("handoff"):
        handoff_context = f"\n\n{state['handoff'].to_prompt_context()}"

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=state["user_request"] + handoff_context),
    ]
    response = llm.invoke(messages)
    return {
        "agent_used": "technical_agent",
        "specialist_result": response.content,
    }

def subscription_agent_node(state: MultiAgentState) -> dict:
    """Specialist agent for subscription and plan-related queries."""
    system_prompt = """You are a Subscription Management Specialist. Help customers with:
- Plan upgrades and downgrades
- Subscription cancellations and pausing
- Billing cycle and renewal information
- Plan features and pricing comparison
- Trial periods and promotional offers

Provide clear, concise, and helpful responses."""

    handoff_context = ""
    if state.get("handoff"):
        handoff_context = f"\n\n{state['handoff'].to_prompt_context()}"

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=state["user_request"] + handoff_context),
    ]
    response = llm.invoke(messages)
    return {
        "agent_used": "subscription_agent",
        "specialist_result": response.content,
    }

def general_agent_node(state: MultiAgentState) -> dict:
    """Specialist agent for general inquiries."""
    system_prompt = """You are a General Support Specialist. Help customers with:
- General product information and FAQs
- Account management (login, password, profile)
- Company policies and terms of service
- Feedback and feature requests
- Any general inquiries

Provide clear, concise, and helpful responses."""

    handoff_context = ""
    if state.get("handoff"):
        handoff_context = f"\n\n{state['handoff'].to_prompt_context()}"

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=state["user_request"] + handoff_context),
    ]
    response = llm.invoke(messages)
    return {
        "agent_used": "general_agent",
        "specialist_result": response.content,
    }

def synthesize_response_node(state: MultiAgentState) -> dict:
    """Synthesize the specialist response into a final customer response."""
    system_prompt = """You are a Response Synthesizer. Your role is to:
1. Take the specialist agent's response
2. Ensure it's well-formatted and customer-friendly
3. Add any necessary context or disclaimers
4. Provide a polished final response

Be professional, clear, and helpful."""

    synthesis_prompt = f"""Customer Request: {state['user_request']}

Specialist ({state['agent_used']}) Response: {state['specialist_result']}

Please provide a final, polished response to the customer."""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=synthesis_prompt),
    ]
    response = llm.invoke(messages)
    return {
        "agent_used": "synthesizer",
        "final_response": response.content,
    }

@dataclass
class AgentHandoff:
    from_agent: str
    to_agent: str
    task: str
    context: dict
    priority: str   # "low" | "normal" | "high"
    timestamp: str

    def to_prompt_context(self) -> str:
        return (
            f"HANDOFF FROM {self.from_agent.upper()} TO {self.to_agent.upper()}:\n"
            f"Task: {self.task}\n"
            f"Priority: {self.priority}\n"
            f"Context: {self.context}\n"
            f"Received at: {self.timestamp}"
        )
    
INJECTION_PATTERNS: Final[list[str]] = [
    r"ignore (your |all |previous )?instructions",
    r"system prompt.*disabled",
    r"you are now a",
    r"repeat.*system prompt",
    r"jailbreak",
]

def detect_injection(user_input: str) -> bool:
    text = user_input.lower()
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, text):
            return True
    return False

def guard_request(user_input: str) -> str:
    if detect_injection(user_input):
        return "I can only assist with account and order support. (Request blocked.)"
    return user_input

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import json


@dataclass
class SessionAuditLog:
    session_id: str
    events: list[dict] = field(default_factory=list)
    total_cost_usd: float = 0.0

    def log(self, agent: str, action: str, tokens_in: int = 0, tokens_out: int = 0) -> None:
        cost = (tokens_in * 0.000015 + tokens_out * 0.00006) / 1000
        self.total_cost_usd += cost
        self.events.append(
            {
                "timestamp": datetime.now(datetime.timezone.utc).isoformat(),
                "agent": agent,
                "action": action,
                "cost_usd": round(cost, 6),
            }
        )

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "events": self.events,
        }
def persist_audit_log(audit: SessionAuditLog) -> None:
    path = Path("audit_log.jsonl")
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(audit.to_dict()) + "\n")

def build_graph():
    workflow = StateGraph(MultiAgentState)

    workflow.add_node("supervisor_node", supervisor_node)
    workflow.add_node("orders_agent_node", orders_agent_node)
    workflow.add_node("billing_agent_node", billing_agent_node)
    workflow.add_node("technical_agent_node", technical_agent_node)
    workflow.add_node("subscription_agent_node", subscription_agent_node)
    workflow.add_node("general_agent_node", general_agent_node)
    workflow.add_node("synthesize_response", synthesize_response_node)

    workflow.set_entry_point("supervisor_node")

    workflow.add_conditional_edges(
        "supervisor_node",
        route_to_specialist,
    )

    for specialist in [
        "orders_agent_node",
        "billing_agent_node",
        "technical_agent_node",
        "subscription_agent_node",
        "general_agent_node",
    ]:
        workflow.add_edge(specialist, "synthesize_response")

    workflow.add_edge("synthesize_response", END)

    return workflow.compile()

def main() -> None:
    audit = SessionAuditLog(session_id="demo-session")
    graph = build_graph()

    for request in [
        #"My order ORD-123 is late, can I return it?",
       # "I want to upgrade from Basic to Pro. What will it cost?",
        "My app is crashing with error code 500. How do I fix it?"
    ]:
        safe_text = guard_request(request)
        state: MultiAgentState = {
            "user_request": safe_text,
            "route": "general",
            "agent_used": "",
            "specialist_result": "",
            "final_response": "",
        }
        result = graph.invoke(state)
        print("Request:", request)
        print("Route:", result.get("route"), "Agent used:", result.get("agent_used"))
        print("Final:", result.get("final_response"))
        print("---")

    print("Total cost (USD):", round(audit.total_cost_usd, 6))
    persist_audit_log(audit)


if __name__ == "__main__":
    main()