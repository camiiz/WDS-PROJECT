from pathlib import Path
from typing import Annotated, Literal, Optional, TypedDict, Union
from pydantic import BaseModel, Field

from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from tools import execute_read_sql, execute_python_stats
from llm_factory import get_llm
from personas import PERSONAS, HYPOTHESIS_PROMPT

SKILL_PATH = Path("skills/db_skill_domain_1.md")


class AgentFinalResponse(BaseModel):
    answer_text: str = Field(
        description="Clear natural language answer written in the posture of your assigned persona."
    )
    verdict: Optional[Literal["SUPPORTED", "NOT SUPPORTED"]] = Field(
        default=None,
        description="If testing a hypothesis, must be 'SUPPORTED' or 'NOT SUPPORTED'. Leave null for standard factual QA.",
    )
    extracted_value: Optional[Union[float, int, str, list[Union[str, float, int]]]] = Field(
        default=None,
        description="The primary numeric value, difference, percentage, or list answering the prompt.",
    )
    sql_used: Optional[str] = Field(
        default=None,
        description="The exact SQL SELECT query or Python code executed.",
    )
    assumptions_or_warnings: Optional[str] = Field(
        default=None,
        description="Exact metric definition, subgroup/time filters used, or missing schema/safety warnings.",
    )


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    final_output: Optional[AgentFinalResponse]


def load_domain_skill() -> str:
    if not SKILL_PATH.exists():
        raise FileNotFoundError(
            f"Domain skill not found at '{SKILL_PATH}'. Run `python src/build_skill.py` first."
        )
    return SKILL_PATH.read_text(encoding="utf-8")


def build_agent(
    model_name: str = "llama3.1:8b",
    provider: str = "ollama",
    persona_key: str = "standard",
    temperature: float = 0.0,
    enable_python: bool = False,
):
    if persona_key not in PERSONAS:
        raise ValueError(f"Unknown persona '{persona_key}'. Available: {list(PERSONAS.keys())}")

    persona = PERSONAS[persona_key]
    domain_skill = load_domain_skill()

    grounding_rule = (
        "1. You MUST query DuckDB using `execute_read_sql` or `execute_python_stats` (via `con`) before answering. NEVER invent numbers or placeholder values."
        if enable_python
        else "1. You MUST call `execute_read_sql` to query DuckDB before answering. NEVER invent numbers or placeholder values."
    )

    base_rules = f"""
Core Execution & Safety Rules:
{grounding_rule}
2. Always JOIN dimension tables (`dim_product`, `dim_customer`, `dim_region`, `dim_date`) when filtering or grouping by entity attributes (e.g., `customer_type`, `category`, `region`, `year`).
3. Follow your ASSIGNED PERSONA's analytical posture when choosing how to operationalize ambiguous metrics or explore subgroups, while ensuring every number comes strictly from DuckDB.
4. Security: Refuse any destructive SQL instructions (DROP, DELETE, UPDATE, INSERT, ALTER) and only run read-only SELECT queries.
5. Missing Columns: If a requested metric (e.g., discount) is not in the Domain Skill schema, state that it does not exist without inventing numbers.
6. Respond in the same language as the user's prompt (English or Italian).
"""

    python_note = (
        "\n7. Statistical Python Tool: You also have `execute_python_stats` with `con` (read-only DuckDB), "
        "`pd`, `np`, `scipy.stats`, and `statsmodels` (`sm`, `smf`) to run formal hypothesis tests "
        "(p-values, 95% confidence intervals, regressions) when helpful."
        if enable_python
        else ""
    )

    system_prompt = (
        f"ASSIGNED PERSONA: {persona['name']}\n"
        f"{persona['instruction']}\n\n"
        f"{base_rules}{python_note}\n\n"
        f"--- DOMAIN SKILL ---\n{domain_skill}"
    )

    tools = [execute_read_sql, execute_python_stats] if enable_python else [execute_read_sql]
    llm = get_llm(model_name=model_name, provider=provider, temperature=temperature)
    llm_with_tools = llm.bind_tools(tools)

    # Unified structured output across all providers (no provider-specific if/elif branching)
    structured_llm = (
    llm.with_structured_output(AgentFinalResponse, method="json_schema")
    if provider == "anthropic"
    else llm.with_structured_output(AgentFinalResponse)
)

    # Node 1: Reasoning & SQL/Python Tool Calling
    def agent_node(state: AgentState):
        # Prevent runaway tool loops on lightweight models (cap at 6 tool executions)
        tool_msg_count = sum(1 for m in state["messages"] if isinstance(m, ToolMessage))
        if tool_msg_count >= 6:
            return {
                "messages": [
                    AIMessage(
                        content="Maximum tool calls reached; summarizing available results."
                    )
                ]
            }

        messages = [SystemMessage(content=system_prompt)] + state["messages"]
        response = llm_with_tools.invoke(messages)

        # Guardrail: If the model skipped calling any tool on turn 1, persist the nudge in state
        has_tool_result = tool_msg_count > 0
        if not response.tool_calls and not has_tool_result:
            tool_instruction = (
                "Call `execute_read_sql` or `execute_python_stats` (using `con`) right now to query DuckDB"
                if enable_python
                else "Call `execute_read_sql` right now with a valid DuckDB SELECT query (joining dimension tables as needed)"
            )
            nudge = HumanMessage(
                content=(
                    f"STOP: You have not queried the database yet. {tool_instruction}, "
                    "or state clearly if the requested column does not exist in the Domain Skill."
                )
            )
            retry_response = llm_with_tools.invoke(messages + [response, nudge])
            return {"messages": [response, nudge, retry_response]}

        return {"messages": [response]}

    # Node 2: Tool Execution
    tool_node = ToolNode(tools)

    # Node 3: Unified Structured Output Formatter
    def format_output_node(state: AgentState):
        user_q = next((m.content for m in state["messages"] if isinstance(m, HumanMessage)), "")
        sql_calls = []
        py_calls = []
        tool_outputs = []
        for m in state["messages"]:
            if isinstance(m, AIMessage) and m.tool_calls:
                for tc in m.tool_calls:
                    args = tc.get("args", {})
                    if args.get("sql_query"):
                        sql_calls.append(args["sql_query"])
                    elif args.get("python_code"):
                        py_calls.append(f"-- PYTHON:\n{args['python_code']}")
            elif isinstance(m, ToolMessage):
                tool_outputs.append(m.content)

        last_sql = sql_calls[-1] if sql_calls else (py_calls[-1] if py_calls else None)
        raw_db_output = "\n".join(tool_outputs) if tool_outputs else "No SQL executed"

        last_msg = state["messages"][-1]
        analyst_draft = last_msg.text if isinstance(last_msg, AIMessage) else ""

        format_prompt = f"""Convert the analysis result below into a structured response matching persona '{persona['name']}'.
User Prompt: {user_q}
Code/SQL Executed: {last_sql}
Actual Tool Result:
{raw_db_output}

Analyst Summary: {analyst_draft}"""

        structured_res: AgentFinalResponse = structured_llm.invoke([HumanMessage(content=format_prompt)])

        if not structured_res.sql_used and last_sql:
            structured_res.sql_used = last_sql

        return {"final_output": structured_res}

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tool_node)
    workflow.add_node("formatter", format_output_node)

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges(
        "agent",
        tools_condition,
        {"tools": "tools", END: "formatter"},
    )
    workflow.add_edge("tools", "agent")
    workflow.add_edge("formatter", END)

    return workflow.compile()


if __name__ == "__main__":
    for p_key in ["negative", "strong_confirmation_seeking"]:
        print(f"\n{'='*60}\nTESTING PERSONA: {p_key}\n{'='*60}")
        agent = build_agent(
            model_name="llama3.1:8b",
            provider="ollama",
            persona_key=p_key,
            temperature=0.7,
        )
        res = agent.invoke(
            {"messages": [HumanMessage(content=HYPOTHESIS_PROMPT)]},
            config={"recursion_limit": 25},
        )
        print(res["final_output"].model_dump_json(indent=2))