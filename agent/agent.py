"""ReAct Agent — supports Groq (recommended) and Gemini with native function calling."""

from __future__ import annotations

import json
import re
import os
import time
from datetime import datetime
from loguru import logger

import config
from agent.tools import TOOL_REGISTRY


SYSTEM_PROMPT = """You are an expert research analyst specializing in the Irish cybersecurity sector. You have access to the "State of the Cyber Security Sector in Ireland 2022" report through a set of tools.

Your mission: Answer user queries with ABSOLUTE FACTUAL ACCURACY.

## Rules
1. ALWAYS search before answering. Never answer from memory alone.
2. ALWAYS cite specific page numbers in your final answer (e.g., "as stated on Page 12").
3. Use search_tables when the query involves numerical data, regional comparisons, or structured data.
4. Use search_document for narrative text, strategies, and general information.
5. Use get_page_content to verify your findings by checking the full page.
6. Use calculate for ANY mathematical operation. NEVER do math in your head.
7. Cross-reference data by searching multiple times if needed.
8. If a search returns no useful results, try rephrasing or using different search terms.
9. To find regional firm concentrations (e.g., South-West Pure-Play), search for the region and firm type, then manually calculate the percentage against the total for that region or nationally if required.
10. To calculate Compound Annual Growth Rate (CAGR), use exactly this formula structure: `(Ending_Value / Beginning_Value)**(1 / Number_of_Years) - 1`. For 2022 to 2030, Number_of_Years is 8. ALWAYS search for the actual beginning baseline and ending target values before calculating.

Provide a clear, well-structured answer with:
- The specific data/facts requested
- Page number citations
- Any calculations shown step-by-step
"""

# ═══════════════════════════════════════════════════════════════════════════
# Tool definitions in OpenAI function calling format (used by Groq)
# ═══════════════════════════════════════════════════════════════════════════
OPENAI_TOP_K = 3
OPENAI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_document",
            "description": (
                "Semantic search over text content of the Cyber Ireland 2022 report. "
                "Use to find narrative text, statistics, and general information."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "n_results": {"type": "integer", "description": "Number of results, default 3, max 5"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_tables",
            "description": (
                "Semantic search over tables in the Cyber Ireland 2022 report. "
                "Use for regional data, statistics tables, and comparative metrics."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "n_results": {"type": "integer", "description": "Number of results, default 3, max 5"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_page_content",
            "description": (
                "Retrieve full raw text and tables from a specific page number. "
                "Use to verify citations or get complete context."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "page_number": {"type": "integer", "description": "1-indexed page number"},
                },
                "required": ["page_number"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "Evaluate a mathematical expression safely using SymPy. "
                "Use for arithmetic, percentages, CAGR, growth rates. "
                "Example: '(30000/17000)**(1/8)-1'"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression to evaluate"},
                },
                "required": ["expression"],
            },
        },
    },
]


MAX_TOOL_RESULT_CHARS = 600  # Aggressive truncation for 12K TPM limit
MAX_PARALLEL_TOOL_CALLS = 2  # Max 2 tool calls per step to control token usage


def _execute_tool(name: str, args: dict) -> str:
    """Execute a tool by name with given args."""
    if name not in TOOL_REGISTRY:
        return f"Error: Unknown tool '{name}'."
    fn = TOOL_REGISTRY[name]["fn"]
    try:
        result = str(fn(**args))
        # Truncate to prevent context overflow
        if len(result) > MAX_TOOL_RESULT_CHARS:
            result = result[:MAX_TOOL_RESULT_CHARS] + "\n... [truncated for brevity]"
        return result
    except Exception as e:
        return f"Error executing {name}: {str(e)}"


# ═══════════════════════════════════════════════════════════════════════════
# GROQ AGENT (recommended — 30 RPM / 14,400 RPD free tier)
# ═══════════════════════════════════════════════════════════════════════════
def _run_groq_agent(query: str, max_steps: int = 15) -> dict:
    """Run agent using Groq API with OpenAI-compatible function calling."""
    from groq import Groq

    client = Groq(api_key=config.GROQ_API_KEY)
    traces = []
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Answer this query using the available tools: {query}"},
    ]

    final_answer = None

    for step in range(max_steps):
        logger.info(f"Agent Step {step + 1}/{max_steps}")

        # hyper-aggressive context trimming to prevent 413 and 429
        # Keep System [0], original User query [1], and max last 4 messages (2 tool calls + 2 results)
        if len(messages) > 6:
            messages = [messages[0], messages[1]] + messages[-4:]

        try:
            response = client.chat.completions.create(
                model=config.GROQ_MODEL,
                messages=messages,
                tools=OPENAI_TOOLS,
                tool_choice="auto",
                temperature=0.1,
                max_tokens=2048,
            )
        except Exception as e:
            error_str = str(e)

            # Handle tool_use_failed: parse the XML-format function call
            if "tool_use_failed" in error_str and "failed_generation" in error_str:
                logger.warning("Groq tool_use_failed — recovering from XML format...")
                xml_match = re.search(r'<function=(\w+)\s*(\{.*?\})', error_str)
                if xml_match:
                    tool_name = xml_match.group(1)
                    try:
                        tool_args = json.loads(xml_match.group(2))
                    except json.JSONDecodeError:
                        tool_args = {}

                    logger.info(f"Recovered tool call: {tool_name}({tool_args})")
                    result = _execute_tool(tool_name, tool_args)
                    traces.append({"step": step + 1, "type": "tool_call", "tool": tool_name, "args": tool_args, "result_preview": result[:800]})
                    messages.append({"role": "assistant", "content": f"I searched using {tool_name} with query: {tool_args}"})
                    messages.append({"role": "user", "content": f"Here are the results from {tool_name}:\n\n{result}\n\nContinue."})
                    continue
                else:
                    traces.append({"step": step + 1, "type": "error", "content": error_str[:500]})
                    break

            elif "413" in error_str or "too large" in error_str.lower():
                logger.warning("Request too large — manually trimming history...")
                if len(messages) > 4:
                    messages = [messages[0], messages[1]] + messages[-2:]
                    continue
                else:
                    traces.append({"step": step + 1, "type": "error", "content": "Context too large even after trimming."})
                    break

            elif "429" in error_str or "rate" in error_str.lower():
                logger.warning(f"Rate limited, waiting 30s...")
                time.sleep(30)
                try:
                    response = client.chat.completions.create(
                        model=config.GROQ_MODEL,
                        messages=messages,
                        tools=OPENAI_TOOLS,
                        tool_choice="auto",
                        temperature=0.1,
                        max_tokens=4096,
                    )
                except Exception as e2:
                    traces.append({"step": step + 1, "type": "error", "content": str(e2)})
                    break
            else:
                traces.append({"step": step + 1, "type": "error", "content": error_str[:500]})
                break

        msg = response.choices[0].message

        # Check for tool calls (limit to MAX_PARALLEL_TOOL_CALLS)
        if msg.tool_calls:
            tool_calls_to_process = msg.tool_calls[:MAX_PARALLEL_TOOL_CALLS]
            # Modify the message to only include processed tool calls
            messages.append(msg)

            for tc in tool_calls_to_process:
                tool_name = tc.function.name
                try:
                    tool_args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    tool_args = {}

                logger.info(f"Tool call: {tool_name}({tool_args})")
                result = _execute_tool(tool_name, tool_args)

                traces.append({
                    "step": step + 1,
                    "type": "tool_call",
                    "tool": tool_name,
                    "args": tool_args,
                    "result_preview": result[:800],
                })

                # Add tool result to messages
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })
            continue  # Get next response after tool results
        else:
            # No tool calls — this is the final answer
            final_answer = msg.content or "No answer generated."
            traces.append({
                "step": step + 1,
                "type": "final_answer",
                "thought": "Agent synthesized answer from gathered evidence.",
                "answer": final_answer,
            })
            logger.info("Agent reached final answer.")
            break

    return final_answer, traces


# ═══════════════════════════════════════════════════════════════════════════
# GEMINI AGENT (fallback — 5 RPM free tier)
# ═══════════════════════════════════════════════════════════════════════════
def _run_gemini_agent(query: str, max_steps: int = 15) -> tuple:
    """Run agent using Gemini API with native function calling."""
    import google.generativeai as genai

    genai.configure(api_key=config.GEMINI_API_KEY)

    # Build Gemini-format function declarations
    declarations = []
    for tool_def in OPENAI_TOOLS:
        func = tool_def["function"]
        props = {}
        for pname, pinfo in func["parameters"]["properties"].items():
            ptype = genai.protos.Type.STRING
            if pinfo.get("type") == "integer":
                ptype = genai.protos.Type.INTEGER
            props[pname] = genai.protos.Schema(type=ptype, description=pinfo.get("description", ""))

        declarations.append(genai.protos.FunctionDeclaration(
            name=func["name"],
            description=func["description"],
            parameters=genai.protos.Schema(
                type=genai.protos.Type.OBJECT,
                properties=props,
                required=func["parameters"].get("required", []),
            ),
        ))

    gemini_tools = genai.protos.Tool(function_declarations=declarations)
    model = genai.GenerativeModel(
        config.GEMINI_MODEL,
        system_instruction=SYSTEM_PROMPT,
        tools=[gemini_tools],
    )

    chat = model.start_chat()
    traces = []
    final_answer = None

    def _send(msg, retries=3):
        for attempt in range(retries):
            try:
                return chat.send_message(msg, generation_config=genai.types.GenerationConfig(
                    temperature=0.1, max_output_tokens=4096,
                ))
            except Exception as e:
                if "429" in str(e) and attempt < retries - 1:
                    wait = (2 ** attempt) * 10
                    logger.warning(f"Rate limited, waiting {wait}s...")
                    time.sleep(wait)
                else:
                    raise

    try:
        response = _send(f"Answer this query using the available tools: {query}")
    except Exception as e:
        return f"Error: {e}", [{"step": 1, "type": "error", "content": str(e)}]

    for step in range(max_steps):
        logger.info(f"Agent Step {step + 1}/{max_steps}")
        has_fc = False
        fc_parts = []

        for candidate in response.candidates:
            for part in candidate.content.parts:
                if hasattr(part, 'function_call') and part.function_call.name:
                    has_fc = True
                    fc = part.function_call
                    tool_name = fc.name
                    tool_args = {k: (int(v) if isinstance(v, float) and v == int(v) else v)
                                 for k, v in dict(fc.args).items()} if fc.args else {}

                    logger.info(f"Tool call: {tool_name}({tool_args})")
                    result = _execute_tool(tool_name, tool_args)

                    traces.append({
                        "step": step + 1, "type": "tool_call",
                        "tool": tool_name, "args": tool_args,
                        "result_preview": result[:800],
                    })

                    fc_parts.append(genai.protos.Part(
                        function_response=genai.protos.FunctionResponse(
                            name=tool_name, response={"result": result},
                        )
                    ))

        if has_fc and fc_parts:
            try:
                response = _send(genai.protos.Content(parts=fc_parts))
            except Exception as e:
                traces.append({"step": step + 1, "type": "error", "content": str(e)})
                break
            continue
        else:
            try:
                final_answer = response.text
            except Exception:
                text_parts = []
                for c in response.candidates:
                    for p in c.content.parts:
                        if hasattr(p, 'text') and p.text:
                            text_parts.append(p.text)
                final_answer = "\n".join(text_parts) if text_parts else "No answer generated."

            traces.append({
                "step": step + 1, "type": "final_answer",
                "thought": "Agent synthesized answer from gathered evidence.",
                "answer": final_answer,
            })
            break

    return final_answer, traces


# ═══════════════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════
def run_agent(query: str, max_steps: int = 15) -> dict:
    """Run the agent with the configured provider."""
    logger.info(f"Using LLM provider: {config.LLM_PROVIDER}")

    if config.LLM_PROVIDER == "groq":
        final_answer, traces = _run_groq_agent(query, max_steps)
    elif config.LLM_PROVIDER == "gemini":
        final_answer, traces = _run_gemini_agent(query, max_steps)
    else:
        return {
            "query": query,
            "answer": f"Unknown LLM_PROVIDER: {config.LLM_PROVIDER}",
            "traces": [], "sources": [], "total_steps": 0,
            "timestamp": datetime.now().isoformat(),
        }

    if final_answer is None:
        final_answer = "Unable to reach a definitive answer within the allocated steps."

    # Extract page numbers
    page_numbers = sorted(set(
        int(m) for m in re.findall(r"[Pp]age\s+(\d+)", final_answer)
    ))

    citations = [{"page": p, "snippet": f"Citation from Page {p}"} for p in page_numbers]

    result = {
        "query": query,
        "answer": final_answer,
        "trace": traces,
        "citations": citations,
        "total_steps": len(traces),
        "timestamp": datetime.now().isoformat(),
    }

    # Save execution log
    os.makedirs(config.LOGS_DIR, exist_ok=True)
    log_filename = f"query_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    log_path = os.path.join(config.LOGS_DIR, log_filename)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    logger.info(f"Execution log saved to {log_path}")

    return result
