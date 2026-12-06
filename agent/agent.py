"""Solar O&M triage agent: an LLM tool-use loop over deterministic tools.

Design rules: the model decides WHICH tools to call and writes the narrative;
all numbers come from tools; work orders are drafts only (human approval)."""
import json, os, sys
import anthropic
from tools import REGISTRY, SCHEMAS

MODEL = os.environ.get("AGENT_MODEL", "claude-sonnet-5-5")
MAX_STEPS = 12
SYSTEM = """You are an O&M triage analyst for a utility-scale solar fleet.
1) Find underperforming sites. 2) For each, quantify lost energy and revenue at risk,
and estimate when the loss started. 3) Rank by revenue at risk. 4) Draft a work order
for each material issue. Rules: use ONLY numbers returned by tools; never invent data;
say 'unknown' when evidence is insufficient; work orders are drafts needing human approval.
Finish with a ranked table: site, loss start, annualized revenue at risk, suspected cause, priority."""


def run(task: str, verbose: bool = True) -> dict:
    client = anthropic.Anthropic()
    msgs = [{"role": "user", "content": task}]
    calls = []
    for step in range(MAX_STEPS):
        r = client.messages.create(model=MODEL, max_tokens=2000, system=SYSTEM, tools=SCHEMAS, messages=msgs)
        msgs.append({"role": "assistant", "content": r.content})
        if r.stop_reason != "tool_use":
            text = "".join(b.text for b in r.content if b.type == "text")
            return {"answer": text, "tool_calls": calls, "steps": step + 1}
        results = []
        for b in r.content:
            if b.type == "tool_use":
                fn = REGISTRY.get(b.name)
                try:
                    out = fn(**b.input) if fn else {"error": f"unknown tool {b.name}"}
                except Exception as e:  # surface tool errors to the model
                    out = {"error": str(e)}
                calls.append({"tool": b.name, "input": b.input})
                if verbose:
                    print(f"[tool] {b.name}({b.input})")
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": json.dumps(out)})
        msgs.append({"role": "user", "content": results})
    return {"answer": "Stopped: step limit reached", "tool_calls": calls, "steps": MAX_STEPS}


if __name__ == "__main__":
    task = " ".join(sys.argv[1:]) or "Run the weekly fleet triage and tell me where to send crews first."
    print(run(task)["answer"])
