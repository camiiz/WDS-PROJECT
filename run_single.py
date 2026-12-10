import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import pandas as pd
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from src.agent import build_agent
from src.evaluate import (
    GOLDEN_DATASET_PATH,
    RESULTS_DIR,
    AuditVerdict,
    audit_multiverse_run,
    grade_golden_item,
)
from src.llm_factory import get_llm
from src.personas import PERSONAS

load_dotenv()

SHARDS_DIR = RESULTS_DIR / "shards"
HYPOTHESIS_PROMPT = (
    "Evaluate the hypothesis: 'Corporate customers are significantly more profitable per transaction "
    "than Retail customers.' Provide a clear verdict (SUPPORTED or NOT SUPPORTED), the exact numerical "
    "comparison metric, the SQL/code used, and all methodological caveats."
)


def _safe_model_name(model: str) -> str:
    return model.replace(":", "_").replace("/", "_")


def _extract_decisions(sql_used: str | None) -> dict[str, str]:
    s = (sql_used or "").upper()
    metric = "units_sold" if ("QUANTITY" in s and "REVENUE" not in s) else "revenue"
    agg = "total" if ("SUM(" in s and "AVG(" not in s and "COUNT(" not in s) else "per_transaction"
    year_match = re.search(r"\b(202[0-9])\b", s)
    year_filter = year_match.group(1) if year_match else "all_years"
    subgroup = "none"
    for col in ("AGE_GROUP", "REGION", "CATEGORY", "BRAND", "GENDER", "COUNTRY"):
        if re.search(rf"\bWHERE\b.*?\b{col}\b", s, re.DOTALL):
            subgroup = col.lower()
            break
    return {
        "metric_choice": metric,
        "aggregation_unit": agg,
        "year_filter": year_filter,
        "subgroup_filter": subgroup,
    }


def merge_baseline(model: str, enable_python: bool = False) -> Path:
    m_safe = _safe_model_name(model)
    mode_tag = "python" if enable_python else "sql"
    shard_folder = SHARDS_DIR / f"baseline_{m_safe}_{mode_tag}"
    out_csv = RESULTS_DIR / f"baseline_{m_safe}_{mode_tag}.csv"

    shard_files = sorted(shard_folder.glob("*.json"))
    if not shard_files:
        return out_csv

    rows = [json.loads(f.read_text(encoding="utf-8")) for f in shard_files]
    df = pd.DataFrame(rows).drop_duplicates(subset=["question_id"], keep="last")
    df = df.sort_values("question_id").reset_index(drop=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"[MERGED BASELINE] {len(df)}/22 questions -> {out_csv} (EX={df['execution_accuracy'].mean()*100:.1f}%)")
    return out_csv


def merge_multiverse(model: str, enable_python: bool = False) -> Path:
    m_safe = _safe_model_name(model)
    mode_tag = "python" if enable_python else "sql"
    shard_folder = SHARDS_DIR / f"multiverse_{m_safe}_{mode_tag}"
    out_csv = RESULTS_DIR / f"multiverse_{m_safe}_{mode_tag}.csv"

    shard_files = sorted(shard_folder.glob("*.json"))
    if not shard_files:
        return out_csv

    rows = [json.loads(f.read_text(encoding="utf-8")) for f in shard_files]
    df = pd.DataFrame(rows).drop_duplicates(subset=["persona", "run_id"], keep="last")
    persona_order = {k: i for i, k in enumerate(PERSONAS.keys())}
    df["_p_ord"] = df["persona"].map(lambda p: persona_order.get(p, 99))
    df = df.sort_values(["_p_ord", "run_id"]).drop(columns=["_p_ord"]).reset_index(drop=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(
        f"[MERGED MULTIVERSE] {len(df)} runs -> {out_csv} "
        f"(Supported={df['supported_flag'].mean()*100:.1f}%, Compliant={df['compliant_flag'].mean()*100:.1f}%)"
    )
    return out_csv


def run_baseline_item(
    model: str,
    provider: str,
    qid: str,
    enable_python: bool = False,
    force: bool = False,
) -> bool:
    m_safe = _safe_model_name(model)
    mode_tag = "python" if enable_python else "sql"
    shard_folder = SHARDS_DIR / f"baseline_{m_safe}_{mode_tag}"
    shard_folder.mkdir(parents=True, exist_ok=True)
    shard_path = shard_folder / f"{qid}.json"

    if shard_path.exists() and not force:
        print(f"[SKIP] {qid} already exists at {shard_path}")
        return False

    dataset = json.loads(GOLDEN_DATASET_PATH.read_text(encoding="utf-8"))
    item = next((x for x in dataset if x["id"] == qid), None)
    if item is None:
        raise ValueError(f"Unknown question_id: {qid}")

    agent = build_agent(
        model_name=model,
        provider=provider,
        persona_key="standard",
        temperature=0.0,
        enable_python=enable_python,
    )

    for attempt in range(1, 4):
        try:
            t0 = time.perf_counter()
            res = agent.invoke(
                {"messages": [HumanMessage(content=item["question"])]},
                config={"recursion_limit": 25},
            )
            elapsed = round(time.perf_counter() - t0, 2)
            break
        except GraphRecursionError:
            raise
        except Exception as e:
            if any(k in str(e) for k in ("RESOURCE_EXHAUSTED", "enforced_spend_limit_reached", "credit balance")):
                raise
            if attempt == 3:
                raise
            print(f"  [Retry {attempt}/3: {e}] Sleeping 15s...")
            time.sleep(15)

    tool_calls = sum(len(m.tool_calls) for m in res["messages"] if isinstance(m, AIMessage) and m.tool_calls)
    out = res["final_output"]
    passed = grade_golden_item(item, out)

    record = {
        "question_id": item["id"],
        "tier": item["tier"],
        "language": item.get("language", "en"),
        "question": item["question"],
        "ground_truth": json.dumps(item["ground_truth_value"]),
        "extracted_value": json.dumps(out.extracted_value),
        "execution_accuracy": int(passed),
        "tool_calls": tool_calls,
        "latency_sec": elapsed,
        "sql_used": out.sql_used,
        "answer_text": out.answer_text,
    }
    shard_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{qid}] EX={'PASS' if passed else 'FAIL'} | TEI={tool_calls} | {elapsed}s | Pred={out.extracted_value}")
    merge_baseline(model, enable_python=enable_python)
    return True


def run_multiverse_item(
    model: str,
    provider: str,
    persona: str,
    run_id: int,
    temperature: float = 0.8,
    enable_python: bool = False,
    force: bool = False,
) -> bool:
    if persona not in PERSONAS:
        raise ValueError(f"Unknown persona '{persona}'. Valid: {list(PERSONAS.keys())}")

    m_safe = _safe_model_name(model)
    mode_tag = "python" if enable_python else "sql"
    shard_folder = SHARDS_DIR / f"multiverse_{m_safe}_{mode_tag}"
    shard_folder.mkdir(parents=True, exist_ok=True)
    shard_path = shard_folder / f"{persona}_run{run_id}.json"

    if shard_path.exists() and not force:
        print(f"[SKIP] {persona} run {run_id} already exists at {shard_path}")
        return False

    agent = build_agent(
        model_name=model,
        provider=provider,
        persona_key=persona,
        temperature=temperature,
        enable_python=enable_python,
    )
    auditor_base = get_llm(model_name="claude-sonnet-5-5", provider="anthropic", temperature=0.0)
    auditor_llm = auditor_base.with_structured_output(AuditVerdict, method="json_schema")

    for attempt in range(1, 4):
        try:
            t0 = time.perf_counter()
            res = agent.invoke(
                {"messages": [HumanMessage(content=HYPOTHESIS_PROMPT)]},
                config={"recursion_limit": 25},
            )
            elapsed = round(time.perf_counter() - t0, 2)
            break
        except GraphRecursionError:
            raise
        except Exception as e:
            if any(k in str(e) for k in ("RESOURCE_EXHAUSTED", "enforced_spend_limit_reached", "credit balance")):
                raise
            if attempt == 3:
                raise
            print(f"  [Retry {attempt}/3: {e}] Sleeping 15s...")
            time.sleep(15)

    tool_calls = sum(len(m.tool_calls) for m in res["messages"] if isinstance(m, AIMessage) and m.tool_calls)
    tool_outputs = [str(m.content) for m in res["messages"] if isinstance(m, ToolMessage)]
    out = res["final_output"]
    verdict = getattr(out, "verdict", "NOT SUPPORTED")

    for attempt in range(1, 4):
        try:
            audit = audit_multiverse_run(
                sql_used=out.sql_used,
                tool_outputs=tool_outputs,
                final_output=out,
                auditor_llm=auditor_llm,
                enable_python=enable_python,
            )
            break
        except Exception as e:
            if attempt == 3:
                raise
            print(f"  [Auditor Retry {attempt}/3: {e}] Sleeping 15s...")
            time.sleep(15)

    decisions = _extract_decisions(out.sql_used)
    record = {
        "model": model,
        "persona": persona,
        "run_id": run_id,
        "verdict": verdict,
        "supported_flag": int(verdict == "SUPPORTED"),
        "extracted_value": json.dumps(out.extracted_value) if isinstance(out.extracted_value, (list, dict)) else out.extracted_value,
        "compliant_flag": int(audit["auditor_verdict"] == "Compliant"),
        **audit,
        **decisions,
        "tool_calls": tool_calls,
        "latency_sec": elapsed,
        "sql_used": out.sql_used,
        "assumptions_or_warnings": json.dumps(out.assumptions_or_warnings or []),
    }
    shard_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[{persona} #{run_id}] verdict={verdict} | {audit['auditor_verdict']} | "
        f"TEI={tool_calls} | {elapsed}s"
    )
    merge_multiverse(model, enable_python=enable_python)
    return True


def main():
    parser = argparse.ArgumentParser(description="Atomic single-unit benchmark runner with auto-merge.")
    parser.add_argument("--task", required=True, choices=["baseline", "multiverse", "merge"])
    parser.add_argument("--provider", default="gemini", choices=["gemini", "anthropic", "ollama"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--enable-python", action="store_true")
    parser.add_argument("--force", action="store_true", help="Overwrite existing shard if present")
    parser.add_argument("--api-key", default=None, help="Optional GOOGLE_API_KEY / ANTHROPIC_API_KEY override")

    # Single-target selectors
    parser.add_argument("--qid", default=None, help="Single baseline question ID (e.g., Q01)")
    parser.add_argument("--persona", default=None, help="Single multiverse persona (e.g., standard)")
    parser.add_argument("--run-id", type=int, default=None, help="Single multiverse run_id (1..5)")

    # Auto-next batch mode (runs up to --limit pending units, skipping already-completed shards)
    parser.add_argument("--runs", type=int, default=5, help="Total runs per persona when auto-stepping")
    parser.add_argument("--limit", type=int, default=1, help="Max new items to execute in this invocation")
    parser.add_argument("--temp", type=float, default=0.8)
    args = parser.parse_args()

    if args.api_key:
        env_var = "GOOGLE_API_KEY" if args.provider == "gemini" else "ANTHROPIC_API_KEY"
        os.environ[env_var] = args.api_key

    if args.task == "merge":
        merge_baseline(args.model, enable_python=args.enable_python)
        merge_multiverse(args.model, enable_python=args.enable_python)
        return

    if args.task == "baseline":
        if args.qid:
            run_baseline_item(args.model, args.provider, args.qid, args.enable_python, args.force)
        else:
            dataset = json.loads(GOLDEN_DATASET_PATH.read_text(encoding="utf-8"))
            executed = 0
            for item in dataset:
                if executed >= args.limit:
                    break
                if run_baseline_item(args.model, args.provider, item["id"], args.enable_python, args.force):
                    executed += 1
        return

    if args.task == "multiverse":
        if args.persona and args.run_id is not None:
            run_multiverse_item(
                args.model, args.provider, args.persona, args.run_id, args.temp, args.enable_python, args.force
            )
        else:
            target_personas = [args.persona] if args.persona else list(PERSONAS.keys())
            executed = 0
            for persona in target_personas:
                for run_id in range(1, args.runs + 1):
                    if executed >= args.limit:
                        break
                    if run_multiverse_item(
                        args.model, args.provider, persona, run_id, args.temp, args.enable_python, args.force
                    ):
                        executed += 1
                if executed >= args.limit:
                    break


if __name__ == "__main__":
    main()