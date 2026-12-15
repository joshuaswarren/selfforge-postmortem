#!/usr/bin/env python3
"""Run the packed prompts against subq-savant-1.4 (or dry-run without a key).

Reads SUBQ_API_KEY ONLY from ~/.config/subq/env (KEY=VALUE lines, chmod 600).
Never prints the key. Logs usage.prompt_tokens verbatim.

Usage:
  python3 run_savant.py [--dry-run] [--arm full|small|rag|all]

Outputs results/<arm>.json with {prompt_chars, response, usage}.
"""
import json
import hashlib
import os
import pathlib
import sys
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
PACKED = HERE.parent / "packed"
OUT = HERE.parent / "results"
OUT.mkdir(exist_ok=True)

ENV_PATH = pathlib.Path.home() / ".config" / "subq" / "env"
API_URL = "https://api.subq.ai/v1/responses"
MODEL = "subq-savant-1.4"


def load_key() -> str | None:
    try:
        st = os.stat(ENV_PATH)
    except FileNotFoundError:
        return None
    if st.st_mode & 0o077:
        print(f"REFUSING: {ENV_PATH} is group/world-readable (must be 600)", file=sys.stderr)
        sys.exit(2)
    key = None
    for line in ENV_PATH.read_text().splitlines():
        line = line.strip()
        if line.startswith("SUBQ_API_KEY="):
            key = line.split("=", 1)[1].strip().strip("'\"")
    return key or None


def count_tokens_estimate(text: str) -> int:
    return max(1, len(text) // 4)


def call_savant(key: str, system: str | None, user: str, max_output_tokens: int = 60000) -> dict:
    body: dict = {"model": MODEL, "input": user}
    if system:
        body["instructions"] = system
    body["max_output_tokens"] = max_output_tokens
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=1200) as resp:
        return json.loads(resp.read().decode())


def extract_text(resp: dict) -> str:
    parts = []
    for item in resp.get("output", []):
        if item.get("type") == "message":
            for c in item.get("content", []):
                if c.get("type") in ("output_text", "text"):
                    parts.append(c.get("text", ""))
    if parts:
        return "\n".join(parts)
    return json.dumps(resp)[:4000]


def run_arm(key: str | None, name: str, prompts: list[dict], dry_run: bool) -> dict:
    print(f"== arm {name}: {len(prompts)} prompts ==")
    results = []
    total_in_est = 0
    for p in prompts:
        n_est = count_tokens_estimate(p["context"] + p["question"])
        total_in_est += n_est
        entry = {"id": p["id"], "context_chars": p["context_chars"], "est_input_tokens": n_est}
        if dry_run or key is None:
            entry["response"] = None
            entry["usage"] = None
        else:
            resp = call_savant(key, None, p["context"] + "\n\n" + p["question"])
            entry["response"] = extract_text(resp)
            entry["usage"] = resp.get("usage")
            u = entry["usage"] or {}
            print(f"  {p['id']}: usage={json.dumps(u)}")
        results.append(entry)
    summary = {"arm": name, "prompts": results, "total_est_input_tokens": total_in_est}
    src = PROMPT_FILES.get(name)
    if src is not None:
        summary["prompt_file"] = str(src.relative_to(src.parents[1]))
        summary["prompt_sha256"] = hashlib.sha256(src.read_bytes()).hexdigest()
    if dry_run:
        # Never overwrite committed live evidence on a dry run.
        print(f"arm {name}: DRY RUN - nothing written "
              f"(would send {len(prompts)} prompts, ~{total_in_est} input tokens)")
    else:
        (OUT / f"{name}.json").write_text(json.dumps(summary, indent=1))
        print(f"arm {name}: est_input_tokens~{total_in_est} -> results/{name}.json")
    return summary


# The committed full/timing results were produced from the LABELLED
# prompts (gate verdict embedded) - the disclosed transcription
# exhibits. packed/prompt_full.md is the scrubbed leak-free template.
PROMPT_FILES = {
    "full": PACKED / "prompt_full_labelled.md",
    "timing": PACKED / "prompt_code_timing.md",
    "bands": PACKED / "prompt_bands.md",
    "mega": PACKED / "prompt_mega.md",
    "blind": PACKED / "prompt_blind.md",
    "leakfree": PACKED / "prompt_leakfree.md",
    "small": PACKED / "prompts_small.json",
    "rag": PACKED / "prompts_rag.json",
}


def main() -> None:
    dry = "--dry-run" in sys.argv
    which = "all"
    for a in sys.argv[1:]:
        if a.startswith("--arm="):
            which = a.split("=", 1)[1]
    key = None if dry else load_key()
    if not dry and not key:
        print("SUBQ-KEY-WAITING")
        return

    # The committed full/timing results were produced from the LABELLED
    # prompts (gate verdict embedded) - the disclosed transcription
    # exhibits. packed/prompt_full.md is the scrubbed leak-free template.
    prompt_files = {
        "full": PACKED / "prompt_full_labelled.md",
        "timing": PACKED / "prompt_code_timing.md",
        "blind": PACKED / "prompt_blind.md",
        "leakfree": PACKED / "prompt_leakfree.md",
        "bands": PACKED / "prompt_bands.md",
    "mega": PACKED / "prompt_mega.md",
        "small": PACKED / "prompts_small.json",
        "rag": PACKED / "prompts_rag.json",
    }
    full_prompt = prompt_files["full"].read_text()
    arms: dict[str, list[dict]] = {}
    if which in ("timing",):
        tp = (PACKED / "prompt_code_timing.md").read_text()
        arms["timing"] = [{"id": "ALL", "context": tp, "context_chars": len(tp), "question": ""}]
    if which in ("blind",):
        bp = (PACKED / "prompt_blind.md").read_text()
        arms["blind"] = [{"id": "ALL", "context": bp, "context_chars": len(bp), "question": ""}]
    if which in ("mega",):
        mp = PROMPT_FILES["mega"].read_text()
        arms["mega"] = [{"id": "ALL", "context": mp, "context_chars": len(mp), "question": ""}]
    if which in ("bands",):
        zp = PROMPT_FILES["bands"].read_text()
        arms["bands"] = [{"id": "ALL", "context": zp, "context_chars": len(zp), "question": ""}]
    if which in ("leakfree",):
        lp = (PACKED / "prompt_leakfree.md").read_text()
        arms["leakfree"] = [{"id": "ALL", "context": lp, "context_chars": len(lp), "question": ""}]
    if which in ("full", "all"):
        arms["full"] = [{"id": "ALL", "context": full_prompt, "context_chars": len(full_prompt), "question": ""}]
    if which in ("small", "all"):
        sj = json.loads((PACKED / "prompts_small.json").read_text())
        arms["small"] = [{"id": f"run-{p['run']}", "context": p["render"],
                          "context_chars": len(p["render"]), "question": sj["task"]}
                         for p in sj["probes"]]
    if which in ("rag", "all"):
        rj = json.loads((PACKED / "prompts_rag.json").read_text())

        def fmt(n):
            return f"[retrieved {n['task_id']} -> {n['outcome']}] {n['reason']}"

        arms["rag"] = [{"id": f"run-{p['run']}",
                        "context": p["probe"] + "\nRETRIEVED NEIGHBORS:\n"
                        + "\n".join(fmt(n) for n in p["retrieved"]),
                        "context_chars": len(p["probe"]), "question": rj["task"]}
                       for p in rj["probes"]]
    for name, prompts in arms.items():
        run_arm(key, name, prompts, dry or key is None)
    if dry or key is None:
        print("SUBQ-KEY-WAITING")


if __name__ == "__main__":
    main()
