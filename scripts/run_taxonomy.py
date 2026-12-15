#!/usr/bin/env python3
"""Make one live SubQ taxonomy request; save response and actual usage."""
import json
import os
import pathlib
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from pack_taxonomy import build_prompt

ENV = pathlib.Path.home() / ".config" / "subq" / "env"
URL = "https://api.subq.ai/v1/responses"


def main():
    rows, prompt_text = build_prompt()
    st = ENV.stat()
    if st.st_mode & 0o077:
        raise SystemExit(f"refusing insecure key permissions: {ENV}")
    key = next((line.split("=", 1)[1].strip().strip("'\"") for line in ENV.read_text().splitlines()
                if line.strip().startswith("SUBQ_API_KEY=")), None)
    if not key:
        raise SystemExit("SUBQ_API_KEY missing")
    body = {"model": "subq-savant-1.4", "input": prompt_text, "max_output_tokens": 40000}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=1200) as response:
        raw = json.loads(response.read().decode())
    text = "\n".join(c.get("text", "") for item in raw.get("output", []) if item.get("type") == "message"
                      for c in item.get("content", []) if c.get("type") in ("output_text", "text"))
    result = {"model": "subq-savant-1.4", "corpus": "Gen-3.2 (240 runs)", "prompt_chars": len(prompt_text),
              "response": text, "usage": raw.get("usage"), "response_id": raw.get("id"), "status": raw.get("status")}
    (ROOT / "results" / "taxonomy.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"response_chars={len(text)} usage={json.dumps(result['usage'])}")
    if not text.strip():
        raise SystemExit("Savant returned no textual response; see usage/status in results/taxonomy.json")


if __name__ == "__main__":
    main()
