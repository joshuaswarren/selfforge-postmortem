#!/usr/bin/env python3
"""Build docs/index.html: the zero-dependency, GitHub-Pages-ready
SelfForge Kernel-Evolution Studio.

Single self-contained HTML file (no CDN, no fetch, no build step): all
data is embedded as one JSON blob generated deterministically from
data/*.jsonl + results/cycles.json + results/synthesis*.json, so CI can
verify byte-reproducibility with `git diff --exit-code docs/index.html`.

Editorial "nameplate" aesthetic: serif display type, hairline rules,
off-white paper, one accent color. Pure vanilla JS interactivity:
run explorer (filter/search 960 runs, per-task lineage), dead-end cycle
board (caught-by-full vs caught-by-RAG vs missed), head-to-head table,
and a replay of the live Savant synthesis traces.
"""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"
GENS = ("g32", "g33", "g331", "g34")
FILES = {
    "g32": "evalg32_v4_all.jsonl",
    "g33": "g33-eval-all.jsonl",
    "g331": "g331-eval-all.jsonl",
    "g34": "g34-eval-all.jsonl",
}


def load_runs():
    runs = []
    for tag, fn in FILES.items():
        for i, line in enumerate((DATA / fn).open()):
            r = json.loads(line)
            runs.append({
                "k": f"{tag}-{i}", "g": tag, "t": r["task_id"], "f": r["family"],
                "v": r.get("verdict") or "none",
                "r": (r.get("reason") or "").strip(),
                "s": r.get("speedup"),
                "src": (r.get("source") or "").strip(),
            })
    return runs


def esc(s: str) -> str:
    return s.replace("</", "<\\/")


def main() -> None:
    runs = load_runs()
    cycles = json.loads((RESULTS / "cycles.json").read_text())
    syn = json.loads((RESULTS / "synthesis.json").read_text())
    traces = {}
    for arm in ("full_detect", "full_synth", "rag_detect", "rag_synth"):
        d = json.loads((RESULTS / f"synthesis_{arm}.json").read_text())
        traces[arm] = {
            "response": d.get("response") or "",
            "usage": d.get("usage") or {},
            "kind": d.get("response_kind"),
            "prompt_sha256": d.get("prompt_sha256"),
        }

    hws = [json.loads(path.read_text()) for path in sorted(RESULTS.glob("hardware_verification*.json"))]
    ladder_path = RESULTS / "ladder.json"
    ladder = json.loads(ladder_path.read_text()) if ladder_path.exists() else None
    matrix_path = RESULTS / "cycle_matrix.json"
    ladder_matrix = json.loads(matrix_path.read_text()) if matrix_path.exists() else None

    blob = {
        "runs": runs,
        "hws": hws,
        "ladder": ladder,
        "ladderMatrix": ladder_matrix,
        "cycles": cycles["cycles"],
        "famPass": cycles["family_passes_per_gen"],
        "lineage": cycles["task_lineage"],
        "synthesis": {
            "detection": {a: {k: syn["detection"][a][k] for k in
                              ("reported_count", "overall", "probe_reachable", "matches", "missed")}
                          for a in ("full_detect", "rag_detect")},
            "synthesis": {a: {k: syn["synthesis"][a][k] for k in
                              ("proposed", "valid", "yield_rate", "ast_valid_rate",
                               "novel_rate", "mutations")}
                          for a in ("full_synth", "rag_synth")},
            "spend": syn["spend"],
            "ground_truth_cycles": syn["ground_truth_cycles"],
        },
        "traces": traces,
    }
    data_js = "const DATA = " + esc(json.dumps(blob, sort_keys=True, separators=(",", ":"))) + ";"

    html = TEMPLATE.replace("/*__DATA__*/", data_js)
    DOCS.mkdir(exist_ok=True)
    (DOCS / "index.html").write_text(html)
    print(f"wrote docs/index.html ({len(html.encode())} bytes, {len(runs)} runs embedded)")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SelfForge Kernel-Evolution Studio</title>
<style>
  :root {
    --paper: #faf8f4; --ink: #1a1815; --mut: #6b655c; --line: #d9d4ca;
    --accent: #9a3b26; --ok: #2e6b46; --bad: #9a3b26; --chip: #efece5;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--paper); color: var(--ink);
         font: 16px/1.55 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
  .serif { font-family: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif; }
  header.nameplate { text-align: center; padding: 56px 20px 28px; border-bottom: 3px double var(--ink); }
  header.nameplate .kicker { font-size: 12px; letter-spacing: .28em; text-transform: uppercase; color: var(--mut); }
  header.nameplate h1 { font-size: clamp(34px, 5vw, 56px); margin: 10px 0 6px; font-weight: 700; letter-spacing: -.01em; }
  header.nameplate .sub { color: var(--mut); max-width: 720px; margin: 0 auto; font-size: 15px; }
  nav { position: sticky; top: 0; background: var(--paper); border-bottom: 1px solid var(--line);
        display: flex; gap: 4px; justify-content: center; flex-wrap: wrap; padding: 10px; z-index: 5; }
  nav a { color: var(--ink); text-decoration: none; font-size: 13px; letter-spacing: .08em;
          text-transform: uppercase; padding: 6px 12px; border: 1px solid transparent; }
  nav a:hover { border-color: var(--ink); }
  main { max-width: 1080px; margin: 0 auto; padding: 32px 20px 80px; }
  section { margin: 56px 0; }
  h2 { font-size: 28px; border-bottom: 1px solid var(--ink); padding-bottom: 8px; margin-bottom: 6px; }
  h2 .no { color: var(--accent); font-size: 18px; vertical-align: super; margin-right: 8px; }
  .lede { color: var(--mut); max-width: 760px; }
  .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
           border-top: 1px solid var(--line); border-left: 1px solid var(--line); margin: 20px 0; }
  .stat { padding: 14px 16px; border-right: 1px solid var(--line); border-bottom: 1px solid var(--line); }
  .stat .n { font-family: Georgia, serif; font-size: 26px; font-weight: 700; }
  .stat .l { font-size: 12px; letter-spacing: .1em; text-transform: uppercase; color: var(--mut); }
  table { border-collapse: collapse; width: 100%; font-size: 14px; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }
  th { font-size: 11px; letter-spacing: .12em; text-transform: uppercase; color: var(--mut);
       border-bottom: 1px solid var(--ink); }
  .badge { display: inline-block; font-size: 11px; letter-spacing: .06em; padding: 2px 8px;
           border: 1px solid var(--line); border-radius: 999px; background: var(--chip); white-space: nowrap; }
  .badge.pass { color: var(--ok); border-color: var(--ok); }
  .badge.fail { color: var(--bad); border-color: var(--bad); }
  .badge.full { background: var(--ok); color: #fff; border-color: var(--ok); }
  .badge.rag { background: #b07d2b; color: #fff; border-color: #b07d2b; }
  .badge.miss { background: var(--bad); color: #fff; border-color: var(--bad); }
  .cycle { border: 1px solid var(--line); border-left: 4px solid var(--ink); padding: 12px 16px; margin: 10px 0; background: #fff; }
  .cycle .ttl { font-family: Georgia, serif; font-size: 16px; }
  .cycle .det { color: var(--mut); font-size: 13px; margin-top: 4px; }
  .cycle .ev { font-size: 12px; color: var(--mut); margin-top: 6px; font-family: ui-monospace, Menlo, Consolas, monospace; }
  .controls { display: flex; gap: 10px; flex-wrap: wrap; margin: 16px 0; align-items: center; }
  .controls select, .controls input { font: inherit; padding: 7px 10px; border: 1px solid var(--ink); background: #fff; }
  .controls input { flex: 1; min-width: 200px; }
  .run { cursor: pointer; }
  .run:hover td { background: var(--chip); }
  pre { background: #211d19; color: #e8e2d8; padding: 16px; overflow: auto; font-size: 12.5px;
        line-height: 1.5; border-radius: 2px; }
  .detail { border: 1px solid var(--line); background: #fff; padding: 16px; margin: 12px 0; }
  .detail h3 { margin: 0 0 8px; font-family: Georgia, serif; }
  .tabs { display: flex; gap: 6px; flex-wrap: wrap; margin: 14px 0; }
  .tabs button { font: inherit; font-size: 13px; padding: 7px 14px; border: 1px solid var(--ink);
                 background: var(--paper); cursor: pointer; }
  .tabs button.on { background: var(--ink); color: var(--paper); }
  .mut-card { border: 1px solid var(--line); background: #fff; margin: 12px 0; }
  .mut-card .hd { padding: 10px 16px; border-bottom: 1px solid var(--line); display: flex;
                  gap: 10px; align-items: center; flex-wrap: wrap; }
  .mut-card .hd b { font-family: Georgia, serif; }
  .mut-card pre { margin: 0; border-radius: 0; }
  .fix { padding: 10px 16px; border-top: 1px solid var(--line); font-size: 13.5px; color: var(--mut); }
  .famtable td.num { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 12.5px; }
  footer { border-top: 3px double var(--ink); padding: 24px 20px 60px; text-align: center;
           color: var(--mut); font-size: 13px; }
  .small { font-size: 12.5px; color: var(--mut); }
  a { color: var(--accent); }
</style>
</head>
<body>
<header class="nameplate">
  <div class="kicker">SubQ Contextmaxxing &middot; selfforge-postmortem</div>
  <h1 class="serif">SelfForge Kernel-Evolution Studio</h1>
  <p class="sub">960 measured kernel runs across four SelfForge generations, packed into one
  ~122K-token lineage context and read by subq-savant-1.4. Explore every run, the 30
  cross-generation dead-end cycles, and the head-to-head against small-context + 5-neighbor RAG.</p>
  <p class="sub">Built with SubQ Savant for the Contextmaxxing Competition.
  <a href="https://github.com/joshuaswarren/selfforge-postmortem">Source and README on GitHub</a>.</p>
</header>
<nav>
  <a href="#board">Dead-end cycles</a>
  <a href="#explorer">Run explorer</a>
  <a href="#lineage">Family lineage</a>
  <a href="#headtohead">Head-to-head</a>
  <a href="#ladder">Context ladder</a>
  <a href="#trace">Savant trace</a>
  <a href="#hw">Hardware</a>
  <a href="#repro">Reproduce</a>
  <a href="https://github.com/joshuaswarren/selfforge-postmortem">GitHub</a>
</nav>
<main>
<section id="top">
  <div class="stats" id="stats"></div>
  <p class="lede">Honesty note: detection is scored against a deterministic ground truth computed
  from <code>data/</code> with no model (<code>scripts/detect_cycles.py</code>). Mutation "validity"
  on the static screen means Python-AST-parseable + free of banned-delegation patterns + novel vs
  all 960 lineage sources. <b>Hardware verification now exists:</b> every synthesized mutation was
  compiled and run on a real NVIDIA GPU (see section 07) — measured compile-pass, numerical
  correctness vs independent references, and CUDA-event timings.</p>
</section>

<section id="board">
  <h2 class="serif"><span class="no">01</span>Cross-generation dead-end cycles</h2>
  <p class="lede">30 cycles computed deterministically from the four generations. Badges show who
  caught them: <span class="badge full">FULL-LINEAGE SAVANT</span>
  <span class="badge rag">RAG-5-NEIGHBOR</span> <span class="badge miss">MISSED</span></p>
  <div id="cycles"></div>
</section>

<section id="explorer">
  <h2 class="serif"><span class="no">02</span>Run explorer &mdash; all 960 runs</h2>
  <div class="controls">
    <select id="fGen"><option value="">all generations</option></select>
    <select id="fFam"><option value="">all families</option></select>
    <select id="fVerd"><option value="">all outcomes</option><option>pass</option><option>fail</option><option>none</option></select>
    <input id="fQ" placeholder="search task / family / reason / source&hellip;">
  </div>
  <div class="small" id="runCount"></div>
  <table id="runTable">
    <thead><tr><th>run</th><th>gen</th><th>task</th><th>family</th><th>outcome</th><th>diagnostic</th></tr></thead>
    <tbody></tbody>
  </table>
  <div id="runDetail"></div>
</section>

<section id="lineage">
  <h2 class="serif"><span class="no">03</span>Family lineage across generations</h2>
  <p class="lede">Passing runs per generation (of 16) per op family &mdash; the oscillation
  (<b>dequantize_g64</b>: 5&rarr;16&rarr;5&rarr;15) and the dead families are visible at a glance.
  Click a row to filter the explorer.</p>
  <table class="famtable" id="famTable">
    <thead><tr><th>family</th><th>g32</th><th>g33</th><th>g331</th><th>g34</th></tr></thead>
    <tbody></tbody>
  </table>
</section>

<section id="headtohead">
  <h2 class="serif"><span class="no">04</span>Head-to-head: full-lineage vs RAG</h2>
  <p class="lede">Cycle detection scored against ground truth (overall, and on the 25 cycles in the
  five probe families the RAG arm can even see). Mutation yield = proposed kernels that are
  AST-valid, rule-clean, and novel.</p>
  <div id="h2h"></div>
  <h3 class="serif">Synthesized next-generation mutations</h3>
  <div class="tabs" id="mutTabs"></div>
  <div id="mutBody"></div>
</section>

<section id="ladder">
  <h2 class="serif"><span class="no">05</span>Context-size ladder</h2>
  <p class="lede">The same cycle question, asked over a window that holds 12.5%, 25% or 50% of the
  960 runs, chosen at random or by BM25 rank for the question, against the full lineage and the
  5-neighbor retrieval window. F1 is over the 30 ground-truth cycles.</p>
  <div id="ladderBars"></div>
  <div id="ladderTable"></div>
  <p class="small" id="ladderNote"></p>
  <h3 class="serif" style="margin-top:28px">Which cycles each window caught</h3>
  <p class="small">Every arm's verbatim response is re-scored against the same 30 ground-truth cycles
  (<code>results/cycle_matrix.json</code>). Green = the cycle was caught; click a row for its
  deterministic detail; grey = missed. Column header shows false positives the arm invented.</p>
  <div id="cycleMatrix" style="overflow-x:auto"></div>
</section>

<section id="trace">
  <h2 class="serif"><span class="no">06</span>Live Savant synthesis trace</h2>
  <p class="lede">Verbatim model responses (usage logged in <code>results/synthesis_*.json</code>;
  prompt sha256 recorded per arm). Replay what the model actually said.</p>
  <div class="tabs" id="traceTabs"></div>
  <pre id="traceBody"></pre>
</section>

<section id="hw">
  <h2 class="serif"><span class="no">07</span>Hardware verification on a real NVIDIA GPU</h2>
  <p class="lede">All 10 synthesized mutations (5 full-lineage + 5 RAG) compiled and executed on real
  hardware, once per GPU. Receipts: <code>results/hardware_verification*.json</code> (regenerate with
  <code>scripts/hardware_verify.py</code> on any CUDA host).</p>
  <div id="hwBody"></div>
</section>

<section id="repro">
  <h2 class="serif"><span class="no">08</span>Reproduce</h2>
  <pre>python3 scripts/detect_cycles.py      # ground-truth cycles -> results/cycles.json
python3 scripts/pack_synthesis.py       # 960-run lineage pack + 4 arms
python3 scripts/run_synthesis.py        # live calls (key in ~/.config/subq/env, never committed)
python3 scripts/score_synthesis.py      # head-to-head -> results/synthesis.json
python3 scripts/hardware_verify.py      # GPU compile+correctness+timing receipt (needs CUDA)
python3 scripts/build_studio.py         # this page, byte-reproducible</pre>
  <p class="small">Live Savant spend: <span id="spend"></span></p>
  <p class="small">Media: <a href="https://joshuaswarren.github.io/selfforge-postmortem/media/demo.mp4">demo.mp4</a> (36 s screen capture of this page);
  <a href="https://joshuaswarren.github.io/selfforge-postmortem/chart-arms.svg">per-run accuracy under both rubrics</a>;
  <a href="https://joshuaswarren.github.io/selfforge-postmortem/chart-calibration.svg">predicted totals vs the two truths</a>;
  <a href="https://joshuaswarren.github.io/selfforge-postmortem/media/studio-top.png">studio screenshots</a> (top, cycles, ladder, head-to-head, hardware).</p>
</section>
</main>
<footer class="serif">selfforge-postmortem &middot; every number on this page is computed from
shipped data or logged verbatim from the API &middot; no keys, no secrets.</footer>
<script>
/*__DATA__*/
</script>
<script>
(function () {
  const $ = (s) => document.querySelector(s);
  const esc = (s) => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
  const GENS = ['g32','g33','g331','g34'];
  const syn = DATA.synthesis;
  const fd = syn.detection.full_detect, rd = syn.detection.rag_detect;
  const fs = syn.synthesis.full_synth, rs = syn.synthesis.rag_synth;

  // ---- stats strip
  const fO = fd.overall, rO = rd.overall;
  $('#stats').innerHTML = [
    [DATA.runs.length, 'measured runs'],
    [syn.ground_truth_cycles, 'ground-truth cycles'],
    [fO.f1.toFixed(3), 'full-lineage F1'],
    [rO.f1.toFixed(3), 'RAG F1'],
    [fs.valid + '/' + fs.proposed, 'full mutations valid'],
    [rs.valid + '/' + rs.proposed, 'rag mutations valid'],
    [syn.spend.total_tokens.toLocaleString(), 'tokens in live calls'],
  ].map(([n, l]) => `<div class="stat"><div class="n serif">${n}</div><div class="l">${l}</div></div>`).join('');
  $('#spend').textContent = syn.spend.live_calls + ' calls, ' + syn.spend.total_tokens.toLocaleString() +
    ' tokens (' + syn.spend.input_tokens.toLocaleString() + ' in, ' + syn.spend.cached_tokens.toLocaleString() +
    ' of them cached; ' + syn.spend.output_tokens.toLocaleString() + ' out) = $' + syn.spend.usd_at_list_price +
    ' at list price ($0.10 / $0.01 cached / $0.50 per 1M tokens)';

  // ---- cycle board
  const fullCaught = new Set(fd.matches.filter(m => m.truth).map(m => m.truth));
  const ragCaught = new Set(rd.matches.filter(m => m.truth).map(m => m.truth));
  $('#cycles').innerHTML = DATA.cycles.map(c => {
    const badges = [];
    if (fullCaught.has(c.id)) badges.push('<span class="badge full">full-lineage</span>');
    if (ragCaught.has(c.id)) badges.push('<span class="badge rag">rag</span>');
    if (!fullCaught.has(c.id) && !ragCaught.has(c.id)) badges.push('<span class="badge miss">missed by both</span>');
    const ev = c.evidence.passes_per_gen
      ? 'passes/gen: ' + GENS.map(g => g + '=' + c.evidence.passes_per_gen[g]).join(' ')
      : (c.evidence.runs_per_gen ? 'fail runs/gen: ' + JSON.stringify(c.evidence.runs_per_gen) : '');
    return `<div class="cycle"><div class="ttl">${badges.join(' ')} <b>${esc(c.type)}</b> &middot; ${esc(c.id)}</div>
      <div class="det">${esc(c.detail)}</div><div class="ev">${esc(ev)}</div></div>`;
  }).join('');

  // ---- run explorer
  const gens = [...new Set(DATA.runs.map(r => r.g))];
  const fams = [...new Set(DATA.runs.map(r => r.f))].sort();
  gens.forEach(g => $('#fGen').insertAdjacentHTML('beforeend', `<option>${g}</option>`));
  fams.forEach(f => $('#fFam').insertAdjacentHTML('beforeend', `<option>${f}</option>`));
  const tbody = $('#runTable tbody');
  function renderRuns() {
    const g = $('#fGen').value, f = $('#fFam').value, v = $('#fVerd').value, q = $('#fQ').value.toLowerCase();
    const rows = DATA.runs.filter(r =>
      (!g || r.g === g) && (!f || r.f === f) && (!v || r.v === v) &&
      (!q || (r.k + r.t + r.f + r.r + r.src).toLowerCase().includes(q)));
    $('#runCount').textContent = rows.length + ' / ' + DATA.runs.length + ' runs';
    tbody.innerHTML = rows.slice(0, 400).map(r =>
      `<tr class="run" data-k="${r.k}"><td>${r.k}</td><td>${r.g}</td><td>${r.t}</td><td>${r.f}</td>
       <td><span class="badge ${r.v === 'pass' ? 'pass' : 'fail'}">${r.v}</span></td>
       <td class="small">${esc((r.r || 'ran clean').slice(0, 90))}${r.s ? ' · ' + r.s + 'x' : ''}</td></tr>`).join('')
      + (rows.length > 400 ? `<tr><td colspan="6" class="small">… ${rows.length - 400} more, refine filters</td></tr>` : '');
  }
  ['fGen', 'fFam', 'fVerd'].forEach(id => $('#' + id).addEventListener('change', renderRuns));
  $('#fQ').addEventListener('input', renderRuns);
  tbody.addEventListener('click', (e) => {
    const tr = e.target.closest('tr.run'); if (!tr) return;
    const r = DATA.runs.find(x => x.k === tr.dataset.k); if (!r) return;
    $('#runDetail').innerHTML = `<div class="detail"><h3>${r.k} · ${r.t} · ${r.f} ·
      <span class="badge ${r.v === 'pass' ? 'pass' : 'fail'}">${r.v}</span></h3>
      <div class="small">diagnostic: ${esc(r.r || 'ran clean')}${r.s ? ' · measured speedup ' + r.s + 'x' : ''}</div>
      <pre>${esc(r.src || '(no source emitted)')}</pre>
      <div class="small">lineage: ${esc(JSON.stringify(DATA.lineage[r.t]?.passes_per_gen || []))}</div></div>`;
    $('#runDetail').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  });
  renderRuns();

  // ---- family lineage table
  $('#famTable tbody').innerHTML = Object.entries(DATA.famPass).sort().map(([f, p]) =>
    `<tr class="run" data-f="${f}"><td><b>${f}</b></td>${GENS.map(g =>
      `<td class="num">${p[g]}/16</td>`).join('')}</tr>`).join('');
  $('#famTable tbody').addEventListener('click', (e) => {
    const tr = e.target.closest('tr.run'); if (!tr) return;
    $('#fFam').value = tr.dataset.f; renderRuns();
    $('#explorer').scrollIntoView({ behavior: 'smooth' });
  });

  // ---- head-to-head
  const row = (label, a, b) => `<tr><td>${label}</td><td>${a}</td><td>${b}</td></tr>`;
  $('#h2h').innerHTML = `<table><thead><tr><th>metric</th><th>full-lineage savant (122K ctx)</th><th>small-context + 5-neighbor RAG (5K ctx)</th></tr></thead><tbody>
    ${row('cycles reported', fd.reported_count, rd.reported_count)}
    ${row('precision (overall)', fO.precision.toFixed(3), rO.precision.toFixed(3))}
    ${row('recall (overall)', fO.recall.toFixed(3), rO.recall.toFixed(3))}
    ${row('F1 (overall)', fO.f1.toFixed(3), rO.f1.toFixed(3))}
    ${row('F1 on RAG-reachable 25', fd.probe_reachable.f1.toFixed(3), rd.probe_reachable.f1.toFixed(3))}
    ${row('mutations valid/novel', fs.valid + '/' + fs.proposed, rs.valid + '/' + rs.proposed)}
    ${row('ast-valid rate', fs.ast_valid_rate.toFixed(3), rs.ast_valid_rate.toFixed(3))}
  </tbody></table>
  <p class="small">The one miss for full-lineage: the recurring gemm shape-mismatch class (fn=1).
  RAG's 1 false positive: it called rope task opt-037 a dead lineage; it actually flaps (passes in g33/g331).</p>`;

  // ---- context-size ladder
  (function () {
    const L = DATA.ladder;
    if (!L) { $('#ladderBars').textContent = 'The ladder has not been run.'; return; }
    const label = (r) => ({full: 'full lineage', rag5: '5-neighbor retrieval'}[r.policy] ||
      (r.policy === 'random_s2' ? 'random (seed 2)' : r.policy) + ' ' + (r.fraction * 100) + '%');
    const colour = {random: '#9a3b26', random_s2: '#7c2d1e', bm25: '#b07d2b', full: '#2e6b46', rag5: '#6b655c', g32: '#5b7f95', g34: '#8a5a2b', pair_outer: '#3d5a80', pair_inner: '#98c1d9'};
    $('#ladderBars').innerHTML = L.rows.map(r => `<div style="display:flex;align-items:center;gap:10px;margin:6px 0">
      <div style="width:210px;font-size:14px">${esc(label(r))}</div>
      <div style="flex:1;background:var(--chip);height:20px"><div style="width:${(r.f1 * 100).toFixed(1)}%;height:20px;background:${colour[r.policy]}"></div></div>
      <div style="width:150px;font-size:13px;color:var(--mut)">F1 ${r.f1.toFixed(3)} &middot; ${(r.input_tokens / 1000).toFixed(1)}K tokens</div></div>`).join('');
    $('#ladderTable').innerHTML = `<table><thead><tr><th>arm</th><th>input tokens</th><th>cycles reported</th><th>precision</th><th>recall</th><th>F1</th></tr></thead><tbody>` +
      L.rows.map(r => `<tr><td>${esc(label(r))}</td><td class="num">${r.input_tokens.toLocaleString()}</td><td class="num">${r.reported}</td><td class="num">${r.precision.toFixed(3)}</td><td class="num">${r.recall.toFixed(3)}</td><td class="num">${r.f1.toFixed(3)}</td></tr>`).join('') + '</tbody></table>';
    $('#ladderNote').textContent = 'One call per arm, one model; the random windows run at two seeds: read the shape of the curve, not the third decimal. The bm25 windows are chosen by similarity to the question; the query words are in packed/prompts_ladder.json.';
    const M = DATA.ladderMatrix;
    if (M) {
      const det = {}; DATA.cycles.forEach(c => det[c.id] = c);
      const arms = Object.keys(M.arms).sort((a, b) => (M.arms[a].input_tokens || 0) - (M.arms[b].input_tokens || 0));
      const cell = (on) => on ? '<span style="color:#2e6b46;font-weight:700">&#10003;</span>' : '<span style="color:#c9c2b6">&middot;</span>';
      let h = '<table style="border-collapse:collapse;font-size:12px"><thead><tr><th style="text-align:left;padding:3px 8px 3px 0">cycle</th>' +
        arms.map(a => { const m = M.arms[a]; const lbl = label({policy: m.policy, fraction: m.fraction});
          return `<th style="padding:3px 6px;text-align:center;font-weight:600" title="${esc(lbl)} — ${m.fp} false positive(s)">${esc(lbl).replace(/ /g, '<br>')}<br><span style="font-weight:400;color:var(--mut)">${m.fp}fp</span></th>`; }).join('') + '</tr></thead><tbody>';
      M.cycles.forEach(cid => {
        const c = det[cid] || {};
        h += `<tr class="cycRow" data-cid="${esc(cid)}" style="cursor:pointer"><td style="padding:3px 8px 3px 0;white-space:nowrap" title="${esc(c.detail || '')}">${esc(cid.length > 44 ? cid.slice(0, 42) + '…' : cid)}</td>` +
          arms.map(a => `<td style="text-align:center;padding:3px 6px">${cell(M.arms[a].caught.includes(cid))}</td>`).join('') + '</tr>';
      });
      h += '</tbody></table><div id="cycleDetail" class="small" style="margin-top:8px;min-height:1.2em"></div>';
      $('#cycleMatrix').innerHTML = h;
      document.querySelectorAll('#cycleMatrix .cycRow').forEach(tr => tr.addEventListener('click', () => {
        const c = det[tr.dataset.cid] || {};
        $('#cycleDetail').textContent = tr.dataset.cid + ' — ' + (c.detail || '');
      }));
    }
  })();

  // ---- mutations
  const mutTabs = $('#mutTabs'), mutBody = $('#mutBody');
  const arms = [['full_synth', 'full-lineage mutations'], ['rag_synth', 'rag mutations']];
  function renderMuts(arm) {
    const s = syn.synthesis[arm];
    mutBody.innerHTML = s.mutations.map(m => `<div class="mut-card">
      <div class="hd"><b>${esc(m.family)}</b>
        <span class="badge ${m.valid ? 'pass' : 'fail'}">${m.valid ? 'valid+novel' : 'invalid'}</span>
        <span class="badge ${m.ast_valid ? 'pass' : 'fail'}">ast ${m.ast_valid ? 'ok' : 'FAIL'}</span>
        ${m.banned_hits.length || m.bare_at ? `<span class="badge fail">banned: ${esc(m.banned_hits.join(',') + (m.bare_at ? ' @' : ''))}</span>` : ''}
      </div><pre>${esc(m.code)}</pre>
      ${m.fix ? `<div class="fix"><b>curriculum fix:</b> ${esc(m.fix)}</div>` : ''}</div>`).join('');
  }
  arms.forEach(([arm, label], i) => {
    const b = document.createElement('button'); b.textContent = label;
    b.addEventListener('click', () => {
      mutTabs.querySelectorAll('button').forEach(x => x.classList.remove('on')); b.classList.add('on');
      renderMuts(arm);
    });
    mutTabs.appendChild(b);
    if (i === 0) { b.classList.add('on'); renderMuts(arm); }
  });

  // ---- hardware verification (real GPU), one block per receipt
  (function () {
    const body = $('#hwBody');
    if (!DATA.hws.length) {
      body.innerHTML = '<p class="small">No results/hardware_verification*.json present: hardware pass not run.</p>';
      return;
    }
    body.innerHTML = DATA.hws.map((hw) => {
      const d = hw.device || {};
      const s = hw.summary || {};
      const cap = (d.capability || []).join('');
      const probe = s.nvcc_arch_probe_pass !== undefined ? s.nvcc_arch_probe_pass : s.nvcc_sm120_probe_pass;
      const rows = [];
      for (const [arm, a] of Object.entries(hw.arms)) {
        for (const m of a.mutations) {
          const eg = m.eager || {}, cp = m.compiled || {}, tm = m.timing || {};
          rows.push(`<tr><td>${arm === 'full_synth' ? 'full-lineage' : 'RAG'}</td><td><b>${esc(m.family)}</b></td>
            <td><span class="badge ${eg.correct ? 'pass' : 'fail'}">${eg.correct ? 'correct' : 'MISMATCH'}</span></td>
            <td class="small">${eg.max_abs_err === null || eg.max_abs_err === undefined ? (eg.error || '—') : 'max|Δ|=' + Number(eg.max_abs_err).toExponential(2)}</td>
            <td><span class="badge ${cp.compile_ok ? 'pass' : 'fail'}">${cp.compile_ok ? 'triton compile ok' : 'COMPILE FAIL'}</span></td>
            <td class="num">${tm.mutation_ms_median !== undefined ? tm.mutation_ms_median.toFixed(3) : '—'}</td>
            <td class="num">${tm.reference_ms_median !== undefined ? tm.reference_ms_median.toFixed(3) : '—'}</td>
            <td class="num">${tm.speedup_vs_reference !== undefined && tm.speedup_vs_reference !== null ? tm.speedup_vs_reference.toFixed(3) + 'x' : '—'}</td></tr>`);
        }
      }
      const famSp = s.speedup_vs_reference_by_family
        ? Object.entries(s.speedup_vs_reference_by_family).map(([f, v]) => f + ' ' + v.toFixed(2) + 'x').join(', ')
        : 'n/a';
      const c = hw.gpu_contention;
      const busy = c ? ` · GPU busy while this ran: mean ${c.mean_util_pct}%, max ${c.max_util_pct}% (${c.samples} samples), ${c.other_compute_processes_at_start} other compute processes at the start; timings may be contended` : '';
      return `<h3 class="serif">${esc(d.name || 'n/a')} (sm_${esc(cap) || '?'})</h3>
        <p class="small">measured ${esc(hw.measured_at_utc)} · torch ${esc(hw.torch_version)} · CUDA runtime ${esc(d.cuda_runtime || '?')} ·
        NVIDIA driver ${esc(d.driver_version || '?')} · ${esc(d.total_mem_mb || '?')} MiB · nvcc probe sm_${esc(cap)}
        ${probe === true ? 'PASS' : probe === false ? 'FAIL' : 'n/a'}${busy}</p>
        <table><thead><tr><th>arm</th><th>family</th><th>eager vs ref</th><th>max abs err</th>
        <th>torch.compile (Inductor/Triton)</th><th>mut ms (median)</th><th>ref ms (median)</th><th>speedup</th></tr></thead>
        <tbody>${rows.join('')}</tbody></table>
        <p class="small">summary: ${s.mutations_total} mutations · eager correct ${s.eager_correct}/${s.mutations_total} ·
        torch.compile pass ${s.compiled_ok}/${s.mutations_total} (correct ${s.compiled_correct}/${s.mutations_total}) ·
        speedup vs reference by family (references mix loop-style and fused-PyTorch baselines, so no cross-family median):
        ${esc(famSp)}. ${esc(s.execution_note || '')}</p>`;
    }).join('');
  })();

  // ---- trace replay
  const traceTabs = $('#traceTabs'), traceBody = $('#traceBody');
  const tArms = [['full_detect', 'full · detect'], ['full_synth', 'full · synthesize'],
                 ['rag_detect', 'rag · detect'], ['rag_synth', 'rag · synthesize']];
  tArms.forEach(([arm, label], i) => {
    const b = document.createElement('button'); b.textContent = label;
    b.addEventListener('click', () => {
      traceTabs.querySelectorAll('button').forEach(x => x.classList.remove('on')); b.classList.add('on');
      const t = DATA.traces[arm];
      traceBody.textContent = t.response + '\n\n-- usage: ' + JSON.stringify(t.usage) +
        ' · kind: ' + t.kind + ' · prompt_sha256: ' + t.prompt_sha256;
    });
    traceTabs.appendChild(b);
    if (i === 0) { b.classList.add('on'); traceBody.textContent = DATA.traces.full_detect.response +
      '\n\n-- usage: ' + JSON.stringify(DATA.traces.full_detect.usage); }
  });
})();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
