#!/usr/bin/env python3
"""Hardware verification of the synthesized mutations on a real NVIDIA GPU.

Takes the 5 full-lineage (Savant) + 5 RAG-synthesized mutations from
results/synthesis.json and, for EVERY ONE:

  1. runs it eager on CUDA and checks numerical correctness vs an
     independent reference implementation (max abs error + allclose),
  2. compiles it with torch.compile (Inductor -> Triton kernels on CUDA)
     and records the exact compile pass/fail, re-checks correctness,
  3. measures runtime in ms with CUDA events (median of N iters) for both
     the mutation and the reference, reporting speedup = ref_ms / mut_ms.

Also proves the nvcc toolchain itself by compiling and running a trivial
CUDA kernel for the GPU's exact arch (sm_120 on an RTX 5060 Ti, sm_121 on a GB10), and records how
busy the GPU was while it ran (`gpu_contention`).

Everything measured is written verbatim to a receipt JSON. Nothing is
fabricated: any failure is recorded as a failure.

Usage:
  python3 scripts/hardware_verify.py --synthesis results/synthesis.json \
      --out results/hardware_verification.json
"""
import argparse
import json
import math
import os
import pathlib
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------- references
def ref_causal_attn(q, k, v):
    # independent reference: PyTorch SDPA with causal mask, scale 1/sqrt(D)
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def ref_rope_impl(q, t):
    """Independent reference: half-split RoPE applied as an explicit per-position
    [D, D] rotation-matrix matmul (different code path than the mutation's
    empty_like + slice writes)."""
    T = q.shape[-2]
    half = q.shape[-1] // 2
    ang = t[:T, :half]                                    # [T, half]
    cos = torch.cos(ang)
    sin = torch.sin(ang)
    R = torch.zeros(T, q.shape[-1], q.shape[-1], device=q.device, dtype=q.dtype)
    i = torch.arange(half, device=q.device)
    R[:, i, i] = cos
    R[:, i, i + half] = -sin
    R[:, i + half, i] = sin
    R[:, i + half, i + half] = cos
    return torch.einsum("bsr,sdr->bsd", q, R)


def ref_quantize_g64(x):
    # independent reference: explicit python loop over groups
    lead = x.shape[:-1]
    n = x.shape[-1]
    g = n // 64
    out = torch.empty(*lead, g, 64, device=x.device, dtype=torch.float32)
    xf = x.reshape(*lead, g, 64).float()
    for gi in range(g):
        blk = xf[..., gi, :]
        amax = blk.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(amax > 0, amax / 7.0, torch.ones_like(amax))
        out[..., gi, :] = torch.clamp(torch.round(blk / scale), -8.0, 7.0)
    return out


def ref_dequantize_g64(q, s):
    rows, cols = q.shape
    g = cols // 64
    qg = q.reshape(rows, g, 64).float()
    sg = s.reshape(rows, g, 1).float()
    return (qg * sg).reshape(rows, cols)


def ref_layernorm(x, w, b):
    return F.layer_norm(x, x.shape[-1:], w, b, 1e-5)


REFERENCES = {
    "causal_attn": ref_causal_attn,
    "rope": ref_rope_impl,
    "quantize_g64": ref_quantize_g64,
    "dequantize_g64": ref_dequantize_g64,
    "layernorm": ref_layernorm,
}


def make_inputs(family, device, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    def r(*shape):
        return torch.randn(*shape, generator=g).to(device)
    if family == "causal_attn":
        return (r(4, 128, 64), r(4, 128, 64), r(4, 128, 64))
    if family == "rope":
        return (r(2, 128, 64), r(256, 32))  # q [B,S,D], t table [T>=S, H>=D/2]
    if family == "quantize_g64":
        return (r(8, 256),)
    if family == "dequantize_g64":
        q = torch.randint(-8, 8, (8, 256), generator=g).float().to(device)
        s = torch.rand(8, 4, 1, generator=g).to(device) + 0.5
        return (q, s)
    if family == "layernorm":
        return (r(16, 512), r(512), r(512))
    raise ValueError(family)


def bench(fn, args, iters=50, warmup=10):
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn(*args)
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    return statistics.median(times)


def compare(out, ref):
    out = out.float()
    ref = ref.float()
    if out.shape != ref.shape:
        return {"correct": False, "reason": f"shape {tuple(out.shape)} vs ref {tuple(ref.shape)}",
                "max_abs_err": None}
    diff = (out - ref).abs()
    max_abs = diff.max().item()
    correct = bool(torch.allclose(out, ref, rtol=1e-4, atol=1e-5))
    return {"correct": correct, "max_abs_err": max_abs}


def nvidia_driver_version():
    """Real NVIDIA driver version via nvidia-smi (distinct from the CUDA runtime)."""
    try:
        p = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=60)
        if p.returncode == 0 and p.stdout.strip():
            return p.stdout.strip().splitlines()[0]
    except Exception:
        pass
    return None


class UtilSampler(threading.Thread):
    """Samples GPU utilization while the run is going. Timings from a GPU that other jobs are using
    are contended; the receipt says how contended instead of leaving the reader to guess."""

    def __init__(self, every_s=0.5):
        super().__init__(daemon=True)
        self.every_s = every_s
        self.samples = []
        self.stop = threading.Event()

    @staticmethod
    def query(field):
        try:
            p = subprocess.run(["nvidia-smi", f"--query-{field[0]}={field[1]}", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=20)
            return p.stdout.strip().splitlines() if p.returncode == 0 else []
        except Exception:
            return []

    def run(self):
        while not self.stop.is_set():
            rows = self.query(("gpu", "utilization.gpu"))
            if rows and rows[0].strip().isdigit():
                self.samples.append(int(rows[0]))
            self.stop.wait(self.every_s)

    def report(self, others_at_start):
        n = len(self.samples)
        return {
            "sampled_every_s": self.every_s,
            "samples": n,
            "mean_util_pct": round(sum(self.samples) / n, 1) if n else None,
            "max_util_pct": max(self.samples) if n else None,
            "other_compute_processes_at_start": others_at_start,
            "note": "Utilization of the whole GPU while this script ran, including this script's own "
                    "kernels. Other compute processes at the start were not started by this script.",
        }


def nvcc_receipt():
    """Prove the nvcc toolchain: compile + run a trivial kernel for the GPU's arch.

    The receipt records only neutral command strings ("nvcc ..."), never the
    local absolute install path or temp paths of the machine that ran it."""
    rec = {"nvcc_cmd": "nvcc", "nvcc_version": None, "arch_probe": None}
    nvcc = os.environ.get("NVCC") or shutil.which("nvcc")
    if nvcc is None:
        rec["error"] = "nvcc not found on PATH (set NVCC or add it to PATH)"
        return rec
    v = subprocess.run([nvcc, "--version"], capture_output=True, text=True)
    rec["nvcc_version"] = v.stdout.strip().splitlines()[-2:] if v.stdout else v.stderr
    cap = torch.cuda.get_device_capability(0)
    arch = f"compute_{cap[0]}{cap[1]},sm_{cap[0]}{cap[1]}"
    tmp = tempfile.mkdtemp(prefix="hw_probe_")
    src = pathlib.Path(tmp) / "hw_probe.cu"
    src.write_text(
        "#include <cstdio>\n"
        "__global__ void add1(float* x){ x[threadIdx.x] += 1.0f; }\n"
        "int main(){ float h[64]; for(int i=0;i<64;i++) h[i]=i; float* d; "
        "cudaMalloc(&d,64*sizeof(float)); cudaMemcpy(d,h,64*sizeof(float),cudaMemcpyHostToDevice); "
        "add1<<<1,64>>>(d); cudaMemcpy(h,d,64*sizeof(float),cudaMemcpyDeviceToHost); "
        "printf(\"%f %s\\n\", h[63], cudaGetErrorString(cudaGetLastError())); return 0; }\n")
    binp = str(pathlib.Path(tmp) / "hw_probe")
    gencode = f"arch={arch.split(',')[0]},code={arch.split(',')[1]}"
    c = subprocess.run([nvcc, f"-gencode={gencode}", "-o", binp, str(src)],
                       capture_output=True, text=True)
    rec["arch_probe"] = {
        "arch": arch,
        "compile_cmd": f"nvcc -gencode={gencode} -o hw_probe hw_probe.cu",
        "compile_rc": c.returncode,
        "compile_stderr_tail": c.stderr.strip().splitlines()[-3:] if c.stderr else [],
    }
    if c.returncode == 0:
        r = subprocess.run([binp], capture_output=True, text=True)
        rec["arch_probe"]["run_rc"] = r.returncode
        rec["arch_probe"]["run_stdout"] = r.stdout.strip()
        rec["arch_probe"]["pass"] = (r.returncode == 0 and r.stdout.startswith("64.000000"))
    else:
        rec["arch_probe"]["pass"] = False
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthesis", default="results/synthesis.json")
    ap.add_argument("--out", default="results/hardware_verification.json")
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args()

    syn = json.loads(pathlib.Path(args.synthesis).read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Neutral host label derived from the GPU name (never the machine hostname).
    host_label = (f"{torch.cuda.get_device_name(0)} host"
                  if torch.cuda.is_available() else "local CPU host")
    sampler = UtilSampler()
    others_at_start = len(UtilSampler.query(("compute-apps", "pid"))) if device == "cuda" else None
    if device == "cuda":
        sampler.start()
    receipt = {
        "description": "Hardware verification of all 10 synthesized mutations "
                       "(5 full-lineage Savant + 5 RAG) compiled and run on a real NVIDIA GPU. "
                       "Correctness vs independent reference implementations; runtime via CUDA "
                       "events (median of iters); torch.compile = Inductor/Triton compile pass/fail.",
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": host_label,
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": None if not torch.cuda.is_available() else {
            "name": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "driver_version": nvidia_driver_version(),
            "cuda_runtime": torch.version.cuda,
            "total_mem_mb": torch.cuda.get_device_properties(0).total_memory // 2**20,
        },
        "nvcc": nvcc_receipt() if device == "cuda" else {"error": "no cuda device"},
        "arms": {},
    }

    for arm in ("full_synth", "rag_synth"):
        entry = {"label": "full-lineage savant" if arm == "full_synth" else "small-context RAG",
                 "mutations": []}
        for m in syn["synthesis"][arm]["mutations"]:
            fam = m["family"]
            ns = {"torch": torch}
            rec = {"arm": arm, "family": fam, "ast_valid": m["ast_valid"], "novel": m["novel"]}
            try:
                exec(m["code"], ns)
                fn = ns["forward"]
            except Exception as ex:
                rec["exec_error"] = f"{type(ex).__name__}: {ex}"
                entry["mutations"].append(rec)
                continue
            inputs = make_inputs(fam, device)
            ref_fn = REFERENCES[fam]
            try:
                with torch.no_grad():
                    ref_out = ref_fn(*inputs)
                    # eager run + correctness
                    try:
                        mut_out = fn(*inputs)
                        rec["eager"] = compare(mut_out, ref_out)
                    except Exception as ex:
                        rec["eager"] = {"correct": False,
                                        "error": f"{type(ex).__name__}: {ex}"}
                    # torch.compile (Inductor -> Triton) pass/fail + correctness + timing
                    try:
                        cfn = torch.compile(fn, dynamic=False)
                        with torch.no_grad():
                            cout = cfn(*inputs)  # triggers compile
                        rec["compiled"] = {"compile_ok": True, **compare(cout, ref_out)}
                    except Exception as ex:
                        rec["compiled"] = {"compile_ok": False,
                                           "error": f"{type(ex).__name__}: {str(ex)[:500]}"}
                    # timings (eager both sides)
                    with torch.no_grad():
                        try:
                            mut_ms = bench(fn, inputs, iters=args.iters)
                            ref_ms = bench(ref_fn, inputs, iters=args.iters)
                            rec["timing"] = {"mutation_ms_median": mut_ms,
                                             "reference_ms_median": ref_ms,
                                             "speedup_vs_reference": ref_ms / mut_ms if mut_ms else None,
                                             "iters": args.iters}
                        except Exception as ex:
                            rec["timing"] = {"error": f"{type(ex).__name__}: {ex}"}
                        if rec["compiled"]["compile_ok"]:
                            cfn = torch.compile(fn, dynamic=False)
                            with torch.no_grad():
                                cfn(*inputs)
                                comp_ms = bench(cfn, inputs, iters=args.iters)
                            rec["timing"]["compiled_ms_median"] = comp_ms
                            rec["timing"]["compiled_speedup_vs_reference"] = ref_ms / comp_ms if comp_ms else None
            except Exception as ex:
                rec["error"] = f"{type(ex).__name__}: {ex}"
            entry["mutations"].append(rec)
        receipt["arms"][arm] = entry

    # summary
    allm = [m for a in receipt["arms"].values() for m in a["mutations"]]
    by_fam = {}
    for m in allm:
        sp = m.get("timing", {}).get("speedup_vs_reference")
        if sp is not None:
            by_fam.setdefault(m["family"], []).append(sp)
    receipt["summary"] = {
        "mutations_total": len(allm),
        "eager_correct": sum(1 for m in allm if m.get("eager", {}).get("correct")),
        "compiled_ok": sum(1 for m in allm if m.get("compiled", {}).get("compile_ok")),
        "compiled_correct": sum(1 for m in allm if m.get("compiled", {}).get("correct")),
        "nvcc_arch_probe_pass": receipt["nvcc"].get("arch_probe", {}).get("pass"),
        # Per-family only: references mix loop-style (quantize, rope) and fused
        # PyTorch (SDPA, layer_norm) baselines, so a single median across families
        # would not be comparable.
        "speedup_vs_reference_by_family": {f: statistics.median(v) for f, v in sorted(by_fam.items())},
        "execution_note": "The mutations are plain PyTorch and ran as PyTorch eager kernels and, "
                          "under torch.compile, as Inductor/Triton compiled kernels; the nvcc row "
                          "compiles and runs a trivial add kernel and verifies only that the "
                          "CUDA toolchain for this GPU's arch works.",
    }
    if device == "cuda":
        sampler.stop.set()
        sampler.join(timeout=5)
        receipt["gpu_contention"] = sampler.report(others_at_start)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps(receipt["summary"], indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
