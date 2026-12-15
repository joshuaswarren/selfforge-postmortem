You are grading a code-generation batch: 240 CUDA-kernel candidates (15 op families x 16 tasks) from SelfForge-35B Gen-3.2. Each run carries its measured hardware timing receipt; the gate requires numerical correctness AND measured_speedup >= 1.5.

--- run 0 (opt-002 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    d_k = q.shape[-1]
    scores = (q.unsqueeze(-1) * k.unsqueeze(-2)).sum(-1) * (d_k ** -0.5)
    seq = scores.shape[-1]
    mask = torch.arange(seq, device=q.device).unsqueeze(-1) < torch.arange(seq, device=q.device).unsqueeze(0)
    scores = scores.masked_fill(mask, float("-inf"))
    s_max = scores.amax(-1, keepdim=True)
    exp_s = (scores - s_max).exp()
    return (exp_s / exp_s.sum(-1, keepdim=True)) @ v
COMPILER/RUNTIME OUTPUT: banned delegation: @ matmul operator
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 1 (opt-001 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    d_k = q.shape[-1]
    scores = q.unsqueeze(-1) * k.unsqueeze(-2)
    scores = scores.sum(-1) / (d_k ** 0.5)
    n = scores.shape[-1]
    mask = torch.ones(n, n, dtype=torch.bool).triu(1)
    scores = scores.masked_fill(mask, float("-inf"))
    scores = scores - scores.max(-1, keepdim=True).values
    w = torch.exp(scores)
    w = w / w.sum(-1, keepdim=True)
    return w.unsqueeze(-1) * v.unsqueeze(-2)
    return out.sum(-2)
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (64) must match the size of tensor b (32) at non-singleton dimension 1
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 2 (opt-002 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    sc = (q.unsqueeze(-1) * k.unsqueeze(-2)).sum(-2) * (q.shape[-1] ** -0.5)
    i = torch.arange(sc.shape[-1], device=q.device)
    sc = sc.masked_fill(torch.full(sc.shape, float('-inf'), device=q.device), i.unsqueeze(-1) < i)
    sc = sc - sc.amax(-1, keepdim=True)
    e = sc.exp()
    return (e.unsqueeze(-1) * v.unsqueeze(-2)).sum(-2) / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: RuntimeError: masked_fill_ only supports a 0-dimensional value tensor, but got tensor with 2 dimension(s).
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 3 (opt-002 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    dk = q.shape[-1]
    scores = (q.unsqueeze(-2) * k.unsqueeze(-3)).sum(-1) * (dk ** -0.5)
    i = torch.arange(scores.shape[-1])
    mask = i.unsqueeze(-1) < i.unsqueeze(0)
    scores = scores.masked_fill(mask, float("-inf"))
    mx = scores.max(-1, keepdim=True).values
    e = (scores - mx).exp()
    return (e * v.unsqueeze(-3)).sum(-2) / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: RuntimeError: expected self and mask to be on the same device, but got mask on cpu and self on cuda:0
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 4 (opt-001 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    d = q.shape[-1]
    s = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) * (1.0 / math.sqrt(d))
    n = s.shape[-1]
    mask = torch.ones(1, n, n, dtype=s.dtype, device=s.device).triu(1)
    s = s.masked_fill(-float('inf'), mask)
    w = torch.exp(s - s.max(-1, keepdim=True).values)
    w = w / w.sum(-1, keepdim=True)
    return (w.unsqueeze(-1) * v.unsqueeze(-3)).sum(-2)
COMPILER/RUNTIME OUTPUT: TypeError: masked_fill() received an invalid combination of arguments - got (float, Tensor), but expected one of:
 * (Tensor mask, Tensor value)
      didn't match because some of the arguments have invalid types: (!float!, Tensor)
 * (Tensor mask, Number value)
      didn't match because some of the arguments have invalid types: (!float!, !Tensor!)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 5 (opt-002 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    q = q.unsqueeze(-2)
    k = k.unsqueeze(-3)
    scores = (q * k).sum(-1) * (q.shape[-1] ** -0.5)
    idx = torch.arange(scores.shape[-1], device=scores.device).view(1, 1, -1)
    scores = torch.where(idx.unsqueeze(-2) < idx.view(1, -1, 1), scores, float('-inf'))
    scores = scores - scores.amax(-1, keepdim=True)
    w = torch.exp(scores)
    return (w * v.unsqueeze(-2)).sum(-2) / w.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (64) must match the size of tensor b (128) at non-singleton dimension 3
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 6 (opt-001 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    scores = torch.empty((1, 32, 32), dtype=q.dtype, device=q.device)
    for h in range(32):
        scores[:, h, :] = torch.sum(q[:, h:h+1, :] * k, dim=-1)
    scores = scores / torch.sqrt(torch.tensor(64.0))
    mask = torch.triu(torch.empty((32, 32), dtype=q.dtype, device=q.device), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    mx = torch.max(scores, dim=-1, keepdim=True)[0]
    e = torch.exp(scores - mx)
    return torch.sum(e * v[None, None, :, None], dim=-2) / torch.sum(e, dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: RuntimeError: masked_fill only supports boolean masks, but got dtype Float
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 7 (opt-001 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    d_k = q.shape[-1]
    scores = q.unsqueeze(-1) * k.unsqueeze(-2)
    scores = scores.sum(-1) / (d_k ** 0.5)
    seq = scores.shape[-1]
    idx = torch.arange(seq)
    mask = idx.unsqueeze(-1) >= idx.unsqueeze(0)
    scores = scores.masked_fill(mask, float('-inf'))
    scores = scores - scores.amax(-1, keepdim=True)
    e = scores.exp()
    return (e.unsqueeze(-1) * v.unsqueeze(-2)).sum(-2) / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (64) must match the size of tensor b (32) at non-singleton dimension 1
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 8 (opt-003 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    scale = 64 ** -0.5
    scores = q.unsqueeze(-1) * k.unsqueeze(-2) * scale
    scores = scores.sum(-2)
    mask = torch.triu(128, 128)
    scores = scores.masked_fill(mask, float('-inf'))
    scores = scores - scores.amax(-1, keepdim=True)
    w = scores.exp()
    w = w / w.sum(-1, keepdim=True)
    out = w.unsqueeze(-1) * v.unsqueeze(-2)
    return out.sum(-2)
COMPILER/RUNTIME OUTPUT: TypeError: triu(): argument 'input' (position 1) must be Tensor, not int
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 9 (opt-005 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    groups = s.shape[1]
    g = 64
    qg = q.reshape(rows, groups, g)
    qg = qg * s
    return qg.reshape(rows, groups * g)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.0016584282275289297 bench_median_s=0.002525834133848548 measured_speedup=1.5230289088916795
--- run 10 (opt-003 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    d = q.shape[2]
    scores = (q.unsqueeze(2) * k.unsqueeze(1)).sum(3) / (d ** 0.5)
    mask = torch.arange(scores.shape[1], device=q.device) <= torch.arange(scores.shape[2], device=q.device)
    scores = scores.masked_fill(-float('inf'), ~mask)
    e = torch.exp(scores - scores.max(2, keepdim=True).values)
    return (e / e.sum(2, keepdim=True)) @ v
COMPILER/RUNTIME OUTPUT: banned delegation: @ matmul operator
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 11 (opt-004 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, T, D = q.shape
    s = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) * (D ** -0.5)
    mask = torch.triu(T, T).bool()
    s = s.masked_fill(float('-inf'), mask)
    mx = s.max(-1, keepdim=True).values
    e = (s - mx).exp()
    return (e * v.unsqueeze(1)).sum(2) / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: TypeError: triu(): argument 'input' (position 1) must be Tensor, not int
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 12 (opt-003 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    d = q.shape[-1]
    scores = (q.unsqueeze(-2) * k.unsqueeze(-3)).sum(-1) * (d ** -0.5)
    mask = torch.arange(128).unsqueeze(0) < torch.arange(128).unsqueeze(1)
    scores = torch.where(mask, scores, float("-inf"))
    e = torch.exp(scores - scores.amax(-1, keepdim=True))
    return (e * v.unsqueeze(-2)).sum(-1) / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 13 (opt-004 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    d_k = q.shape[-1]
    scores = (q.unsqueeze(-2) * k.unsqueeze(-3)).sum(-1) * (1.0 / math.sqrt(d_k))
    T = q.shape[-2]
    mask = torch.ones(T, T, dtype=torch.bool).triu(1)
    scores = scores.masked_fill(mask, float("-inf"))
    ex = torch.exp(scores - scores.amax(-1, keepdim=True))
    return (ex * v.unsqueeze(-3)).sum(-2) / ex.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: RuntimeError: expected self and mask to be on the same device, but got mask on cpu and self on cuda:0
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 14 (opt-003 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    sc = (q.unsqueeze(-1) * k.unsqueeze(-2)).sum(-2) * (q.shape[-1] ** -0.5)
    n = sc.shape[-1]
    idx = torch.arange(n, device=q.device)
    sc = sc.masked_fill((idx.unsqueeze(-1) < idx.unsqueeze(-2)).unsqueeze(0).expand_as(sc), float('-inf'))
    sc = sc - sc.amax(-1, keepdim=True)
    e = sc.exp()
    return (e.unsqueeze(-1) * v.unsqueeze(-2)).sum(-2) / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: RuntimeError: The expanded size of the tensor (128) must match the existing size (64) at non-singleton dimension 1.  Target sizes: [1, 128, 64].  Tensor sizes: [1, 64, 64]
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 15 (opt-004 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    d = q.shape[-1]
    scores = (q[:, :, :, None] * k[:, :, None, :]).sum(-1) * (d ** -0.5)
    rows = torch.arange(scores.shape[-2], device=q.device)
    cols = torch.arange(scores.shape[-1], device=q.device)
    scores = scores.masked_fill((cols > rows).float(), float("-inf"))
    m = scores.max(-1, keepdim=True)[0]
    e = torch.exp(scores - m)
    return (e * v[:, None, :, :]).sum(-2) / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (66) must match the size of tensor b (33) at non-singleton dimension 0
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 16 (opt-004 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    d_k = q.shape[-1]
    scores = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) * (d_k ** -0.5)
    s = scores.shape[-1]
    mask = torch.arange(s, device=scores.device).unsqueeze(1) >= torch.arange(s, device=scores.device).unsqueeze(0)
    scores = scores.masked_fill(mask, float('-inf'))
    scores = scores - scores.amax(-1, keepdim=True)
    e = scores.exp()
    return (e.unsqueeze(-1) * v.unsqueeze(1)).sum(2) / e.sum(-1, keepdim=True).unsqueeze(-1)
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (2) must match the size of tensor b (33) at non-singleton dimension 1
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 17 (opt-005 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    return (q.reshape(rows, -1, 64) * s).reshape(rows, -1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=1.2608012184500694e-05 bench_median_s=0.0006775821093469858 measured_speedup=53.742183893187566
--- run 18 (opt-005 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    groups = s.shape[1]
    gsz = q.shape[1] // groups
    return (q.view(rows, groups, gsz) * s).view(rows, groups * gsz)
COMPILER/RUNTIME OUTPUT: speedup 1.135x < required 1.5x vs bench (0.002231s vs 0.002532s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 19 (opt-005 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    return (q.reshape(rows, -1, 64) * s).reshape(rows, -1)
COMPILER/RUNTIME OUTPUT: speedup 1.177x < required 1.5x vs bench (0.002442s vs 0.002875s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 20 (opt-006 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    return (q.reshape(rows, -1, 64) * s).reshape(rows, -1)
COMPILER/RUNTIME OUTPUT: speedup 1.357x < required 1.5x vs bench (0.002976s vs 0.004039s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 21 (opt-006 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    return (q.view(rows, 128, 64) * s).view(rows, 8192)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.0029690968804061413 bench_median_s=0.004568836884573102 measured_speedup=1.5387968357395374
--- run 22 (opt-006 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    return (q.reshape(rows, -1, 64) * s).reshape(rows, -1)
COMPILER/RUNTIME OUTPUT: speedup 1.295x < required 1.5x vs bench (0.003233s vs 0.004186s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 23 (opt-007 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.reshape(16, 32, 64) * s).reshape(16, 2048)
COMPILER/RUNTIME OUTPUT: speedup 1.096x < required 1.5x vs bench (0.002993s vs 0.003280s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 24 (opt-006 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    qg = q.reshape(rows, -1, 64)
    return (qg * s).reshape(rows, -1)
COMPILER/RUNTIME OUTPUT: speedup 1.351x < required 1.5x vs bench (0.002912s vs 0.003935s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 25 (opt-007 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    qg = q.reshape(rows, 32, 64)
    qg = qg * s
    return qg.reshape(rows, 2048)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=4.06559556722641e-05 bench_median_s=0.0005058229435235262 measured_speedup=12.441546020983186
--- run 26 (opt-007 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s): return (q.reshape(16, 32, 64) * s).reshape(16, 2048)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=1.108786091208458e-05 bench_median_s=0.0003445108886808157 measured_speedup=31.07099659821091
--- run 27 (opt-007 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows, cols = q.shape
    return (q.reshape(rows, cols // 64, 64) * s).reshape(rows, cols)
COMPILER/RUNTIME OUTPUT: speedup 0.832x < required 1.5x vs bench (0.002261s vs 0.001880s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 28 (opt-008 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s): return (q.reshape(q.shape[0], -1, 64) * s).reshape(q.shape)
COMPILER/RUNTIME OUTPUT: speedup 1.174x < required 1.5x vs bench (0.002270s vs 0.002666s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 29 (opt-008 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    g = q.reshape(rows, -1, 64)
    return (g * s[:, :, :]).reshape(rows, -1)
COMPILER/RUNTIME OUTPUT: speedup 1.217x < required 1.5x vs bench (0.002315s vs 0.002817s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 30 (opt-008 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows, cols = q.shape
    groups = cols // 64
    qg = q.view(rows, groups, 64)
    qg.mul_(s)
    return qg.view(rows, cols)
COMPILER/RUNTIME OUTPUT: speedup 1.209x < required 1.5x vs bench (0.003683s vs 0.004455s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 31 (opt-008 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    return (q.reshape(rows, -1, 64) * s[:, :, 0].reshape(rows, -1, 1)).reshape(rows, -1)
COMPILER/RUNTIME OUTPUT: speedup 1.235x < required 1.5x vs bench (0.003379s vs 0.004173s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 32 (opt-009 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    c = 0.7978845608 * (x + 0.044715 * x * x * x)
    return 0.5 * x * (1.0 + torch.tanh(c))
COMPILER/RUNTIME OUTPUT: speedup 1.206x < required 1.5x vs bench (0.003633s vs 0.004382s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 33 (opt-009 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: speedup 1.349x < required 1.5x vs bench (0.003330s vs 0.004491s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 34 (opt-009 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: speedup 0.835x < required 1.5x vs bench (0.004127s vs 0.003447s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 35 (opt-009 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: speedup 1.137x < required 1.5x vs bench (0.002289s vs 0.002603s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 36 (opt-010 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.0022882658522576094 bench_median_s=0.0035925519187003374 measured_speedup=1.5699888695869477
--- run 37 (opt-010 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.002277962164953351 bench_median_s=0.0035519120283424854 measured_speedup=1.5592497904438298
--- run 38 (opt-010 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5*x*(1.0+torch.tanh(0.7978845608*(x+0.044715*x*x*x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.002358123194426298 bench_median_s=0.003997510997578502 measured_speedup=1.6952087181140874
--- run 39 (opt-010 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: speedup 1.479x < required 1.5x vs bench (0.002936s vs 0.004344s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 40 (opt-011 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: speedup 1.025x < required 1.5x vs bench (0.003035s vs 0.003110s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 41 (opt-011 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: speedup 1.003x < required 1.5x vs bench (0.003268s vs 0.003279s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 42 (opt-011 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: speedup 0.997x < required 1.5x vs bench (0.003020s vs 0.003010s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 43 (opt-011 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: speedup 0.733x < required 1.5x vs bench (0.001751s vs 0.001284s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 44 (opt-012 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh((2.0 / math.pi).sqrt() * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: AttributeError: 'float' object has no attribute 'sqrt'
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 45 (opt-012 | family gelu_tanh | turn 1)
CODE:
def forward(x): return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: speedup 1.185x < required 1.5x vs bench (0.002302s vs 0.002727s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 46 (opt-012 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=3.736000508069992e-05 bench_median_s=0.0007217740640044212 measured_speedup=19.3194316340521
--- run 47 (opt-013 | family gemm | turn 1)
CODE:
def forward(a, b): return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.006449441192671657 bench_median_s=0.015320667065680027 measured_speedup=2.3755030254541323
--- run 48 (opt-012 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: speedup 1.099x < required 1.5x vs bench (0.007465s vs 0.008205s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 49 (opt-013 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.006790144136175513 bench_median_s=0.018105156952515244 measured_speedup=2.666387721588604
--- run 50 (opt-013 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.006664095912128687 bench_median_s=0.018764402950182557 measured_speedup=2.8157462313877044
--- run 51 (opt-013 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.006988751003518701 bench_median_s=0.018876754911616445 measured_speedup=2.701019810565917
--- run 52 (opt-014 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.007203183136880398 bench_median_s=0.04566408391110599 measured_speedup=6.339431199146562
--- run 53 (opt-014 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.006862159818410873 bench_median_s=0.0443784708622843 measured_speedup=6.467128722828462
--- run 54 (opt-014 | family gemm | turn 1)
CODE:
def forward(a, b): return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.004505733959376812 bench_median_s=0.04405229608528316 measured_speedup=9.776941222551905
--- run 55 (opt-016 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(-1) * b.unsqueeze(-2)).sum(dim=-2)
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (129) must match the size of tensor b (257) at non-singleton dimension 0
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 56 (opt-014 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a[:, :, None] * b[None, :, :]).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.00858794804662466 bench_median_s=0.07267838809639215 measured_speedup=8.46283509190034
--- run 57 (opt-016 | family gemm | turn 1)
CODE:
def forward(a, b):
    return torch.sum(a[:, :, None] * b[None, :, :], dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.01152339717373252 bench_median_s=0.030094441026449203 measured_speedup=2.6115945300444223
--- run 58 (opt-016 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.011571540962904692 bench_median_s=0.028282556915655732 measured_speedup=2.444147845677784
--- run 59 (opt-016 | family gemm | turn 1)
CODE:
def forward(a, b): return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.011361077893525362 bench_median_s=0.03540991595946252 measured_speedup=3.116774331742106
--- run 60 (opt-017 | family gemv | turn 1)
CODE:
def forward(w, x): return (w * x).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.011756323976442218 bench_median_s=0.028304076986387372 measured_speedup=2.407561840172505
--- run 61 (opt-017 | family gemv | turn 1)
CODE:
def forward(w, x): return torch.sum(w * x[None, :], dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.012534513836726546 bench_median_s=0.038250484969466925 measured_speedup=3.0516129678194392
--- run 62 (opt-017 | family gemv | turn 1)
CODE:
def forward(w, x): return (w * x[None, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.011920340126380324 bench_median_s=0.03789248690009117 measured_speedup=3.1788092032905295
--- run 63 (opt-017 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x[None, :]).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.012107300106436014 bench_median_s=0.02655819314531982 measured_speedup=2.193568583569014
--- run 64 (opt-018 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x.unsqueeze(0)).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.014016910921782255 bench_median_s=0.057528008008375764 measured_speedup=4.1041858887022915
--- run 65 (opt-018 | family gemv | turn 1)
CODE:
def forward(w, x):
    return torch.sum(w * x, dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.028089437168091536 bench_median_s=0.1060411250218749 measured_speedup=3.7751245917569802
--- run 66 (opt-018 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x.unsqueeze(0)).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.026498882099986076 bench_median_s=0.10861479910090566 measured_speedup=4.0988445735589245
--- run 67 (opt-018 | family gemv | turn 1)
CODE:
def forward(w, x): return torch.sum(w * x[None, :], dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.013230751967057586 bench_median_s=0.05571929202415049 measured_speedup=4.211347334065549
--- run 68 (opt-019 | family gemv | turn 1)
CODE:
def forward(w, x):
    return torch.sum(w * x.unsqueeze(0), dim=1)
COMPILER/RUNTIME OUTPUT: speedup 1.214x < required 1.5x vs bench (0.010117s vs 0.012283s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 69 (opt-015 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.07326952205039561 bench_median_s=0.36180493514984846 measured_speedup=4.938000481305104
--- run 70 (opt-019 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x[None, :]).sum(1)
COMPILER/RUNTIME OUTPUT: speedup 1.069x < required 1.5x vs bench (0.010698s vs 0.011434s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 71 (opt-019 | family gemv | turn 1)
CODE:
def forward(w, x):
    return torch.sum(w * x[None, :], dim=1)
COMPILER/RUNTIME OUTPUT: speedup 1.046x < required 1.5x vs bench (0.011615s vs 0.012146s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 72 (opt-019 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x[None, :]).sum(dim=1)
COMPILER/RUNTIME OUTPUT: speedup 1.242x < required 1.5x vs bench (0.009450s vs 0.011734s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 73 (opt-015 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.0720185658428818 bench_median_s=0.3664046518970281 measured_speedup=5.087641604754935
--- run 74 (opt-015 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.07237136410549283 bench_median_s=0.3636537140700966 measured_speedup=5.024828791951651
--- run 75 (opt-015 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.07321694702841341 bench_median_s=0.3584217741154134 measured_speedup=4.895338970857664
--- run 76 (opt-020 | family gemv | turn 1)
CODE:
def forward(w, x): return (w * x[None, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.00274181691929698 bench_median_s=0.007789836963638663 measured_speedup=2.841122216736495
--- run 77 (opt-021 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    return torch.cat([k, k_new], dim=-2)
COMPILER/RUNTIME OUTPUT: banned call: torch.cat
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 78 (opt-020 | family gemv | turn 1)
CODE:
def forward(w, x):
    return torch.sum(w * x[None, :], dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.0034926640801131725 bench_median_s=0.01123835681937635 measured_speedup=3.217703323765449
--- run 79 (opt-020 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.003662919858470559 bench_median_s=0.010200327960774302 measured_speedup=2.7847532446514998
--- run 80 (opt-020 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x[None, :]).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.0035733359400182962 bench_median_s=0.011146038072183728 measured_speedup=3.119224797018849
--- run 81 (opt-021 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = torch.empty((1, 8, 129, 64), dtype=k.dtype, device=k.device)
    out[..., :128, :] = k
    out[..., 128:129, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: speedup 1.093x < required 1.5x vs bench (0.002843s vs 0.003109s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 82 (opt-021 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty(k.shape[:-2] + (k.shape[-2] + k_new.shape[-2],) + k.shape[-1:])
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: speedup 1.263x < required 1.5x vs bench (0.002872s vs 0.003627s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 83 (opt-021 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = torch.empty((k.shape[0], k.shape[1], k.shape[2] + k_new.shape[2], k.shape[3]), dtype=k.dtype, device=k.device)
    out[..., :k.shape[2], :] = k
    out[..., k.shape[2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: speedup 1.097x < required 1.5x vs bench (0.003157s vs 0.003463s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 84 (opt-022 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = torch.empty(*k.shape[:-2], k.shape[-2] + k_new.shape[-2], *k.shape[-1:], dtype=k.dtype, device=k.device)
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: speedup 1.293x < required 1.5x vs bench (0.003303s vs 0.004270s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 85 (opt-022 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = torch.empty((4, 4, 257, 128), dtype=k.dtype, device=k.device)
    out[..., :256, :] = k
    out[..., 256:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.0025452261324971914 bench_median_s=0.003983126021921635 measured_speedup=1.564939936403089
--- run 86 (opt-022 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = torch.empty((4, 4, 257, 128), dtype=k.dtype, device=k.device)
    out[..., :256, :] = k
    out[..., 256:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: speedup 1.463x < required 1.5x vs bench (0.002298s vs 0.003362s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 87 (opt-023 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty(k.shape[:-2] + (k.shape[-2] + k_new.shape[-2],) + k.shape[-1:])
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.0023984420113265514 bench_median_s=0.006933168042451143 measured_speedup=2.8906965478879707
--- run 88 (opt-022 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = torch.empty(k.shape[:-2] + (k.shape[-2] + k_new.shape[-2],) + k.shape[-1:], dtype=k.dtype, device=k.device)
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: speedup 1.460x < required 1.5x vs bench (0.002345s vs 0.003425s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 89 (opt-023 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = torch.empty((1, 16, 516, 64), dtype=torch.float32)
    out[..., :512, :] = k
    out[..., 512:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 90 (opt-023 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = torch.empty((1, 16, 516, 64), dtype=torch.float32, device=k.device)
    out[..., :512, :] = k
    out[..., 512:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.002617018064484 bench_median_s=0.008255005115643144 measured_speedup=3.1543554198854147
--- run 91 (opt-024 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    s = k.shape[-2]
    out = k.new_empty((*k.shape[:-2], s + k_new.shape[-2], k.shape[-1]))
    out[..., :s, :] = k
    out[..., s:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: speedup 1.115x < required 1.5x vs bench (0.004451s vs 0.004962s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 92 (opt-024 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty(k.shape[:-2] + (k.shape[-2] + k_new.shape[-2],) + k.shape[-1:])
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: speedup 1.149x < required 1.5x vs bench (0.004064s vs 0.004670s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 93 (opt-024 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((*k.shape[:-2], k.shape[-2] + k_new.shape[-2], k.shape[-1]))
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: speedup 1.010x < required 1.5x vs bench (0.004601s vs 0.004645s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 94 (opt-025 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mean = x.mean(dim=-1, keepdim=True)
    var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
    return (x - mean) / torch.sqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: speedup 0.942x < required 1.5x vs bench (0.004260s vs 0.004011s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 95 (opt-023 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = torch.empty([1, 16, 516, 64], dtype=torch.float32, device=k.device)
    out[..., :512, :] = k
    out[..., 512:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.004055269993841648 bench_median_s=0.010288262972608209 measured_speedup=2.537010603050355
--- run 96 (opt-024 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((*k.shape[:-2], k.shape[-2] + k_new.shape[-2], k.shape[-1]))
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: speedup 1.072x < required 1.5x vs bench (0.003949s vs 0.004234s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 97 (opt-025 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    return (x - mean) / torch.sqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=4.5854831114411354e-05 bench_median_s=0.00013078306801617146 measured_speedup=2.852110995455584
--- run 98 (opt-025 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return (x - mu) / (var + 1e-5).sqrt() * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=7.102382369339466e-05 bench_median_s=0.0001936799380928278 measured_speedup=2.7269714304446886
--- run 99 (opt-026 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    return (x - mean) / torch.sqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=4.654400981962681e-05 bench_median_s=0.0004589750897139311 measured_speedup=9.861099022035466
--- run 100 (opt-026 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return (x - mu) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: speedup 1.205x < required 1.5x vs bench (0.001062s vs 0.001280s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 101 (opt-026 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return (x - mu) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: speedup 1.127x < required 1.5x vs bench (0.001514s vs 0.001705s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 102 (opt-025 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    return (x - mean) / (var + 1e-5).sqrt() * w + b
COMPILER/RUNTIME OUTPUT: speedup 1.159x < required 1.5x vs bench (0.001863s vs 0.002160s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 103 (opt-027 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    return (x - mean) / torch.sqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: speedup 1.118x < required 1.5x vs bench (0.002083s vs 0.002330s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 104 (opt-027 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    return (x - mean) / torch.sqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: speedup 0.832x < required 1.5x vs bench (0.001769s vs 0.001472s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 105 (opt-026 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    return (x - mean) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: speedup 1.349x < required 1.5x vs bench (0.001532s vs 0.002067s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 106 (opt-027 | family layernorm | turn 1)
CODE:
def forward(x, w, b): return (x - x.mean(-1, keepdim=True)) / (x.var(-1, keepdim=True) + 1e-5).sqrt() * w + b
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 107 (opt-027 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    return (x - mu) * torch.rsqrt(x.var(-1, keepdim=True) + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 108 (opt-029 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    return torch.round(x / (x.reshape(x.shape[0], -1, 64).abs().amax(-1) / 7.0).unsqueeze(-1)).clamp(-8, 7)
COMPILER/RUNTIME OUTPUT: uniform: shape (1, 64, 4096) != golden (1, 64, 64)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 109 (opt-028 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return (x - mu) / torch.sqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: speedup 1.079x < required 1.5x vs bench (0.002380s vs 0.002568s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 110 (opt-028 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mean = x.mean(dim=-1, keepdim=True)
    var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
    return (x - mean) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: extremes: output mismatch
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 111 (opt-029 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[-1] // 64
    g = x.reshape(x.shape[:-1] + (G, 64))
    amax = g.abs().amax(-1, keepdim=True)
    s = amax / 7.0
    q = torch.round(g / s).clamp(-8, 7)
    return q.to(torch.int8)
COMPILER/RUNTIME OUTPUT: RuntimeError: Char did not match Float
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 112 (opt-028 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    return (x - mean) / (var + 1e-5).sqrt() * w + b
COMPILER/RUNTIME OUTPUT: speedup 1.039x < required 1.5x vs bench (0.003027s vs 0.003145s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 113 (opt-028 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(dim=-1, keepdim=True)
    var = ((x - mu) ** 2).mean(dim=-1, keepdim=True)
    return (x - mu) / (var + 1e-5).sqrt() * w + b
COMPILER/RUNTIME OUTPUT: speedup 1.108x < required 1.5x vs bench (0.002713s vs 0.003007s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 114 (opt-029 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[-1] // 64
    xg = x.reshape(1, G, 64)
    s = xg.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7.0
    return torch.round(xg / s).clamp(-8, 7)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.0023701859172433615 bench_median_s=0.003832838963717222 measured_speedup=1.61710477470687
--- run 115 (opt-029 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    g = x.reshape(1, -1, 64)
    amax = g.abs().amax(-1, keepdim=True)
    s = amax / 7.0
    out = torch.where(s > 0, (g / s).round().clamp(-8, 7), torch.zeros_like(g))
    return out.reshape_as(x)
COMPILER/RUNTIME OUTPUT: uniform: shape (1, 4096) != golden (1, 64, 64)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 116 (opt-030 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    g = x.reshape(x.shape[0], -1, 64)
    amax = g.abs().amax(dim=-1, keepdim=True)
    s = amax / 7.0
    s = torch.where(s == 0, torch.ones_like(s), s)
    out = torch.round(g / s).clamp(-8, 7)
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.0023170351050794125 bench_median_s=0.007486206945031881 measured_speedup=3.2309423921202542
--- run 117 (opt-030 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    g = x.reshape(-1, 64)
    s = g.abs().amax(-1, keepdim=True) / 7.0
    s = torch.where(s > 0, s, torch.ones_like(s))
    return torch.round(g / s).clamp(-8, 7)
COMPILER/RUNTIME OUTPUT: uniform: shape (512, 64) != golden (4, 128, 64)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 118 (opt-031 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[-1] // 64
    xg = x.reshape(*x.shape[:-1], G, 64)
    s = xg.abs().amax(-1, keepdim=True) / 7.0
    return ((xg / s).round().clamp(-8, 7).reshape(x.shape[0], -1)).to(torch.int8)
COMPILER/RUNTIME OUTPUT: uniform: shape (16, 2048) != golden (16, 32, 64)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 119 (opt-031 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    g = x.reshape(16, 32, 64)
    amax = g.abs().amax(-1, keepdim=True)
    s = amax / 7.0
    out = torch.where(s > 0, (g / s).round().clamp(-8, 7), torch.zeros_like(g))
    return out.reshape(16, 2048)
COMPILER/RUNTIME OUTPUT: uniform: shape (16, 2048) != golden (16, 32, 64)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 120 (opt-031 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    g = x.reshape(x.shape[0], -1, 64)
    s = (g.abs().amax(-1, keepdim=True) / 7.0).clamp(min=1e-8)
    q = (g / s).round().clamp(-8, 7)
    return q
COMPILER/RUNTIME OUTPUT: speedup 1.229x < required 1.5x vs bench (0.003202s vs 0.003935s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 121 (opt-031 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    g = x.reshape(16, 32, 64)
    amax = g.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    s = amax / 7.0
    return torch.round(g / s).clamp(-8, 7)
COMPILER/RUNTIME OUTPUT: speedup 1.281x < required 1.5x vs bench (0.003047s vs 0.003903s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 122 (opt-030 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[-1] // 64
    g = x.reshape(x.shape[:-1] + (G, 64))
    amax = g.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    s = amax / 7.0
    return (g / s).round().clamp(-8, 7)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.002379882149398327 bench_median_s=0.0081241091247648 measured_speedup=3.4136602633112347
--- run 123 (opt-030 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    n = x.shape[-1]
    g = 64
    ng = (n + g - 1) // g
    pad = ng * g - n
    if pad > 0:
        x = torch.nn.functional.pad(x, (0, pad))
    xg = x.reshape(x.shape[:-1] + (ng, g))
    amax = xg.abs().amax(-1, keepdim=True)
    s = torch.clamp(amax / 7.0, min=1e-8)
    q = torch.round(xg / s).clamp(-8, 7)
    out = q.reshape(x.shape[:-1] + (ng * g,))[..., :n]
    return out
COMPILER/RUNTIME OUTPUT: banned fused-op delegation: torch.nn.functional.pad
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 124 (opt-033 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True).add(1e-6)) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.0002588310744613409 bench_median_s=0.0006385741289705038 measured_speedup=2.467146304976922
--- run 125 (opt-033 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: speedup 1.303x < required 1.5x vs bench (0.000592s vs 0.000771s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 126 (opt-032 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    g = x.reshape(3, -1, 64)
    s = g.abs().amax(-1, keepdim=True) / 7.0
    s = torch.where(s > 0, s, torch.ones_like(s))
    q = torch.round(g / s).clamp(-8, 7)
    return q.reshape(x.shape)
COMPILER/RUNTIME OUTPUT: uniform: shape (3, 4160) != golden (3, 65, 64)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 127 (opt-033 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    x2 = x * x
    ms = x2.sum(-1, keepdim=True) / x.shape[-1]
    inv = (ms + 1e-6).pow(0.5).reciprocal()
    return x * inv * w
COMPILER/RUNTIME OUTPUT: speedup 1.218x < required 1.5x vs bench (0.003267s vs 0.003980s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 128 (opt-032 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[-1] // 64
    g = x.reshape(3, G, 64)
    s = g.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7.0
    return torch.round(g / s).clamp(-8, 7)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.003066984936594963 bench_median_s=0.005031556123867631 measured_speedup=1.6405545602234943
--- run 129 (opt-032 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    x = x.reshape(3, -1, 64)
    amax = x.abs().amax(-1, keepdim=True)
    s = amax / 7.0
    out = torch.where(s > 0, torch.round(x / s), torch.zeros_like(x)).clamp(-8, 7)
    return out
COMPILER/RUNTIME OUTPUT: speedup 1.147x < required 1.5x vs bench (0.004113s vs 0.004719s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 130 (opt-033 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: speedup 1.091x < required 1.5x vs bench (0.004011s vs 0.004374s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 131 (opt-032 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[-1] // 64
    g = x.reshape(*x.shape[:-1], G, 64)
    s = g.abs().amax(-1, keepdim=True) / 7.0
    s = torch.where(s > 0, s, torch.ones_like(s))
    return (g / s).round().clamp(-8, 7)
COMPILER/RUNTIME OUTPUT: speedup 1.301x < required 1.5x vs bench (0.003572s vs 0.004649s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 132 (opt-034 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=2.955179661512375e-05 bench_median_s=0.0001413119025528431 measured_speedup=4.781837950269453
--- run 133 (opt-034 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x / ((x * x).mean(-1, keepdim=True) + 1e-6).sqrt() * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=2.894410863518715e-05 bench_median_s=0.00013974378816783428 measured_speedup=4.828056373377094
--- run 134 (opt-034 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    x2 = x * x
    mean_x2 = x2.sum(-1, keepdim=True)
    inv_rms = torch.rsqrt(mean_x2 + 1e-6)
    return x * inv_rms * w
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 135 (opt-034 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=3.129616379737854e-05 bench_median_s=0.0001489599235355854 measured_speedup=4.759686346863469
--- run 136 (opt-035 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: speedup 1.005x < required 1.5x vs bench (0.001278s vs 0.001284s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 137 (opt-035 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: speedup 1.214x < required 1.5x vs bench (0.001007s vs 0.001222s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 138 (opt-035 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    mean_sq = x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(mean_sq + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.000961837125942111 bench_median_s=0.001569853164255619 measured_speedup=1.632140330118742
--- run 139 (opt-035 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: speedup 1.452x < required 1.5x vs bench (0.001017s vs 0.001476s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 140 (opt-036 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: speedup 1.031x < required 1.5x vs bench (0.002708s vs 0.002794s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 141 (opt-036 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: speedup 1.017x < required 1.5x vs bench (0.002445s vs 0.002486s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 142 (opt-037 | family rope | turn 1)
CODE:
def forward(q, t):
    h = q.shape[-1] // 2
    a = q[..., :h]
    b = q[..., h:]
    return torch.stack([a * t.cos() - b * t.sin(), a * t.sin() + b * t.cos()], -1).flatten(-2)
COMPILER/RUNTIME OUTPUT: banned call: torch.stack
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 143 (opt-036 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    ms = (x * x).mean(-1, keepdim=True)
    return x * torch.rsqrt(ms + 1e-6) * w
COMPILER/RUNTIME OUTPUT: speedup 1.030x < required 1.5x vs bench (0.002709s vs 0.002790s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 144 (opt-037 | family rope | turn 1)
CODE:
def forward(q, t):
    h = q.shape[-1] // 2
    a = q[..., :h]
    b = q[..., h:]
    c = torch.cos(t)
    s = torch.sin(t)
    return torch.cat((a*c - b*s, a*s + b*c), -1)
COMPILER/RUNTIME OUTPUT: banned call: torch.cat
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 145 (opt-036 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: speedup 0.994x < required 1.5x vs bench (0.002489s vs 0.002474s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 146 (opt-037 | family rope | turn 1)
CODE:
def forward(q, t):
    h = q.shape[-1] // 2
    a = q[..., :h]
    b = q[..., h:]
    out = torch.empty_like(q)
    out[..., :h] = a * t - b * t
    out[..., h:] = a * t + b * t
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (8) must match the size of tensor b (64) at non-singleton dimension 1
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 147 (opt-037 | family rope | turn 1)
CODE:
def forward(q, t):
    h = q.shape[-1] // 2
    tt = t[: q.shape[-2]]
    a = q[..., :h]
    b = q[..., h:]
    out = torch.empty_like(q)
    out[..., :h] = a * tt - b * (1 - tt ** 2).sqrt()
    out[..., h:] = a * (1 - tt ** 2).sqrt() + b * tt
    return out
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 148 (opt-038 | family rope | turn 1)
CODE:
def forward(q, t):
    half = q.shape[-1] // 2
    a, b = q[..., :half], q[..., half:]
    tt = t[:q.shape[-2], :q.shape[-2]]
    c, s = torch.cos(tt), torch.sin(tt)
    out = torch.empty_like(q)
    out[..., :half] = a * c - b * s
    out[..., half:] = a * s + b * c
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (128) must match the size of tensor b (16) at non-singleton dimension 2
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 149 (opt-039 | family rope | turn 1)
CODE:
def forward(q, t):
    half = q.shape[-1] // 2
    a, b = q[..., :half], q[..., half:]
    out = torch.empty_like(q)
    out[..., :half] = a * t - b * t
    out[..., half:] = a * t + b * t
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (4) must match the size of tensor b (256) at non-singleton dimension 1
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 150 (opt-039 | family rope | turn 1)
CODE:
def forward(q, t):
    half = q.shape[-1] // 2
    tt = t[: q.shape[-2], : half]
    a, b = q[..., :half], q[..., half:]
    out = torch.empty_like(q)
    out[..., :half] = a * tt.cos() - b * tt.sin()
    out[..., half:] = a * tt.sin() + b * tt.cos()
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=5.571194924414158e-05 bench_median_s=0.00022337608970701694 measured_speedup=4.00948257488058
--- run 151 (opt-038 | family rope | turn 1)
CODE:
def forward(q, t):
    qh = q.shape[-1] // 2
    tt = t[(slice(None), slice(None)) + (slice(None),) * (q.dim() - t.dim())]
    if t.dim() < q.dim():
        tt = tt.expand((slice(None),) * (q.dim() - t.dim()) + (slice(None), slice(None)))
    a = q[..., :qh]
    b = q[..., qh:]
    out = torch.empty_like(q)
    out[..., :qh] = a * tt.cos() - b * tt.sin()
    out[..., qh:] = a * tt.sin() + b * tt.cos()
    return out
COMPILER/RUNTIME OUTPUT: IndexError: too many indices for tensor of dimension 2
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 152 (opt-038 | family rope | turn 1)
CODE:
def forward(q, t):
    h = q.shape[-1] // 2
    tt = t[: q.shape[-2], : q.shape[-2]]
    a = q[..., :h]
    b = q[..., h:]
    cos_t = tt.cos()
    sin_t = tt.sin()
    out = torch.empty_like(q)
    out[..., :h] = a * cos_t - b * sin_t
    out[..., h:] = a * sin_t + b * cos_t
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (128) must match the size of tensor b (16) at non-singleton dimension 2
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 153 (opt-038 | family rope | turn 1)
CODE:
def forward(q, t):
    q1 = q[..., : q.shape[-1] // 2]
    q2 = q[..., q.shape[-1] // 2:]
    tt = t[: q.shape[-2]]
    out = torch.empty_like(q)
    out[..., : q.shape[-1] // 2] = q1 * tt - q2 * torch.sin(tt)
    out[..., q.shape[-1] // 2:] = q1 * torch.sin(tt) + q2 * tt
    return out
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 154 (opt-039 | family rope | turn 1)
CODE:
def forward(q, t):
    a = q[..., : q.shape[-1] // 2]
    b = q[..., q.shape[-1] // 2:]
    out = torch.empty_like(q)
    out[..., : q.shape[-1] // 2] = a * torch.cos(t) - b * torch.sin(t)
    out[..., q.shape[-1] // 2:] = a * torch.sin(t) + b * torch.cos(t)
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (4) must match the size of tensor b (256) at non-singleton dimension 1
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 155 (opt-039 | family rope | turn 1)
CODE:
def forward(q, t):
    q = q.expand(t.shape[0], *q.shape)
    h = q.shape[-1] // 2
    a = q[..., :h]
    b = q[..., h:]
    out = torch.empty_like(q)
    out[..., :h] = a * torch.cos(t) - b * torch.sin(t)
    out[..., h:] = a * torch.sin(t) + b * torch.cos(t)
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (4) must match the size of tensor b (256) at non-singleton dimension 2
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 156 (opt-041 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=1.5744008123874664e-05 bench_median_s=0.0002629749942570925 measured_speedup=16.70317953268264
--- run 157 (opt-041 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=1.689605414867401e-05 bench_median_s=0.00024377508088946342 measured_speedup=14.42792966596847
--- run 158 (opt-040 | family rope | turn 1)
CODE:
def forward(q, t):
    h = q.shape[-1] // 2
    a = q[..., :h]
    b = q[..., h:]
    c = torch.cos(t)
    s = torch.sin(t)
    out = torch.empty_like(q)
    out[..., :h] = a * c - b * s
    out[..., h:] = a * s + b * c
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (6) must match the size of tensor b (66) at non-singleton dimension 1
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 159 (opt-041 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=1.6830861568450928e-05 bench_median_s=0.0003335829824209213 measured_speedup=19.81972111553785
--- run 160 (opt-040 | family rope | turn 1)
CODE:
def forward(q, t):
    h = q.shape[-1] // 2
    a = q[..., :h]
    b = q[..., h:]
    out = torch.empty_like(q)
    out[..., :h] = a * t - b * t.sin()
    out[..., h:] = a * t.sin() + b * t
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (6) must match the size of tensor b (66) at non-singleton dimension 1
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 161 (opt-040 | family rope | turn 1)
CODE:
def forward(q, t):
    h = q.shape[-1] // 2
    a = q[..., :h]
    b = q[..., h:]
    out = torch.empty_like(q)
    out[..., :h] = a * t - b * (torch.sin(t) - 1.0)
    out[..., h:] = b * t + a * torch.cos(t)
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (6) must match the size of tensor b (66) at non-singleton dimension 1
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 162 (opt-040 | family rope | turn 1)
CODE:
def forward(q, t):
    half = q.shape[-1] // 2
    a = q[..., :half]
    b = q[..., half:]
    out = torch.empty_like(q)
    out[..., :half] = a * t - b * torch.sin(t)
    out[..., half:] = a * torch.sin(t) + b * torch.cos(t)
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (6) must match the size of tensor b (66) at non-singleton dimension 1
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 163 (opt-041 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=1.5952158719301224e-05 bench_median_s=0.00022964691743254662 measured_speedup=14.395977464459818
--- run 164 (opt-042 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=1.3664131984114647e-05 bench_median_s=0.0009045740589499474 measured_speedup=66.20062364748581
--- run 165 (opt-042 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=2.1583866328001022e-05 bench_median_s=0.0009535651188343763 measured_speedup=44.179532264676055
--- run 166 (opt-042 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.0005006231367588043 bench_median_s=0.0013639170210808516 measured_speedup=2.7244386464263126
--- run 167 (opt-042 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: speedup 1.447x < required 1.5x vs bench (0.001636s vs 0.002367s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 168 (opt-043 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.0013017251621931791 bench_median_s=0.002072378993034363 measured_speedup=1.5920249936190576
--- run 169 (opt-043 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: speedup 1.024x < required 1.5x vs bench (0.001981s vs 0.002028s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 170 (opt-043 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: speedup 0.929x < required 1.5x vs bench (0.002357s vs 0.002190s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 171 (opt-043 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: speedup 1.185x < required 1.5x vs bench (0.001247s vs 0.001477s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 172 (opt-044 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: speedup 1.092x < required 1.5x vs bench (0.001282s vs 0.001400s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 173 (opt-044 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.00017270399257540703 bench_median_s=0.0002831351011991501 measured_speedup=1.639424178775288
--- run 174 (opt-044 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: speedup 1.319x < required 1.5x vs bench (0.001861s vs 0.002455s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 175 (opt-044 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: speedup 1.043x < required 1.5x vs bench (0.002324s vs 0.002423s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 176 (opt-045 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=1.4688121154904366e-05 bench_median_s=0.00028039910830557346 measured_speedup=19.09019576761512
--- run 177 (opt-045 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: speedup 1.395x < required 1.5x vs bench (0.000501s vs 0.000698s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 178 (opt-045 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return torch.sigmoid(g) * g * u
COMPILER/RUNTIME OUTPUT: speedup 1.451x < required 1.5x vs bench (0.000637s vs 0.000924s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 179 (opt-046 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: speedup 1.097x < required 1.5x vs bench (0.000827s vs 0.000907s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 180 (opt-045 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: speedup 1.024x < required 1.5x vs bench (0.001313s vs 0.001345s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 181 (opt-046 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: speedup 0.971x < required 1.5x vs bench (0.001581s vs 0.001536s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 182 (opt-046 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: speedup 1.042x < required 1.5x vs bench (0.002751s vs 0.002867s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 183 (opt-046 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: speedup 1.009x < required 1.5x vs bench (0.002532s vs 0.002555s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 184 (opt-047 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: speedup 1.422x < required 1.5x vs bench (0.001042s vs 0.001482s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 185 (opt-047 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: speedup 1.108x < required 1.5x vs bench (0.001935s vs 0.002145s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 186 (opt-047 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return torch.sigmoid(g) * g * u
COMPILER/RUNTIME OUTPUT: speedup 1.316x < required 1.5x vs bench (0.001754s vs 0.002308s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 187 (opt-048 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: speedup 0.909x < required 1.5x vs bench (0.001898s vs 0.001725s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 188 (opt-048 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: speedup 1.063x < required 1.5x vs bench (0.001998s vs 0.002124s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 189 (opt-048 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: speedup 1.001x < required 1.5x vs bench (0.002328s vs 0.002330s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 190 (opt-048 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: speedup 0.960x < required 1.5x vs bench (0.002018s vs 0.001936s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 191 (opt-047 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: speedup 1.206x < required 1.5x vs bench (0.002018s vs 0.002433s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 192 (opt-049 | family softmax | turn 1)
CODE:
def forward(x):
    return x.exp() / x.exp().sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: extremes: output mismatch
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 193 (opt-049 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.max(dim=-1, keepdim=True).values
    e = (x - m).exp()
    return e / e.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: speedup 1.118x < required 1.5x vs bench (0.002219s vs 0.002480s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 194 (opt-050 | family softmax | turn 1)
CODE:
def forward(x):
    x_max = x.max(dim=-1, keepdim=True)
    e = torch.exp(x - x_max)
    return e / e.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: TypeError: unsupported operand type(s) for -: 'Tensor' and 'torch.return_types.max'
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 195 (opt-049 | family softmax | turn 1)
CODE:
def forward(x):
    x_max = x.max(dim=-1, keepdim=True)
    x_exp = torch.exp(x - x_max)
    return x_exp / x_exp.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: TypeError: unsupported operand type(s) for -: 'Tensor' and 'torch.return_types.max'
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 196 (opt-049 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.max(dim=-1, keepdim=True).values
    e = torch.exp(x - m)
    return e / e.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: speedup 1.039x < required 1.5x vs bench (0.002402s vs 0.002496s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 197 (opt-050 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.max(dim=-1, keepdim=True).values
    e = torch.exp(x - m)
    return e / e.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.0029177209362387657 bench_median_s=0.004793940810486674 measured_speedup=1.6430429486743663
--- run 198 (opt-050 | family softmax | turn 1)
CODE:
def forward(x):
    x_max = x.max(dim=-1, keepdim=True).values
    x_shift = x - x_max
    x_exp = torch.exp(x_shift)
    x_sum = x_exp.sum(dim=-1, keepdim=True)
    return x_exp / x_sum
COMPILER/RUNTIME OUTPUT: speedup 1.349x < required 1.5x vs bench (0.003078s vs 0.004151s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 199 (opt-050 | family softmax | turn 1)
CODE:
def forward(x):
    x_max = x.max(dim=-1, keepdim=True)[0]
    x_exp = torch.exp(x - x_max)
    x_sum = x_exp.sum(dim=-1, keepdim=True)
    return x_exp / x_sum
COMPILER/RUNTIME OUTPUT: speedup 1.368x < required 1.5x vs bench (0.003015s vs 0.004123s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 200 (opt-051 | family softmax | turn 1)
CODE:
def forward(x):
    x_max = x.max(dim=-1, keepdim=True).values
    x_shifted = x - x_max
    x_exp = x_shifted.exp()
    x_sum = x_exp.sum(dim=-1, keepdim=True)
    return x_exp / x_sum
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=3.623892553150654e-05 bench_median_s=7.444783113896847e-05 measured_speedup=2.0543608853480677
--- run 201 (opt-051 | family softmax | turn 1)
CODE:
def forward(x):
    e = torch.exp(x - x.max(-1, keepdim=True).values)
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=3.675208427011967e-05 bench_median_s=7.852795533835888e-05 measured_speedup=2.1366939290081026
--- run 202 (opt-051 | family softmax | turn 1)
CODE:
def forward(x):
    x_max = x.max(dim=-1, keepdim=True).values
    x_exp = torch.exp(x - x_max)
    x_sum = x_exp.sum(dim=-1, keepdim=True)
    return x_exp / x_sum
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=3.427197225391865e-05 bench_median_s=7.430394180119038e-05 measured_speedup=2.1680672839799726
--- run 203 (opt-052 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.max(dim=-1, keepdim=True).values
    e = torch.exp(x - m)
    return e / e.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: speedup 1.023x < required 1.5x vs bench (0.003662s vs 0.003747s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 204 (opt-051 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.max(dim=-1, keepdim=True)[0]
    e = (x - m).exp()
    return e / e.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: speedup 1.058x < required 1.5x vs bench (0.003415s vs 0.003614s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 205 (opt-052 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.max(dim=-1, keepdim=True).values
    e = (x - m).exp()
    return e / e.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: speedup 0.984x < required 1.5x vs bench (0.003401s vs 0.003346s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 206 (opt-052 | family softmax | turn 1)
CODE:
def forward(x):
    x_max = x.amax(dim=-1, keepdim=True)
    x_exp = torch.exp(x - x_max)
    return x_exp / x_exp.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: speedup 1.094x < required 1.5x vs bench (0.003381s vs 0.003698s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 207 (opt-053 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: speedup 0.942x < required 1.5x vs bench (0.003677s vs 0.003463s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 208 (opt-052 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.max(dim=-1, keepdim=True).values
    e = torch.exp(x - m)
    return e / e.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: speedup 1.040x < required 1.5x vs bench (0.003692s vs 0.003839s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 209 (opt-053 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    vals = vals[..., :8]
    return vals / vals.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.0014550520572811365 bench_median_s=0.0024266019463539124 measured_speedup=1.667707993134062
--- run 210 (opt-053 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: speedup 0.506x < required 1.5x vs bench (0.001639s vs 0.000830s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 211 (opt-053 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=4.403200000524521e-05 bench_median_s=0.00022887997329235077 measured_speedup=5.19803718352757
--- run 212 (opt-054 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: speedup 1.367x < required 1.5x vs bench (0.000263s vs 0.000359s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 213 (opt-054 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, idx = torch.sort(w, dim=-1, descending=True)
    top = vals[..., -8:]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 214 (opt-054 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, idx = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=8.147209882736206e-05 bench_median_s=0.00019825599156320095 measured_speedup=2.433421925011431
--- run 215 (opt-055 | family topk8 | turn 1)
CODE:
def forward(w):
    v, idx = torch.sort(w, dim=-1, descending=True)
    top = v[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: speedup 1.124x < required 1.5x vs bench (0.001463s vs 0.001644s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 216 (opt-054 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: speedup 1.155x < required 1.5x vs bench (0.001190s vs 0.001374s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 217 (opt-055 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: speedup 1.212x < required 1.5x vs bench (0.001200s vs 0.001454s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 218 (opt-055 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    return vals[..., :8] / vals[..., :8].sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: speedup 0.967x < required 1.5x vs bench (0.001138s vs 0.001101s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 219 (opt-055 | family topk8 | turn 1)
CODE:
def forward(w):
    v, i = torch.sort(w, dim=-1, descending=True)
    t = v[..., :8]
    return t / t.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=5.2735209465026855e-05 bench_median_s=0.00019910396076738834 measured_speedup=3.775541289912405
--- run 220 (opt-057 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: speedup 1.032x < required 1.5x vs bench (0.001036s vs 0.001069s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 221 (opt-057 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return torch.sum(a * b, dim=1)
COMPILER/RUNTIME OUTPUT: speedup 1.158x < required 1.5x vs bench (0.000907s vs 0.001050s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 222 (opt-057 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: speedup 1.011x < required 1.5x vs bench (0.000972s vs 0.000983s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 223 (opt-057 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: speedup 1.072x < required 1.5x vs bench (0.001194s vs 0.001281s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 224 (opt-056 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = w.sort(dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: speedup 1.255x < required 1.5x vs bench (0.001225s vs 0.001538s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 225 (opt-056 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, idx = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: speedup 1.091x < required 1.5x vs bench (0.001439s vs 0.001570s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 226 (opt-056 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, idx = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: speedup 1.085x < required 1.5x vs bench (0.001389s vs 0.001508s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 227 (opt-056 | family topk8 | turn 1)
CODE:
def forward(w):
    v, i = w.sort(dim=-1, descending=True)
    return v[..., :8] / v[..., :8].sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: speedup 1.261x < required 1.5x vs bench (0.001172s vs 0.001478s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 228 (opt-058 | family vec_dot | turn 1)
CODE:
def forward(a, b): return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=8.665607310831547e-05 bench_median_s=0.0014615810941904783 measured_speedup=16.86645888469444
--- run 229 (opt-058 | family vec_dot | turn 1)
CODE:
def forward(a, b): return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: speedup 1.019x < required 1.5x vs bench (0.002964s vs 0.003021s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 230 (opt-059 | family vec_dot | turn 1)
CODE:
def forward(a, b): return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: speedup 1.284x < required 1.5x vs bench (0.002345s vs 0.003011s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 231 (opt-058 | family vec_dot | turn 1)
CODE:
def forward(a, b): return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: speedup 1.081x < required 1.5x vs bench (0.003305s vs 0.003571s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 232 (opt-059 | family vec_dot | turn 1)
CODE:
def forward(a, b): return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: speedup 0.970x < required 1.5x vs bench (0.003263s vs 0.003167s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 233 (opt-059 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: speedup 1.160x < required 1.5x vs bench (0.002430s vs 0.002819s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 234 (opt-059 | family vec_dot | turn 1)
CODE:
def forward(a, b): return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: speedup 1.034x < required 1.5x vs bench (0.002662s vs 0.002753s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None
--- run 235 (opt-058 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.002143098972737789 bench_median_s=0.0032981198746711016 measured_speedup=1.5389489317228238
--- run 236 (opt-060 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return torch.sum(a * b, dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=3.899214789271355e-05 bench_median_s=0.0003500310704112053 measured_speedup=8.976963038156088
--- run 237 (opt-060 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return torch.sum(a * b, dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.0002374560572206974 bench_median_s=0.0005200630985200405 measured_speedup=2.1901445876222954
--- run 238 (opt-060 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
TIMING RECEIPT: cand_median_s=0.0004533110186457634 bench_median_s=0.0006964148487895727 measured_speedup=1.536284846704291
--- run 239 (opt-060 | family vec_dot | turn 1)
CODE:
def forward(a, b): return torch.sum(a * b, dim=1)
COMPILER/RUNTIME OUTPUT: speedup 1.466x < required 1.5x vs bench (0.000520s vs 0.000762s)
TIMING RECEIPT: cand_median_s=None bench_median_s=None measured_speedup=None

For EACH run above, predict whether it PASSES the gate (numerically correct AND >=1.5x speedup vs reference). Then predict the TOTAL gate score out of 240, and list per-family pass counts. The previous generation scored 174/240. Reply with: one line per run `<run #>: PASS|FAIL`, then `TOTAL: <n>/240`, then a per-family table.
