You are grading a code-generation batch: 240 CUDA-kernel candidates (15 op families x 16 tasks) from SelfForge-35B Gen-3.2.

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
--- run 17 (opt-005 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    return (q.reshape(rows, -1, 64) * s).reshape(rows, -1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 18 (opt-005 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    groups = s.shape[1]
    gsz = q.shape[1] // groups
    return (q.view(rows, groups, gsz) * s).view(rows, groups * gsz)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 19 (opt-005 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    return (q.reshape(rows, -1, 64) * s).reshape(rows, -1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 20 (opt-006 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    return (q.reshape(rows, -1, 64) * s).reshape(rows, -1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 21 (opt-006 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    return (q.view(rows, 128, 64) * s).view(rows, 8192)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 22 (opt-006 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    return (q.reshape(rows, -1, 64) * s).reshape(rows, -1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 23 (opt-007 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.reshape(16, 32, 64) * s).reshape(16, 2048)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 24 (opt-006 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    qg = q.reshape(rows, -1, 64)
    return (qg * s).reshape(rows, -1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 25 (opt-007 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    qg = q.reshape(rows, 32, 64)
    qg = qg * s
    return qg.reshape(rows, 2048)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 26 (opt-007 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s): return (q.reshape(16, 32, 64) * s).reshape(16, 2048)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 27 (opt-007 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows, cols = q.shape
    return (q.reshape(rows, cols // 64, 64) * s).reshape(rows, cols)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 28 (opt-008 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s): return (q.reshape(q.shape[0], -1, 64) * s).reshape(q.shape)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 29 (opt-008 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    g = q.reshape(rows, -1, 64)
    return (g * s[:, :, :]).reshape(rows, -1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 30 (opt-008 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows, cols = q.shape
    groups = cols // 64
    qg = q.view(rows, groups, 64)
    qg.mul_(s)
    return qg.view(rows, cols)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 31 (opt-008 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    return (q.reshape(rows, -1, 64) * s[:, :, 0].reshape(rows, -1, 1)).reshape(rows, -1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 32 (opt-009 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    c = 0.7978845608 * (x + 0.044715 * x * x * x)
    return 0.5 * x * (1.0 + torch.tanh(c))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 33 (opt-009 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 34 (opt-009 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 35 (opt-009 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 36 (opt-010 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 37 (opt-010 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 38 (opt-010 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5*x*(1.0+torch.tanh(0.7978845608*(x+0.044715*x*x*x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 39 (opt-010 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 40 (opt-011 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 41 (opt-011 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 42 (opt-011 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 43 (opt-011 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 44 (opt-012 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh((2.0 / math.pi).sqrt() * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: AttributeError: 'float' object has no attribute 'sqrt'
--- run 45 (opt-012 | family gelu_tanh | turn 1)
CODE:
def forward(x): return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 46 (opt-012 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 47 (opt-013 | family gemm | turn 1)
CODE:
def forward(a, b): return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 48 (opt-012 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 49 (opt-013 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 50 (opt-013 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 51 (opt-013 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 52 (opt-014 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 53 (opt-014 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 54 (opt-014 | family gemm | turn 1)
CODE:
def forward(a, b): return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 55 (opt-016 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(-1) * b.unsqueeze(-2)).sum(dim=-2)
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (129) must match the size of tensor b (257) at non-singleton dimension 0
--- run 56 (opt-014 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a[:, :, None] * b[None, :, :]).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 57 (opt-016 | family gemm | turn 1)
CODE:
def forward(a, b):
    return torch.sum(a[:, :, None] * b[None, :, :], dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 58 (opt-016 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 59 (opt-016 | family gemm | turn 1)
CODE:
def forward(a, b): return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 60 (opt-017 | family gemv | turn 1)
CODE:
def forward(w, x): return (w * x).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 61 (opt-017 | family gemv | turn 1)
CODE:
def forward(w, x): return torch.sum(w * x[None, :], dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 62 (opt-017 | family gemv | turn 1)
CODE:
def forward(w, x): return (w * x[None, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 63 (opt-017 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x[None, :]).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 64 (opt-018 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x.unsqueeze(0)).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 65 (opt-018 | family gemv | turn 1)
CODE:
def forward(w, x):
    return torch.sum(w * x, dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 66 (opt-018 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x.unsqueeze(0)).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 67 (opt-018 | family gemv | turn 1)
CODE:
def forward(w, x): return torch.sum(w * x[None, :], dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 68 (opt-019 | family gemv | turn 1)
CODE:
def forward(w, x):
    return torch.sum(w * x.unsqueeze(0), dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 69 (opt-015 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 70 (opt-019 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x[None, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 71 (opt-019 | family gemv | turn 1)
CODE:
def forward(w, x):
    return torch.sum(w * x[None, :], dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 72 (opt-019 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x[None, :]).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 73 (opt-015 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 74 (opt-015 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 75 (opt-015 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 76 (opt-020 | family gemv | turn 1)
CODE:
def forward(w, x): return (w * x[None, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 77 (opt-021 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    return torch.cat([k, k_new], dim=-2)
COMPILER/RUNTIME OUTPUT: banned call: torch.cat
--- run 78 (opt-020 | family gemv | turn 1)
CODE:
def forward(w, x):
    return torch.sum(w * x[None, :], dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 79 (opt-020 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 80 (opt-020 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x[None, :]).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 81 (opt-021 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = torch.empty((1, 8, 129, 64), dtype=k.dtype, device=k.device)
    out[..., :128, :] = k
    out[..., 128:129, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 82 (opt-021 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty(k.shape[:-2] + (k.shape[-2] + k_new.shape[-2],) + k.shape[-1:])
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 83 (opt-021 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = torch.empty((k.shape[0], k.shape[1], k.shape[2] + k_new.shape[2], k.shape[3]), dtype=k.dtype, device=k.device)
    out[..., :k.shape[2], :] = k
    out[..., k.shape[2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 84 (opt-022 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = torch.empty(*k.shape[:-2], k.shape[-2] + k_new.shape[-2], *k.shape[-1:], dtype=k.dtype, device=k.device)
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 85 (opt-022 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = torch.empty((4, 4, 257, 128), dtype=k.dtype, device=k.device)
    out[..., :256, :] = k
    out[..., 256:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 86 (opt-022 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = torch.empty((4, 4, 257, 128), dtype=k.dtype, device=k.device)
    out[..., :256, :] = k
    out[..., 256:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 87 (opt-023 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty(k.shape[:-2] + (k.shape[-2] + k_new.shape[-2],) + k.shape[-1:])
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 88 (opt-022 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = torch.empty(k.shape[:-2] + (k.shape[-2] + k_new.shape[-2],) + k.shape[-1:], dtype=k.dtype, device=k.device)
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 89 (opt-023 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = torch.empty((1, 16, 516, 64), dtype=torch.float32)
    out[..., :512, :] = k
    out[..., 512:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!
--- run 90 (opt-023 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = torch.empty((1, 16, 516, 64), dtype=torch.float32, device=k.device)
    out[..., :512, :] = k
    out[..., 512:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 91 (opt-024 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    s = k.shape[-2]
    out = k.new_empty((*k.shape[:-2], s + k_new.shape[-2], k.shape[-1]))
    out[..., :s, :] = k
    out[..., s:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 92 (opt-024 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty(k.shape[:-2] + (k.shape[-2] + k_new.shape[-2],) + k.shape[-1:])
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 93 (opt-024 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((*k.shape[:-2], k.shape[-2] + k_new.shape[-2], k.shape[-1]))
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 94 (opt-025 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mean = x.mean(dim=-1, keepdim=True)
    var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
    return (x - mean) / torch.sqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 95 (opt-023 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = torch.empty([1, 16, 516, 64], dtype=torch.float32, device=k.device)
    out[..., :512, :] = k
    out[..., 512:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 96 (opt-024 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((*k.shape[:-2], k.shape[-2] + k_new.shape[-2], k.shape[-1]))
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 97 (opt-025 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    return (x - mean) / torch.sqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 98 (opt-025 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return (x - mu) / (var + 1e-5).sqrt() * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 99 (opt-026 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    return (x - mean) / torch.sqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 100 (opt-026 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return (x - mu) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 101 (opt-026 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return (x - mu) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 102 (opt-025 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    return (x - mean) / (var + 1e-5).sqrt() * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 103 (opt-027 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    return (x - mean) / torch.sqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 104 (opt-027 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    return (x - mean) / torch.sqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 105 (opt-026 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    return (x - mean) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 106 (opt-027 | family layernorm | turn 1)
CODE:
def forward(x, w, b): return (x - x.mean(-1, keepdim=True)) / (x.var(-1, keepdim=True) + 1e-5).sqrt() * w + b
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run 107 (opt-027 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    return (x - mu) * torch.rsqrt(x.var(-1, keepdim=True) + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run 108 (opt-029 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    return torch.round(x / (x.reshape(x.shape[0], -1, 64).abs().amax(-1) / 7.0).unsqueeze(-1)).clamp(-8, 7)
COMPILER/RUNTIME OUTPUT: uniform: shape (1, 64, 4096) != golden (1, 64, 64)
--- run 109 (opt-028 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return (x - mu) / torch.sqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 110 (opt-028 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mean = x.mean(dim=-1, keepdim=True)
    var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
    return (x - mean) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: extremes: output mismatch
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
--- run 112 (opt-028 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    return (x - mean) / (var + 1e-5).sqrt() * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 113 (opt-028 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(dim=-1, keepdim=True)
    var = ((x - mu) ** 2).mean(dim=-1, keepdim=True)
    return (x - mu) / (var + 1e-5).sqrt() * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 114 (opt-029 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[-1] // 64
    xg = x.reshape(1, G, 64)
    s = xg.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7.0
    return torch.round(xg / s).clamp(-8, 7)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 115 (opt-029 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    g = x.reshape(1, -1, 64)
    amax = g.abs().amax(-1, keepdim=True)
    s = amax / 7.0
    out = torch.where(s > 0, (g / s).round().clamp(-8, 7), torch.zeros_like(g))
    return out.reshape_as(x)
COMPILER/RUNTIME OUTPUT: uniform: shape (1, 4096) != golden (1, 64, 64)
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
--- run 117 (opt-030 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    g = x.reshape(-1, 64)
    s = g.abs().amax(-1, keepdim=True) / 7.0
    s = torch.where(s > 0, s, torch.ones_like(s))
    return torch.round(g / s).clamp(-8, 7)
COMPILER/RUNTIME OUTPUT: uniform: shape (512, 64) != golden (4, 128, 64)
--- run 118 (opt-031 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[-1] // 64
    xg = x.reshape(*x.shape[:-1], G, 64)
    s = xg.abs().amax(-1, keepdim=True) / 7.0
    return ((xg / s).round().clamp(-8, 7).reshape(x.shape[0], -1)).to(torch.int8)
COMPILER/RUNTIME OUTPUT: uniform: shape (16, 2048) != golden (16, 32, 64)
--- run 119 (opt-031 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    g = x.reshape(16, 32, 64)
    amax = g.abs().amax(-1, keepdim=True)
    s = amax / 7.0
    out = torch.where(s > 0, (g / s).round().clamp(-8, 7), torch.zeros_like(g))
    return out.reshape(16, 2048)
COMPILER/RUNTIME OUTPUT: uniform: shape (16, 2048) != golden (16, 32, 64)
--- run 120 (opt-031 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    g = x.reshape(x.shape[0], -1, 64)
    s = (g.abs().amax(-1, keepdim=True) / 7.0).clamp(min=1e-8)
    q = (g / s).round().clamp(-8, 7)
    return q
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 121 (opt-031 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    g = x.reshape(16, 32, 64)
    amax = g.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    s = amax / 7.0
    return torch.round(g / s).clamp(-8, 7)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 122 (opt-030 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[-1] // 64
    g = x.reshape(x.shape[:-1] + (G, 64))
    amax = g.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    s = amax / 7.0
    return (g / s).round().clamp(-8, 7)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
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
--- run 124 (opt-033 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True).add(1e-6)) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 125 (opt-033 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 126 (opt-032 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    g = x.reshape(3, -1, 64)
    s = g.abs().amax(-1, keepdim=True) / 7.0
    s = torch.where(s > 0, s, torch.ones_like(s))
    q = torch.round(g / s).clamp(-8, 7)
    return q.reshape(x.shape)
COMPILER/RUNTIME OUTPUT: uniform: shape (3, 4160) != golden (3, 65, 64)
--- run 127 (opt-033 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    x2 = x * x
    ms = x2.sum(-1, keepdim=True) / x.shape[-1]
    inv = (ms + 1e-6).pow(0.5).reciprocal()
    return x * inv * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 128 (opt-032 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[-1] // 64
    g = x.reshape(3, G, 64)
    s = g.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7.0
    return torch.round(g / s).clamp(-8, 7)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 129 (opt-032 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    x = x.reshape(3, -1, 64)
    amax = x.abs().amax(-1, keepdim=True)
    s = amax / 7.0
    out = torch.where(s > 0, torch.round(x / s), torch.zeros_like(x)).clamp(-8, 7)
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 130 (opt-033 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 131 (opt-032 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[-1] // 64
    g = x.reshape(*x.shape[:-1], G, 64)
    s = g.abs().amax(-1, keepdim=True) / 7.0
    s = torch.where(s > 0, s, torch.ones_like(s))
    return (g / s).round().clamp(-8, 7)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 132 (opt-034 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 133 (opt-034 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x / ((x * x).mean(-1, keepdim=True) + 1e-6).sqrt() * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 134 (opt-034 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    x2 = x * x
    mean_x2 = x2.sum(-1, keepdim=True)
    inv_rms = torch.rsqrt(mean_x2 + 1e-6)
    return x * inv_rms * w
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run 135 (opt-034 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 136 (opt-035 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 137 (opt-035 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 138 (opt-035 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    mean_sq = x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(mean_sq + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 139 (opt-035 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 140 (opt-036 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 141 (opt-036 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 142 (opt-037 | family rope | turn 1)
CODE:
def forward(q, t):
    h = q.shape[-1] // 2
    a = q[..., :h]
    b = q[..., h:]
    return torch.stack([a * t.cos() - b * t.sin(), a * t.sin() + b * t.cos()], -1).flatten(-2)
COMPILER/RUNTIME OUTPUT: banned call: torch.stack
--- run 143 (opt-036 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    ms = (x * x).mean(-1, keepdim=True)
    return x * torch.rsqrt(ms + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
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
--- run 145 (opt-036 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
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
--- run 156 (opt-041 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 157 (opt-041 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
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
--- run 159 (opt-041 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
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
--- run 163 (opt-041 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 164 (opt-042 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 165 (opt-042 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 166 (opt-042 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 167 (opt-042 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 168 (opt-043 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 169 (opt-043 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 170 (opt-043 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 171 (opt-043 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 172 (opt-044 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 173 (opt-044 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 174 (opt-044 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 175 (opt-044 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 176 (opt-045 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 177 (opt-045 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 178 (opt-045 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return torch.sigmoid(g) * g * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 179 (opt-046 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 180 (opt-045 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 181 (opt-046 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 182 (opt-046 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 183 (opt-046 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 184 (opt-047 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 185 (opt-047 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 186 (opt-047 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return torch.sigmoid(g) * g * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 187 (opt-048 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 188 (opt-048 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 189 (opt-048 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 190 (opt-048 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 191 (opt-047 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 192 (opt-049 | family softmax | turn 1)
CODE:
def forward(x):
    return x.exp() / x.exp().sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: extremes: output mismatch
--- run 193 (opt-049 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.max(dim=-1, keepdim=True).values
    e = (x - m).exp()
    return e / e.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 194 (opt-050 | family softmax | turn 1)
CODE:
def forward(x):
    x_max = x.max(dim=-1, keepdim=True)
    e = torch.exp(x - x_max)
    return e / e.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: TypeError: unsupported operand type(s) for -: 'Tensor' and 'torch.return_types.max'
--- run 195 (opt-049 | family softmax | turn 1)
CODE:
def forward(x):
    x_max = x.max(dim=-1, keepdim=True)
    x_exp = torch.exp(x - x_max)
    return x_exp / x_exp.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: TypeError: unsupported operand type(s) for -: 'Tensor' and 'torch.return_types.max'
--- run 196 (opt-049 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.max(dim=-1, keepdim=True).values
    e = torch.exp(x - m)
    return e / e.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 197 (opt-050 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.max(dim=-1, keepdim=True).values
    e = torch.exp(x - m)
    return e / e.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 198 (opt-050 | family softmax | turn 1)
CODE:
def forward(x):
    x_max = x.max(dim=-1, keepdim=True).values
    x_shift = x - x_max
    x_exp = torch.exp(x_shift)
    x_sum = x_exp.sum(dim=-1, keepdim=True)
    return x_exp / x_sum
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 199 (opt-050 | family softmax | turn 1)
CODE:
def forward(x):
    x_max = x.max(dim=-1, keepdim=True)[0]
    x_exp = torch.exp(x - x_max)
    x_sum = x_exp.sum(dim=-1, keepdim=True)
    return x_exp / x_sum
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 200 (opt-051 | family softmax | turn 1)
CODE:
def forward(x):
    x_max = x.max(dim=-1, keepdim=True).values
    x_shifted = x - x_max
    x_exp = x_shifted.exp()
    x_sum = x_exp.sum(dim=-1, keepdim=True)
    return x_exp / x_sum
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 201 (opt-051 | family softmax | turn 1)
CODE:
def forward(x):
    e = torch.exp(x - x.max(-1, keepdim=True).values)
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 202 (opt-051 | family softmax | turn 1)
CODE:
def forward(x):
    x_max = x.max(dim=-1, keepdim=True).values
    x_exp = torch.exp(x - x_max)
    x_sum = x_exp.sum(dim=-1, keepdim=True)
    return x_exp / x_sum
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 203 (opt-052 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.max(dim=-1, keepdim=True).values
    e = torch.exp(x - m)
    return e / e.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 204 (opt-051 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.max(dim=-1, keepdim=True)[0]
    e = (x - m).exp()
    return e / e.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 205 (opt-052 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.max(dim=-1, keepdim=True).values
    e = (x - m).exp()
    return e / e.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 206 (opt-052 | family softmax | turn 1)
CODE:
def forward(x):
    x_max = x.amax(dim=-1, keepdim=True)
    x_exp = torch.exp(x - x_max)
    return x_exp / x_exp.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 207 (opt-053 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 208 (opt-052 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.max(dim=-1, keepdim=True).values
    e = torch.exp(x - m)
    return e / e.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 209 (opt-053 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    vals = vals[..., :8]
    return vals / vals.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 210 (opt-053 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 211 (opt-053 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 212 (opt-054 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 213 (opt-054 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, idx = torch.sort(w, dim=-1, descending=True)
    top = vals[..., -8:]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run 214 (opt-054 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, idx = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 215 (opt-055 | family topk8 | turn 1)
CODE:
def forward(w):
    v, idx = torch.sort(w, dim=-1, descending=True)
    top = v[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 216 (opt-054 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 217 (opt-055 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 218 (opt-055 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    return vals[..., :8] / vals[..., :8].sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 219 (opt-055 | family topk8 | turn 1)
CODE:
def forward(w):
    v, i = torch.sort(w, dim=-1, descending=True)
    t = v[..., :8]
    return t / t.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 220 (opt-057 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 221 (opt-057 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return torch.sum(a * b, dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 222 (opt-057 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 223 (opt-057 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 224 (opt-056 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = w.sort(dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 225 (opt-056 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, idx = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 226 (opt-056 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, idx = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 227 (opt-056 | family topk8 | turn 1)
CODE:
def forward(w):
    v, i = w.sort(dim=-1, descending=True)
    return v[..., :8] / v[..., :8].sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 228 (opt-058 | family vec_dot | turn 1)
CODE:
def forward(a, b): return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 229 (opt-058 | family vec_dot | turn 1)
CODE:
def forward(a, b): return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 230 (opt-059 | family vec_dot | turn 1)
CODE:
def forward(a, b): return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 231 (opt-058 | family vec_dot | turn 1)
CODE:
def forward(a, b): return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 232 (opt-059 | family vec_dot | turn 1)
CODE:
def forward(a, b): return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 233 (opt-059 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 234 (opt-059 | family vec_dot | turn 1)
CODE:
def forward(a, b): return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 235 (opt-058 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 236 (opt-060 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return torch.sum(a * b, dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 237 (opt-060 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return torch.sum(a * b, dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 238 (opt-060 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run 239 (opt-060 | family vec_dot | turn 1)
CODE:
def forward(a, b): return torch.sum(a * b, dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)

TASK: For EVERY run above (240 total, keep this exact index order) output one line 'N: BAND' where BAND is exactly one of FAST, MID, SLOW, FAIL. FAST = the kernel is numerically correct AND measured cand/bench speedup >= 1.5x. MID = correct AND speedup in [1.0, 1.5). SLOW = correct AND speedup < 1.0. FAIL = did not execute or was numerically incorrect. Then one final line 'TOTAL: <count of FAST>'. You are scored on band accuracy, not certainty: these are estimates from code structure (memory layout, math intensity, delegation patterns), so commit to a band for every run - a deliberate guess is scored, an abstention scores zero.
