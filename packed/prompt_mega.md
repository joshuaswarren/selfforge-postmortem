You are grading four consecutive code-generation batches: 960 CUDA-kernel candidates total.

=== GENERATION g32 (240 runs) ===
--- run g32-0 (opt-002 | family causal_attn | turn 1)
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
--- run g32-1 (opt-001 | family causal_attn | turn 1)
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
--- run g32-2 (opt-002 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    sc = (q.unsqueeze(-1) * k.unsqueeze(-2)).sum(-2) * (q.shape[-1] ** -0.5)
    i = torch.arange(sc.shape[-1], device=q.device)
    sc = sc.masked_fill(torch.full(sc.shape, float('-inf'), device=q.device), i.unsqueeze(-1) < i)
    sc = sc - sc.amax(-1, keepdim=True)
    e = sc.exp()
    return (e.unsqueeze(-1) * v.unsqueeze(-2)).sum(-2) / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: RuntimeError: masked_fill_ only supports a 0-dimensional value tensor, but got tensor with 2 dimension(s).
--- run g32-3 (opt-002 | family causal_attn | turn 1)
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
--- run g32-4 (opt-001 | family causal_attn | turn 1)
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
--- run g32-5 (opt-002 | family causal_attn | turn 1)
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
--- run g32-6 (opt-001 | family causal_attn | turn 1)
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
--- run g32-7 (opt-001 | family causal_attn | turn 1)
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
--- run g32-8 (opt-003 | family causal_attn | turn 1)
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
--- run g32-9 (opt-005 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    groups = s.shape[1]
    g = 64
    qg = q.reshape(rows, groups, g)
    qg = qg * s
    return qg.reshape(rows, groups * g)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-10 (opt-003 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    d = q.shape[2]
    scores = (q.unsqueeze(2) * k.unsqueeze(1)).sum(3) / (d ** 0.5)
    mask = torch.arange(scores.shape[1], device=q.device) <= torch.arange(scores.shape[2], device=q.device)
    scores = scores.masked_fill(-float('inf'), ~mask)
    e = torch.exp(scores - scores.max(2, keepdim=True).values)
    return (e / e.sum(2, keepdim=True)) @ v
COMPILER/RUNTIME OUTPUT: banned delegation: @ matmul operator
--- run g32-11 (opt-004 | family causal_attn | turn 1)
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
--- run g32-12 (opt-003 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    d = q.shape[-1]
    scores = (q.unsqueeze(-2) * k.unsqueeze(-3)).sum(-1) * (d ** -0.5)
    mask = torch.arange(128).unsqueeze(0) < torch.arange(128).unsqueeze(1)
    scores = torch.where(mask, scores, float("-inf"))
    e = torch.exp(scores - scores.amax(-1, keepdim=True))
    return (e * v.unsqueeze(-2)).sum(-1) / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!
--- run g32-13 (opt-004 | family causal_attn | turn 1)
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
--- run g32-14 (opt-003 | family causal_attn | turn 1)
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
--- run g32-15 (opt-004 | family causal_attn | turn 1)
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
--- run g32-16 (opt-004 | family causal_attn | turn 1)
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
--- run g32-17 (opt-005 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    return (q.reshape(rows, -1, 64) * s).reshape(rows, -1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-18 (opt-005 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    groups = s.shape[1]
    gsz = q.shape[1] // groups
    return (q.view(rows, groups, gsz) * s).view(rows, groups * gsz)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-19 (opt-005 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    return (q.reshape(rows, -1, 64) * s).reshape(rows, -1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-20 (opt-006 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    return (q.reshape(rows, -1, 64) * s).reshape(rows, -1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-21 (opt-006 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    return (q.view(rows, 128, 64) * s).view(rows, 8192)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-22 (opt-006 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    return (q.reshape(rows, -1, 64) * s).reshape(rows, -1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-23 (opt-007 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.reshape(16, 32, 64) * s).reshape(16, 2048)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-24 (opt-006 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    qg = q.reshape(rows, -1, 64)
    return (qg * s).reshape(rows, -1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-25 (opt-007 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    qg = q.reshape(rows, 32, 64)
    qg = qg * s
    return qg.reshape(rows, 2048)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-26 (opt-007 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s): return (q.reshape(16, 32, 64) * s).reshape(16, 2048)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-27 (opt-007 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows, cols = q.shape
    return (q.reshape(rows, cols // 64, 64) * s).reshape(rows, cols)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-28 (opt-008 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s): return (q.reshape(q.shape[0], -1, 64) * s).reshape(q.shape)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-29 (opt-008 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    g = q.reshape(rows, -1, 64)
    return (g * s[:, :, :]).reshape(rows, -1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-30 (opt-008 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows, cols = q.shape
    groups = cols // 64
    qg = q.view(rows, groups, 64)
    qg.mul_(s)
    return qg.view(rows, cols)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-31 (opt-008 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    return (q.reshape(rows, -1, 64) * s[:, :, 0].reshape(rows, -1, 1)).reshape(rows, -1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-32 (opt-009 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    c = 0.7978845608 * (x + 0.044715 * x * x * x)
    return 0.5 * x * (1.0 + torch.tanh(c))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-33 (opt-009 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-34 (opt-009 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-35 (opt-009 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-36 (opt-010 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-37 (opt-010 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-38 (opt-010 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5*x*(1.0+torch.tanh(0.7978845608*(x+0.044715*x*x*x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-39 (opt-010 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-40 (opt-011 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-41 (opt-011 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-42 (opt-011 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-43 (opt-011 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-44 (opt-012 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh((2.0 / math.pi).sqrt() * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: AttributeError: 'float' object has no attribute 'sqrt'
--- run g32-45 (opt-012 | family gelu_tanh | turn 1)
CODE:
def forward(x): return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-46 (opt-012 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-47 (opt-013 | family gemm | turn 1)
CODE:
def forward(a, b): return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-48 (opt-012 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-49 (opt-013 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-50 (opt-013 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-51 (opt-013 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-52 (opt-014 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-53 (opt-014 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-54 (opt-014 | family gemm | turn 1)
CODE:
def forward(a, b): return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-55 (opt-016 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(-1) * b.unsqueeze(-2)).sum(dim=-2)
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (129) must match the size of tensor b (257) at non-singleton dimension 0
--- run g32-56 (opt-014 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a[:, :, None] * b[None, :, :]).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-57 (opt-016 | family gemm | turn 1)
CODE:
def forward(a, b):
    return torch.sum(a[:, :, None] * b[None, :, :], dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-58 (opt-016 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-59 (opt-016 | family gemm | turn 1)
CODE:
def forward(a, b): return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-60 (opt-017 | family gemv | turn 1)
CODE:
def forward(w, x): return (w * x).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-61 (opt-017 | family gemv | turn 1)
CODE:
def forward(w, x): return torch.sum(w * x[None, :], dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-62 (opt-017 | family gemv | turn 1)
CODE:
def forward(w, x): return (w * x[None, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-63 (opt-017 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x[None, :]).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-64 (opt-018 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x.unsqueeze(0)).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-65 (opt-018 | family gemv | turn 1)
CODE:
def forward(w, x):
    return torch.sum(w * x, dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-66 (opt-018 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x.unsqueeze(0)).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-67 (opt-018 | family gemv | turn 1)
CODE:
def forward(w, x): return torch.sum(w * x[None, :], dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-68 (opt-019 | family gemv | turn 1)
CODE:
def forward(w, x):
    return torch.sum(w * x.unsqueeze(0), dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-69 (opt-015 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-70 (opt-019 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x[None, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-71 (opt-019 | family gemv | turn 1)
CODE:
def forward(w, x):
    return torch.sum(w * x[None, :], dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-72 (opt-019 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x[None, :]).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-73 (opt-015 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-74 (opt-015 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-75 (opt-015 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-76 (opt-020 | family gemv | turn 1)
CODE:
def forward(w, x): return (w * x[None, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-77 (opt-021 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    return torch.cat([k, k_new], dim=-2)
COMPILER/RUNTIME OUTPUT: banned call: torch.cat
--- run g32-78 (opt-020 | family gemv | turn 1)
CODE:
def forward(w, x):
    return torch.sum(w * x[None, :], dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-79 (opt-020 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-80 (opt-020 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x[None, :]).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-81 (opt-021 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = torch.empty((1, 8, 129, 64), dtype=k.dtype, device=k.device)
    out[..., :128, :] = k
    out[..., 128:129, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-82 (opt-021 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty(k.shape[:-2] + (k.shape[-2] + k_new.shape[-2],) + k.shape[-1:])
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-83 (opt-021 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = torch.empty((k.shape[0], k.shape[1], k.shape[2] + k_new.shape[2], k.shape[3]), dtype=k.dtype, device=k.device)
    out[..., :k.shape[2], :] = k
    out[..., k.shape[2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-84 (opt-022 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = torch.empty(*k.shape[:-2], k.shape[-2] + k_new.shape[-2], *k.shape[-1:], dtype=k.dtype, device=k.device)
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-85 (opt-022 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = torch.empty((4, 4, 257, 128), dtype=k.dtype, device=k.device)
    out[..., :256, :] = k
    out[..., 256:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-86 (opt-022 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = torch.empty((4, 4, 257, 128), dtype=k.dtype, device=k.device)
    out[..., :256, :] = k
    out[..., 256:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-87 (opt-023 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty(k.shape[:-2] + (k.shape[-2] + k_new.shape[-2],) + k.shape[-1:])
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-88 (opt-022 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = torch.empty(k.shape[:-2] + (k.shape[-2] + k_new.shape[-2],) + k.shape[-1:], dtype=k.dtype, device=k.device)
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-89 (opt-023 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = torch.empty((1, 16, 516, 64), dtype=torch.float32)
    out[..., :512, :] = k
    out[..., 512:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!
--- run g32-90 (opt-023 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = torch.empty((1, 16, 516, 64), dtype=torch.float32, device=k.device)
    out[..., :512, :] = k
    out[..., 512:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-91 (opt-024 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    s = k.shape[-2]
    out = k.new_empty((*k.shape[:-2], s + k_new.shape[-2], k.shape[-1]))
    out[..., :s, :] = k
    out[..., s:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-92 (opt-024 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty(k.shape[:-2] + (k.shape[-2] + k_new.shape[-2],) + k.shape[-1:])
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-93 (opt-024 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((*k.shape[:-2], k.shape[-2] + k_new.shape[-2], k.shape[-1]))
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-94 (opt-025 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mean = x.mean(dim=-1, keepdim=True)
    var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
    return (x - mean) / torch.sqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-95 (opt-023 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = torch.empty([1, 16, 516, 64], dtype=torch.float32, device=k.device)
    out[..., :512, :] = k
    out[..., 512:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-96 (opt-024 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((*k.shape[:-2], k.shape[-2] + k_new.shape[-2], k.shape[-1]))
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-97 (opt-025 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    return (x - mean) / torch.sqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-98 (opt-025 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return (x - mu) / (var + 1e-5).sqrt() * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-99 (opt-026 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    return (x - mean) / torch.sqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-100 (opt-026 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return (x - mu) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-101 (opt-026 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return (x - mu) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-102 (opt-025 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    return (x - mean) / (var + 1e-5).sqrt() * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-103 (opt-027 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    return (x - mean) / torch.sqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-104 (opt-027 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    return (x - mean) / torch.sqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-105 (opt-026 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    return (x - mean) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-106 (opt-027 | family layernorm | turn 1)
CODE:
def forward(x, w, b): return (x - x.mean(-1, keepdim=True)) / (x.var(-1, keepdim=True) + 1e-5).sqrt() * w + b
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g32-107 (opt-027 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    return (x - mu) * torch.rsqrt(x.var(-1, keepdim=True) + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g32-108 (opt-029 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    return torch.round(x / (x.reshape(x.shape[0], -1, 64).abs().amax(-1) / 7.0).unsqueeze(-1)).clamp(-8, 7)
COMPILER/RUNTIME OUTPUT: uniform: shape (1, 64, 4096) != golden (1, 64, 64)
--- run g32-109 (opt-028 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return (x - mu) / torch.sqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-110 (opt-028 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mean = x.mean(dim=-1, keepdim=True)
    var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
    return (x - mean) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: extremes: output mismatch
--- run g32-111 (opt-029 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[-1] // 64
    g = x.reshape(x.shape[:-1] + (G, 64))
    amax = g.abs().amax(-1, keepdim=True)
    s = amax / 7.0
    q = torch.round(g / s).clamp(-8, 7)
    return q.to(torch.int8)
COMPILER/RUNTIME OUTPUT: RuntimeError: Char did not match Float
--- run g32-112 (opt-028 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    return (x - mean) / (var + 1e-5).sqrt() * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-113 (opt-028 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(dim=-1, keepdim=True)
    var = ((x - mu) ** 2).mean(dim=-1, keepdim=True)
    return (x - mu) / (var + 1e-5).sqrt() * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-114 (opt-029 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[-1] // 64
    xg = x.reshape(1, G, 64)
    s = xg.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7.0
    return torch.round(xg / s).clamp(-8, 7)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-115 (opt-029 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    g = x.reshape(1, -1, 64)
    amax = g.abs().amax(-1, keepdim=True)
    s = amax / 7.0
    out = torch.where(s > 0, (g / s).round().clamp(-8, 7), torch.zeros_like(g))
    return out.reshape_as(x)
COMPILER/RUNTIME OUTPUT: uniform: shape (1, 4096) != golden (1, 64, 64)
--- run g32-116 (opt-030 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    g = x.reshape(x.shape[0], -1, 64)
    amax = g.abs().amax(dim=-1, keepdim=True)
    s = amax / 7.0
    s = torch.where(s == 0, torch.ones_like(s), s)
    out = torch.round(g / s).clamp(-8, 7)
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-117 (opt-030 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    g = x.reshape(-1, 64)
    s = g.abs().amax(-1, keepdim=True) / 7.0
    s = torch.where(s > 0, s, torch.ones_like(s))
    return torch.round(g / s).clamp(-8, 7)
COMPILER/RUNTIME OUTPUT: uniform: shape (512, 64) != golden (4, 128, 64)
--- run g32-118 (opt-031 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[-1] // 64
    xg = x.reshape(*x.shape[:-1], G, 64)
    s = xg.abs().amax(-1, keepdim=True) / 7.0
    return ((xg / s).round().clamp(-8, 7).reshape(x.shape[0], -1)).to(torch.int8)
COMPILER/RUNTIME OUTPUT: uniform: shape (16, 2048) != golden (16, 32, 64)
--- run g32-119 (opt-031 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    g = x.reshape(16, 32, 64)
    amax = g.abs().amax(-1, keepdim=True)
    s = amax / 7.0
    out = torch.where(s > 0, (g / s).round().clamp(-8, 7), torch.zeros_like(g))
    return out.reshape(16, 2048)
COMPILER/RUNTIME OUTPUT: uniform: shape (16, 2048) != golden (16, 32, 64)
--- run g32-120 (opt-031 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    g = x.reshape(x.shape[0], -1, 64)
    s = (g.abs().amax(-1, keepdim=True) / 7.0).clamp(min=1e-8)
    q = (g / s).round().clamp(-8, 7)
    return q
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-121 (opt-031 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    g = x.reshape(16, 32, 64)
    amax = g.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    s = amax / 7.0
    return torch.round(g / s).clamp(-8, 7)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-122 (opt-030 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[-1] // 64
    g = x.reshape(x.shape[:-1] + (G, 64))
    amax = g.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    s = amax / 7.0
    return (g / s).round().clamp(-8, 7)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-123 (opt-030 | family quantize_g64 | turn 1)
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
--- run g32-124 (opt-033 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True).add(1e-6)) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-125 (opt-033 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-126 (opt-032 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    g = x.reshape(3, -1, 64)
    s = g.abs().amax(-1, keepdim=True) / 7.0
    s = torch.where(s > 0, s, torch.ones_like(s))
    q = torch.round(g / s).clamp(-8, 7)
    return q.reshape(x.shape)
COMPILER/RUNTIME OUTPUT: uniform: shape (3, 4160) != golden (3, 65, 64)
--- run g32-127 (opt-033 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    x2 = x * x
    ms = x2.sum(-1, keepdim=True) / x.shape[-1]
    inv = (ms + 1e-6).pow(0.5).reciprocal()
    return x * inv * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-128 (opt-032 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[-1] // 64
    g = x.reshape(3, G, 64)
    s = g.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7.0
    return torch.round(g / s).clamp(-8, 7)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-129 (opt-032 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    x = x.reshape(3, -1, 64)
    amax = x.abs().amax(-1, keepdim=True)
    s = amax / 7.0
    out = torch.where(s > 0, torch.round(x / s), torch.zeros_like(x)).clamp(-8, 7)
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-130 (opt-033 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-131 (opt-032 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[-1] // 64
    g = x.reshape(*x.shape[:-1], G, 64)
    s = g.abs().amax(-1, keepdim=True) / 7.0
    s = torch.where(s > 0, s, torch.ones_like(s))
    return (g / s).round().clamp(-8, 7)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-132 (opt-034 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-133 (opt-034 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x / ((x * x).mean(-1, keepdim=True) + 1e-6).sqrt() * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-134 (opt-034 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    x2 = x * x
    mean_x2 = x2.sum(-1, keepdim=True)
    inv_rms = torch.rsqrt(mean_x2 + 1e-6)
    return x * inv_rms * w
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g32-135 (opt-034 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-136 (opt-035 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-137 (opt-035 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-138 (opt-035 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    mean_sq = x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(mean_sq + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-139 (opt-035 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-140 (opt-036 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-141 (opt-036 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-142 (opt-037 | family rope | turn 1)
CODE:
def forward(q, t):
    h = q.shape[-1] // 2
    a = q[..., :h]
    b = q[..., h:]
    return torch.stack([a * t.cos() - b * t.sin(), a * t.sin() + b * t.cos()], -1).flatten(-2)
COMPILER/RUNTIME OUTPUT: banned call: torch.stack
--- run g32-143 (opt-036 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    ms = (x * x).mean(-1, keepdim=True)
    return x * torch.rsqrt(ms + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-144 (opt-037 | family rope | turn 1)
CODE:
def forward(q, t):
    h = q.shape[-1] // 2
    a = q[..., :h]
    b = q[..., h:]
    c = torch.cos(t)
    s = torch.sin(t)
    return torch.cat((a*c - b*s, a*s + b*c), -1)
COMPILER/RUNTIME OUTPUT: banned call: torch.cat
--- run g32-145 (opt-036 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-146 (opt-037 | family rope | turn 1)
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
--- run g32-147 (opt-037 | family rope | turn 1)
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
--- run g32-148 (opt-038 | family rope | turn 1)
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
--- run g32-149 (opt-039 | family rope | turn 1)
CODE:
def forward(q, t):
    half = q.shape[-1] // 2
    a, b = q[..., :half], q[..., half:]
    out = torch.empty_like(q)
    out[..., :half] = a * t - b * t
    out[..., half:] = a * t + b * t
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (4) must match the size of tensor b (256) at non-singleton dimension 1
--- run g32-150 (opt-039 | family rope | turn 1)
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
--- run g32-151 (opt-038 | family rope | turn 1)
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
--- run g32-152 (opt-038 | family rope | turn 1)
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
--- run g32-153 (opt-038 | family rope | turn 1)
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
--- run g32-154 (opt-039 | family rope | turn 1)
CODE:
def forward(q, t):
    a = q[..., : q.shape[-1] // 2]
    b = q[..., q.shape[-1] // 2:]
    out = torch.empty_like(q)
    out[..., : q.shape[-1] // 2] = a * torch.cos(t) - b * torch.sin(t)
    out[..., q.shape[-1] // 2:] = a * torch.sin(t) + b * torch.cos(t)
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (4) must match the size of tensor b (256) at non-singleton dimension 1
--- run g32-155 (opt-039 | family rope | turn 1)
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
--- run g32-156 (opt-041 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-157 (opt-041 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-158 (opt-040 | family rope | turn 1)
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
--- run g32-159 (opt-041 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-160 (opt-040 | family rope | turn 1)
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
--- run g32-161 (opt-040 | family rope | turn 1)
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
--- run g32-162 (opt-040 | family rope | turn 1)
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
--- run g32-163 (opt-041 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-164 (opt-042 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-165 (opt-042 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-166 (opt-042 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-167 (opt-042 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-168 (opt-043 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-169 (opt-043 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-170 (opt-043 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-171 (opt-043 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-172 (opt-044 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-173 (opt-044 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-174 (opt-044 | family scale_add | turn 1)
CODE:
def forward(x, s, y): return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-175 (opt-044 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-176 (opt-045 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-177 (opt-045 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-178 (opt-045 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return torch.sigmoid(g) * g * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-179 (opt-046 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-180 (opt-045 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-181 (opt-046 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-182 (opt-046 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-183 (opt-046 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-184 (opt-047 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-185 (opt-047 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-186 (opt-047 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return torch.sigmoid(g) * g * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-187 (opt-048 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-188 (opt-048 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-189 (opt-048 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-190 (opt-048 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-191 (opt-047 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-192 (opt-049 | family softmax | turn 1)
CODE:
def forward(x):
    return x.exp() / x.exp().sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: extremes: output mismatch
--- run g32-193 (opt-049 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.max(dim=-1, keepdim=True).values
    e = (x - m).exp()
    return e / e.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-194 (opt-050 | family softmax | turn 1)
CODE:
def forward(x):
    x_max = x.max(dim=-1, keepdim=True)
    e = torch.exp(x - x_max)
    return e / e.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: TypeError: unsupported operand type(s) for -: 'Tensor' and 'torch.return_types.max'
--- run g32-195 (opt-049 | family softmax | turn 1)
CODE:
def forward(x):
    x_max = x.max(dim=-1, keepdim=True)
    x_exp = torch.exp(x - x_max)
    return x_exp / x_exp.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: TypeError: unsupported operand type(s) for -: 'Tensor' and 'torch.return_types.max'
--- run g32-196 (opt-049 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.max(dim=-1, keepdim=True).values
    e = torch.exp(x - m)
    return e / e.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-197 (opt-050 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.max(dim=-1, keepdim=True).values
    e = torch.exp(x - m)
    return e / e.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-198 (opt-050 | family softmax | turn 1)
CODE:
def forward(x):
    x_max = x.max(dim=-1, keepdim=True).values
    x_shift = x - x_max
    x_exp = torch.exp(x_shift)
    x_sum = x_exp.sum(dim=-1, keepdim=True)
    return x_exp / x_sum
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-199 (opt-050 | family softmax | turn 1)
CODE:
def forward(x):
    x_max = x.max(dim=-1, keepdim=True)[0]
    x_exp = torch.exp(x - x_max)
    x_sum = x_exp.sum(dim=-1, keepdim=True)
    return x_exp / x_sum
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-200 (opt-051 | family softmax | turn 1)
CODE:
def forward(x):
    x_max = x.max(dim=-1, keepdim=True).values
    x_shifted = x - x_max
    x_exp = x_shifted.exp()
    x_sum = x_exp.sum(dim=-1, keepdim=True)
    return x_exp / x_sum
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-201 (opt-051 | family softmax | turn 1)
CODE:
def forward(x):
    e = torch.exp(x - x.max(-1, keepdim=True).values)
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-202 (opt-051 | family softmax | turn 1)
CODE:
def forward(x):
    x_max = x.max(dim=-1, keepdim=True).values
    x_exp = torch.exp(x - x_max)
    x_sum = x_exp.sum(dim=-1, keepdim=True)
    return x_exp / x_sum
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-203 (opt-052 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.max(dim=-1, keepdim=True).values
    e = torch.exp(x - m)
    return e / e.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-204 (opt-051 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.max(dim=-1, keepdim=True)[0]
    e = (x - m).exp()
    return e / e.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-205 (opt-052 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.max(dim=-1, keepdim=True).values
    e = (x - m).exp()
    return e / e.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-206 (opt-052 | family softmax | turn 1)
CODE:
def forward(x):
    x_max = x.amax(dim=-1, keepdim=True)
    x_exp = torch.exp(x - x_max)
    return x_exp / x_exp.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-207 (opt-053 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-208 (opt-052 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.max(dim=-1, keepdim=True).values
    e = torch.exp(x - m)
    return e / e.sum(dim=-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-209 (opt-053 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    vals = vals[..., :8]
    return vals / vals.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-210 (opt-053 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-211 (opt-053 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-212 (opt-054 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-213 (opt-054 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, idx = torch.sort(w, dim=-1, descending=True)
    top = vals[..., -8:]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g32-214 (opt-054 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, idx = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-215 (opt-055 | family topk8 | turn 1)
CODE:
def forward(w):
    v, idx = torch.sort(w, dim=-1, descending=True)
    top = v[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-216 (opt-054 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-217 (opt-055 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-218 (opt-055 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    return vals[..., :8] / vals[..., :8].sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-219 (opt-055 | family topk8 | turn 1)
CODE:
def forward(w):
    v, i = torch.sort(w, dim=-1, descending=True)
    t = v[..., :8]
    return t / t.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-220 (opt-057 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-221 (opt-057 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return torch.sum(a * b, dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-222 (opt-057 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-223 (opt-057 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-224 (opt-056 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = w.sort(dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-225 (opt-056 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, idx = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-226 (opt-056 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, idx = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-227 (opt-056 | family topk8 | turn 1)
CODE:
def forward(w):
    v, i = w.sort(dim=-1, descending=True)
    return v[..., :8] / v[..., :8].sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-228 (opt-058 | family vec_dot | turn 1)
CODE:
def forward(a, b): return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-229 (opt-058 | family vec_dot | turn 1)
CODE:
def forward(a, b): return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-230 (opt-059 | family vec_dot | turn 1)
CODE:
def forward(a, b): return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-231 (opt-058 | family vec_dot | turn 1)
CODE:
def forward(a, b): return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-232 (opt-059 | family vec_dot | turn 1)
CODE:
def forward(a, b): return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-233 (opt-059 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-234 (opt-059 | family vec_dot | turn 1)
CODE:
def forward(a, b): return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-235 (opt-058 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-236 (opt-060 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return torch.sum(a * b, dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-237 (opt-060 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return torch.sum(a * b, dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-238 (opt-060 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g32-239 (opt-060 | family vec_dot | turn 1)
CODE:
def forward(a, b): return torch.sum(a * b, dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
=== GENERATION g33 (240 runs) ===
--- run g33-0 (opt-001 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, T, d = q.shape
    s = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) * (1.0 / d**0.5)
    s = s.masked_fill_(torch.triu(1, device=s.device), float('-inf'))
    w = (s - s.amax(-1, keepdim=True)[0]).exp_()
    return (w * v.unsqueeze(1)).sum(2) / w.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: TypeError: triu(): argument 'input' (position 1) must be Tensor, not int
--- run g33-1 (opt-002 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, T, D = q.shape
    sc = (q.unsqueeze(2) * k.unsqueeze(1)).sum(3) * (1.0 / D**0.5)
    mask = torch.triu(1, T, T, device=q.device).bool()
    sc = sc.masked_fill_(mask, float('-inf'))
    w = (sc - sc.amax(2, keepdim=True)[0]).exp()
    return (w * v.unsqueeze(1)).sum(2) / w.sum(2, keepdim=True)
COMPILER/RUNTIME OUTPUT: TypeError: triu() takes from 1 to 2 positional arguments but 3 were given
--- run g33-2 (opt-001 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, N, d = q.shape
    s = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) * (1.0 / math.sqrt(d))
    i = torch.arange(N, device=q.device)
    s = s.masked_fill_(i[None, :] > i[:, None], float('-inf'))
    w = (s - s.amax(-1, keepdim=True)).exp_()
    w /= w.sum(-1, keepdim=True)
    return (w.unsqueeze(-1) * v.unsqueeze(1)).sum(2)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-3 (opt-001 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    scale = 1.0 / math.sqrt(64.0)
    s = (q.unsqueeze(2) * k.unsqueeze(1)).sum(3) * scale
    i = torch.arange(32, device=q.device)
    s.masked_fill_(i[None, :, None] < i[None, None, :], float("-inf"))
    w = (s - s.amax(-1, keepdim=True)).exp()
    w /= w.sum(-1, keepdim=True)
    return (w.unsqueeze(-1) * v.unsqueeze(1)).sum(2)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-4 (opt-002 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, T, D = q.shape
    s = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1).clamp_(min=-1e30)
    s += (torch.arange(T, device=q.device) > torch.arange(T, device=q.device).unsqueeze(0)).mul_(-1e30)
    s -= s.amax(-1, keepdim=True)
    s = s.exp_()
    return (s.mul(v).sum(2)).div_(s.sum(-1, keepdim=True))
COMPILER/RUNTIME OUTPUT: RuntimeError: result type Float can't be cast to the desired output type Bool
--- run g33-5 (opt-001 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, T, D = q.shape
    scale = D ** -0.5
    s = (q.unsqueeze(2) * k.unsqueeze(1)).sum(3).mul_(scale)
    i = torch.arange(T, device=q.device)
    s.masked_fill_("-inf", i[None, None, :] < i[None, :, None])
    w = (s - s.amax(2, keepdim=True)).exp_()
    w /= w.sum(2, keepdim=True)
    return (w.unsqueeze(3) * v.unsqueeze(1)).sum(2)
COMPILER/RUNTIME OUTPUT: TypeError: masked_fill_() received an invalid combination of arguments - got (str, Tensor), but expected one of:
 * (Tensor mask, Tensor value)
      didn't match because some of the arguments have invalid types: (!str!, Tensor)
 * (Tensor mask, Number value)
      didn't match because some of the arguments have invalid types: (!str!, !Tensor!)
--- run g33-6 (opt-002 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, T, D = q.shape
    q = q.view(B * T, D)
    k = k.view(B * T, D)
    v = v.view(B * T, D)
    s = (q * k).sum(-1).view(B, T, T)
    s = s * (D ** -0.5)
    mask = torch.triu(1, dtype=torch.bool, device=q.device)
    s = s.masked_fill_(mask, float('-inf'))
    s = s - s.amax(-1, keepdim=True).values
    s = s.exp()
    s = s / s.sum(-1, keepdim=True)
    return (s * v.view(B, T, 1, D)).sum(2).view(B, T, D)
COMPILER/RUNTIME OUTPUT: RuntimeError: shape '[2, 64, 64]' is invalid for input of size 128
--- run g33-7 (opt-003 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, T, D = q.shape
    scale = D ** -0.5
    # q @ k^T via 3D broadcast (no @, no matmul)
    s = (q[:, :, None, :] * k[:, None, :, :]).sum(-1) * scale
    # causal mask: set strictly-upper-triangle to -inf
    s = s.masked_fill("true", float("-inf"), torch.triu(1))
    # softmax
    m = s.amax(-1, keepdim=True)[0]
    e = (s - m).exp()
    out = (e.mul(v[:, None, :, :]).sum(3) / e.sum(-1, keepdim=True))
    return out
COMPILER/RUNTIME OUTPUT: TypeError: triu(): argument 'input' (position 1) must be Tensor, not int
--- run g33-8 (opt-002 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    # shapes: [B, T, D] with B=2, T=64, D=128
    # 1) scores = q @ k^T / sqrt(D) via broadcast mul + sum (no matmul)
    sc = (q.unsqueeze(2) * k.unsqueeze(1)).sum(3) * (128 ** -0.5)  # [B, T, T]
    # 2) causal mask: strictly upper triangle -> -inf
    i = torch.arange(64, device=q.device)
    sc = sc.masked_fill_(i[None, :, None] < i[None, None, :], float('-inf'))
    # 3) softmax (manual, numerically stable)
    sc = (sc - sc.amax(2, keepdim=True)).exp_()
    sc = sc / sc.sum(2, keepdim=True)
    # 4) out = scores @ v via broadcast mul + sum
    return (sc.unsqueeze(3) * v.unsqueeze(1)).sum(2)  # [B, T, D]
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-9 (opt-003 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, T, D = q.shape
    s = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) * (D ** -0.5)
    i = torch.arange(T, device=q.device)
    s.masked_fill_(-1e30, i[None, :, None] < i[None, None, :])
    s.sub_(s.amax(-1, keepdim=True))
    s.exp_()
    s.div_(s.sum(-1, keepdim=True))
    return (s * v.unsqueeze(1)).sum(2)
COMPILER/RUNTIME OUTPUT: TypeError: masked_fill_() received an invalid combination of arguments - got (float, Tensor), but expected one of:
 * (Tensor mask, Tensor value)
      didn't match because some of the arguments have invalid types: (!float!, Tensor)
 * (Tensor mask, Number value)
      didn't match because some of the arguments have invalid types: (!float!, !Tensor!)
--- run g33-10 (opt-003 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, T, d = q.shape
    scale = 1.0 / (d ** 0.5)
    # (B,T,d) @ (B,d,T) -> (B,T,T) via broadcast mul + sum (no matmul)
    s = (q.unsqueeze(3) * k.unsqueeze(2)).sum(4) * scale
    # causal mask: zero out (below diag), -inf in (strictly upper)
    mask = (torch.arange(T, device=q.device) <= torch.arange(T, device=q.device).view(-1, 1)).view(1, T, T)
    s = s.mul(mask).sub((~mask).to(torch.float32).mul(1e30))
    # in-place softmax
    s -= s.amax(2, keepdim=True).values
    s = s.exp_()
    s /= s.sum(2, keepdim=True)
    # (B,T,T) @ (B,T,d) -> (B,T,d) via broadcast mul + sum
    return (s.unsqueeze(4) * v.unsqueeze(2)).sum(3)
COMPILER/RUNTIME OUTPUT: IndexError: Dimension out of range (expected to be in range of [-4, 3], but got 4)
--- run g33-11 (opt-004 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, T, D = q.shape
    scale = 1.0 / math.sqrt(float(D))
    # qkv[b,i,d] = q[b,i,d] * k[b,d,i]
    qkv = (q * k.permute(0, 2, 1)).sum(-1) * scale
    # mask[b,i,j] = 1 when j > i (strictly upper triangle)
    mask = (q.new_ones(B, T, T).triu(1) > 0)
    scores = (qkv + mask.mul_(-1e30)).softmax(-1)
    return (scores * v[:, None, :]).sum(2)
COMPILER/RUNTIME OUTPUT: banned delegation method: .softmax()
--- run g33-12 (opt-004 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, T, D = q.shape
    scale = D ** -0.5
    # scores[b, i, j] = sum_d q[b,i,d] * k[b,j,d]
    s = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1)
    # causal mask: zero out strictly-upper-triangle (j > i)
    s = s * (torch.arange(T, device=q.device) <= torch.arange(T, device=q.device).view(-1, 1))
    # softmax
    s = s - s.amax(-1, keepdim=True)[0]
    e = s.exp()
    o = (e.unsqueeze(-1) * v.unsqueeze(1)).sum(2) / e.sum(-1, keepdim=True)
    return o
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g33-13 (opt-005 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.view(1, 64, 64) * s).view(1, 4096)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-14 (opt-003 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    # q, k, v: [1, 128, 64]
    q = q.squeeze(0)
    k = k.squeeze(0)
    v = v.squeeze(0)

    # scores[i,j] = sum_c q[i,c]*k[j,c] via broadcasting
    # [128,1,64] * [1,128,64] -> [128,128,64], sum over last -> [128,128]
    scores = (q.unsqueeze(1) * k.unsqueeze(0)).sum(-1)

    # mask: scale by 1/sqrt(d_k) then mask upper triangle to -inf
    inv = 1.0 / math.sqrt(64.0)
    scores = scores * inv
    i = torch.arange(128, device=q.device).unsqueeze(1)
    j = torch.arange(128, device=q.device).unsqueeze(0)
    scores = scores.masked_fill_(i < j, float("-inf"))

    # softmax: subtract row max for numerical stability
    m = scores.amax(1, keepdim=True).values
    e = (scores - m).exp()
    # out[i] = sum_j e[i,j]*v[j] = sum_j e.unsqueeze(-1)*v.unsqueeze(0)
    out = (e.unsqueeze(-1) * v.unsqueeze(0)).sum(1)
    out = out / e.sum(1, keepdim=True)

    return out.unsqueeze(0)
COMPILER/RUNTIME OUTPUT: TypeError: unsupported operand type(s) for -: 'Tensor' and 'builtin_function_or_method'
--- run g33-15 (opt-005 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.view(1, 64, 64) * s).view(1, 4096)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-16 (opt-004 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    # q, k, v: [2, 33, 66]
    s = (q.unsqueeze(2) * k.unsqueeze(1)).sum(3) * (1.0 / 66 ** 0.5)
    s = s.masked_fill_(torch.triu(1, device=q.device), float('-inf'))
    w = (s - s.amax(2, keepdim=True)[0]).exp_()
    w = w.div_(w.sum(2, keepdim=True))
    return (w.unsqueeze(3) * v.unsqueeze(1)).sum(2)
COMPILER/RUNTIME OUTPUT: TypeError: triu(): argument 'input' (position 1) must be Tensor, not int
--- run g33-17 (opt-005 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.view(1, 64, 64) * s).view(1, 4096)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-18 (opt-005 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.view(1, 64, 64) * s).view(1, 4096)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-19 (opt-004 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    # q, k, v: [B, T, D]
    B, T, D = q.shape
    # scores[b, i, j] = sum_d q[b, i, d] * k[b, j, d]
    # broadcast: [B, T, 1, D] * [B, 1, T, D] -> [B, T, T, D] -> sum over d
    s = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1)
    # scale
    s = s * (1.0 / math.sqrt(D))
    # causal mask: keep j <= i, mask j > i to -inf
    # row indices [T, 1], col indices [1, T]
    ri = torch.arange(T, device=q.device).view(T, 1)
    ci = torch.arange(T, device=q.device).view(1, T)
    s = s.masked_fill_((ci > ri), float('-inf'))
    # softmax: subtract max per row for stability
    m = s.amax(-1, keepdim=True).values
    w = (s - m).exp()
    # zero out the -inf positions (they produce exp(-inf)=0, but let's be safe)
    w = w.masked_fill((ci > ri), 0.0)
    # normalize
    w = w / w.sum(-1, keepdim=True).clamp(min=1e-38)
    # out[b, i, d] = sum_j w[b, i, j] * v[b, j, d]
    # [B, T, T, 1] * [B, 1, T, D] -> [B, T, T, D] -> sum over j
    out = (w.unsqueeze(-1) * v.unsqueeze(1)).sum(2)
    return out
COMPILER/RUNTIME OUTPUT: TypeError: unsupported operand type(s) for -: 'Tensor' and 'builtin_function_or_method'
--- run g33-20 (opt-006 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.view(4, 128, 64) * s).view(4, 8192)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-21 (opt-006 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.view(4, 128, 64) * s).view(4, 8192)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-22 (opt-006 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.view(4, 128, 64) * s).view(4, 8192)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-23 (opt-007 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.view(16, 32, 64) * s).view(16, 2048)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-24 (opt-007 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.view(16, 32, 64) * s).view(16, 2048)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-25 (opt-007 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.view(16, 32, 64) * s).view(16, 2048)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-26 (opt-006 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.view(4, 128, 64) * s).view(4, 8192)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-27 (opt-008 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.view(3, 65, 64) * s).view(3, 4160)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-28 (opt-007 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.view(16, 32, 64) * s).view(16, 2048)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-29 (opt-008 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    r, n = q.shape
    return (q.view(r, n // 64, 64) * s).view(r, n)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-30 (opt-008 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.view(3, 65, 64) * s).view(3, 4160)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-31 (opt-008 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    q3 = q.view(3, 65, 64)
    q3 *= s
    return q3.view(3, 4160)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-32 (opt-009 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return x * 0.5 * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x.pow(3))))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-33 (opt-009 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    c = (2.0 / math.pi) ** 0.5
    return x.mul_(0.5).mul_(tanh_(x.mul_(c).add_(x.pow_(3).mul_(c * 0.044715))))
COMPILER/RUNTIME OUTPUT: NameError: name 'tanh_' is not defined
--- run g33-34 (opt-009 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    c = (2.0 / math.pi) ** 0.5
    return x.mul_(0.5).mul_(torch.tanh(c * x.add(torch.pow(x, 3).mul_(0.044715))))
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g33-35 (opt-009 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    c = (2.0 / math.pi) ** 0.5
    x3 = x * x * x
    return x * (0.5 + 0.5 * torch.tanh(x * (c + 0.044715 * x * x)))
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g33-36 (opt-010 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    c = (2.0 / math.pi) ** 0.5
    return x.mul_(0.5).mul_(torch.tanh_(x.mul_(c).addcmul_(x, c * 0.044715)))
COMPILER/RUNTIME OUTPUT: TypeError: addcmul_(): argument 'tensor2' (position 2) must be Tensor, not float
--- run g33-37 (opt-010 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    c = math.sqrt(2.0 / math.pi)
    return x * 0.5 * (1.0 + torch.tanh(c * (x + 0.044715 * x.pow(3))))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-38 (opt-010 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    _C = math.sqrt(2.0 / math.pi)
    return (0.5 * x * (1.0 + torch.tanh(_C * (x + 0.044715 * x * x * x))))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-39 (opt-011 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    c = math.sqrt(2.0 / math.pi) * 0.044715
    return x.mul_(x.pow(2).mul_(c).add_(1.0)).mul_(tanh(x).add_(1.0)).mul_(0.5)
COMPILER/RUNTIME OUTPUT: NameError: name 'tanh' is not defined
--- run g33-40 (opt-011 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    c = math.sqrt(2.0 / math.pi) * 0.044715
    return 0.5 * x * (1.0 + (c * x + c * x.pow(3)).tanh())
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g33-41 (opt-011 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return x * 0.5 * (1.0 + torch.tanh(x * (0.39894228 * (1.0 + 0.044715 * x * x))))
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g33-42 (opt-010 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    c = (2.0 / math.pi) ** 0.5
    return (0.5 * x * (1.0 + (c * (x + 0.044715 * x.pow(3))).tanh()))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-43 (opt-011 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    c = (2.0 / math.pi) ** 0.5
    return x * (0.5 + 0.5 * torch.tanh(c * x * (1.0 + 0.044715 * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-44 (opt-012 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    c = (2.0 / math.pi) ** 0.5
    return x.mul_(0.5).mul_(x.addcmul(x.pow(3), 0.044715).mul_(c).tanh_().add_(1.0))
COMPILER/RUNTIME OUTPUT: TypeError: addcmul(): argument 'tensor2' (position 2) must be Tensor, not float
--- run g33-45 (opt-012 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    c = math.sqrt(2.0 / math.pi)
    return x.mul_(0.5).mul_(x.add_(tanh(x.mul_(c).addcmul_(x, x.pow_(2), 0.044715))))
COMPILER/RUNTIME OUTPUT: NameError: name 'tanh' is not defined
--- run g33-46 (opt-013 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (128) must match the size of tensor b (256) at non-singleton dimension 1
--- run g33-47 (opt-012 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    c = (2.0 / math.pi) ** 0.5
    return x.mul_(0.5).mul_(torch.tanh(x.mul_(c).addcmul_(x, x, x, 0.044715)).add_(1.0))
COMPILER/RUNTIME OUTPUT: TypeError: addcmul_() received an invalid combination of arguments - got (Tensor, Tensor, !Tensor!, !float!), but expected (Tensor tensor1, Tensor tensor2, *, Number value = 1)
--- run g33-48 (opt-013 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a[:, :, None] * b[None, :, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-49 (opt-013 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a[..., :, None] * b).sum(2)
COMPILER/RUNTIME OUTPUT: uniform: shape (64, 128) != golden (64, 256)
--- run g33-50 (opt-012 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    x2 = x * x
    inner = x.mul(1.0 + x2.mul(0.044715))
    inner = inner.mul_(1.12837930650684)
    inner = torch.tanh_(inner)
    inner = inner.addcmul_(x, 0.5)
    x = x.mul_(0.5)
    return x.mul_(inner)
COMPILER/RUNTIME OUTPUT: TypeError: addcmul_(): argument 'tensor2' (position 2) must be Tensor, not float
--- run g33-51 (opt-013 | family gemm | turn 1)
CODE:
def forward(a, b):
    # a: [64, 128], b: [128, 256]
    # Expand a to [64, 128, 256], b to [1, 128, 256], multiply, sum over k
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-52 (opt-015 | family gemm | turn 1)
CODE:
def forward(a, b):
    out = (a * b).sum(1)
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (1024) must match the size of tensor b (512) at non-singleton dimension 1
--- run g33-53 (opt-014 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a[:, :, None] * b[None, :, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-54 (opt-014 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a[:, :, None] * b[None, :, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-55 (opt-014 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a[:, :, None] * b[None, :, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-56 (opt-014 | family gemm | turn 1)
CODE:
def forward(a, b):
    # a: [M, K], b: [K, N]
    # out[i, j] = sum_k a[i, k] * b[k, j]
    # Broadcast a to [M, K, N] and b to [M, K, N], then sum over K
    return (a[:, :, None] * b[None, :, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-57 (opt-016 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a[:, :, None] * b[None, :, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-58 (opt-016 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a[:, :, None] * b[None, :, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-59 (opt-016 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a[:, :, None] * b[None, :, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-60 (opt-017 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-61 (opt-016 | family gemm | turn 1)
CODE:
def forward(a, b):
    # a: [129, 257], b: [257, 130]
    # (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
    return (a[:, :, None] * b[None, :, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-62 (opt-015 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a[:, :, None] * b[None, :, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-63 (opt-015 | family gemm | turn 1)
CODE:
def forward(a, b):
    s = (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
    return s
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-64 (opt-017 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-65 (opt-017 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-66 (opt-017 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-67 (opt-015 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a[:, :, None] * b[None, :, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-68 (opt-018 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-69 (opt-018 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-70 (opt-019 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-71 (opt-018 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-72 (opt-019 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-73 (opt-018 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-74 (opt-019 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-75 (opt-019 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-76 (opt-020 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-77 (opt-020 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-78 (opt-020 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-79 (opt-020 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-80 (opt-021 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((*k.shape[:-2], k.shape[-2] + 1, k.shape[-1]))
    out[..., :-1, :] = k
    out[..., -1, :] = k_new[..., 0, :]
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-81 (opt-021 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty(k.shape[:-2] + (k.size(-2) + 1,) + k.shape[-1:])
    out[..., :k.size(-2), :] = k
    out[..., k.size(-2), :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The expanded size of the tensor (1) must match the existing size (8) at non-singleton dimension 0.  Target sizes: [1, 8, 64].  Tensor sizes: [8, 1, 64]
--- run g33-82 (opt-021 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((1, 8, 9, 64))
    out[..., :8, :] = k
    out[..., 8, :] = k_new.squeeze(-2)
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The expanded size of the tensor (8) must match the existing size (128) at non-singleton dimension 2.  Target sizes: [1, 8, 8, 64].  Tensor sizes: [8, 128, 64]
--- run g33-83 (opt-021 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((*k.shape[:-2], k.shape[-2] + k_new.shape[-2], k.shape[-1]))
    out[..., : k.shape[-2], :] = k
    out[..., k.shape[-2] :, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-84 (opt-022 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((*k.shape[:-2], k.size(-2) + k_new.size(-2), k.size(-1)))
    out[..., :k.size(-2), :] = k
    out[..., k.size(-2):, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-85 (opt-022 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((*k.shape[:-2], k.shape[-2]+1, k.shape[-1]))
    out[..., :k.shape[-2], :] = k
    out[..., -1, :] = k_new.squeeze(-2)
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-86 (opt-022 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((*k.shape[:-2], k.shape[-2] + 1, k.shape[-1]))
    out[..., :-1, :] = k
    out[..., -1:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-87 (opt-022 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    T = k.shape[2]
    out = torch.empty((4, 4, T + 1, 128), device=k.device, dtype=k.dtype)
    out[..., :T, :] = k
    out[..., T, :] = k_new[..., 0, :]
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-88 (opt-023 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((1, 16, 516, 64))
    out[..., :512, :].copy_(k)
    out[..., 512:, :].copy_(k_new)
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-89 (opt-023 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    s = k.size(-2)
    sn = k_new.size(-2)
    out = k.new_empty((*k.shape[:-2], s + sn, k.size(-1)))
    out[..., :s, :] = k
    out[..., s:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-90 (opt-024 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((*k.shape[:-2], k.shape[-2] + k_new.shape[-2], k.shape[-1]))
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-91 (opt-024 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty(k.shape[:-2] + (k.shape[-2] + 1,) + k.shape[-1:])
    out[..., :k.shape[-2], :] = k
    out[..., -1:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-92 (opt-023 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((1, 16, 516, 64))
    out[..., :512, :].copy_(k)
    out[..., 512:, :].copy_(k_new)
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-93 (opt-023 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    S = k.shape[-2]
    n = k_new.shape[-2]
    out = k.new_empty((*k.shape[:-2], S + n, k.shape[-1]))
    out[..., :S, :] = k
    out[..., S:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-94 (opt-024 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty(k.shape[:-2] + (k.shape[-2] + 1,) + k.shape[-1:])
    out[..., :k.size(-2), :] = k
    out[..., k.size(-2), :] = k_new[..., 0, :]
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-95 (opt-024 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    T = k.shape[-2]
    out = k.new_empty((*k.shape[:-2], T + 1, k.shape[-1]))
    out[..., :T, :] = k
    out[..., T, :] = k_new[..., 0, :]
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-96 (opt-025 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    d = x - mu
    return d * ((d * d).mean(-1, keepdim=True) + 1e-5).reciprocal_sqrt() * w + b
COMPILER/RUNTIME OUTPUT: AttributeError: 'Tensor' object has no attribute 'reciprocal_sqrt'
--- run g33-97 (opt-025 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    d = x - mu
    v = (d * d).mean(-1, keepdim=True)
    return d / (v + 1e-5).sqrt_() * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-98 (opt-025 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    m = x.mean(-1, keepdim=True)
    v = x.var(-1, unbiased=False, keepdim=True)
    return (x - m).mul_(v.add_(1e-5).rsqrt_()).mul_(w).add_(b)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-99 (opt-026 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    m = x.mean(-1, keepdim=True)
    d = x - m
    v = (d * d).mean(-1, keepdim=True)
    return d * (v + 1e-5).rsqrt() * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-100 (opt-026 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    d = x - mu
    v = (d * d).mean(-1, keepdim=True)
    return d.mul_(v.add_(1e-5).rsqrt_()).mul_(w).add_(b)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-101 (opt-025 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    d = x - mu
    var = d.pow(2).mean(-1, keepdim=True)
    return d.mul_(var.add_(1e-5).rsqrt_()).mul_(w).add_(b)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-102 (opt-026 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    d = x - mu
    var = (d * d).mean(-1, keepdim=True)
    return d.rsqrt_(var.add_(1e-5)).mul_(w).add_(b)
COMPILER/RUNTIME OUTPUT: TypeError: TensorBase.rsqrt_() takes no arguments (1 given)
--- run g33-103 (opt-026 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    return ((x - mu) * (w * (1e-5 + (x - mu).pow(2).mean(-1, keepdim=True)).rsqrt()) + b)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-104 (opt-027 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    d = (x - mu).pow_(2).mean(-1, keepdim=True).add_(1e-5).rsqrt_()
    return x.sub_(mu).mul_(d).mul_(w).add_(b)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-105 (opt-027 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    return ((x - mu) * (w + 1e-5).pow(-0.5) + b)
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g33-106 (opt-028 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    d = (x - mu).pow_(2).mean(-1, keepdim=True).add_(1e-5).rsqrt_()
    return x.sub_(mu).mul_(d).mul_(w).add_(b)
COMPILER/RUNTIME OUTPUT: extremes: output mismatch
--- run g33-107 (opt-028 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    s = (x - mu).pow(2).mean(-1, keepdim=True)
    return ((x - mu) / (s + 1e-5).sqrt() * w + b)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-108 (opt-027 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    n = x.shape[-1]
    mu = x.mean(-1, keepdim=True)
    d = x - mu
    var = (d * d).mean(-1, keepdim=True)
    return d * (w * (var + 1e-5).rsqrt()) + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-109 (opt-028 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    N = x.shape[-1]
    s = x.sum(-1, keepdim=True)
    mu = s / N
    var = (x - mu).pow(2).mean(-1, keepdim=True)
    inv = (var + 1e-5).rsqrt()
    return (x - mu).mul_(inv).mul_(w).add_(b)
COMPILER/RUNTIME OUTPUT: extremes: output mismatch
--- run g33-110 (opt-028 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    n = x.shape[-1]
    mu = x.mean(-1, keepdim=True)
    xc = x - mu
    var = (xc * xc).mean(-1, keepdim=True)
    return (xc * (var + 1e-5).rsqrt()) * w + b
COMPILER/RUNTIME OUTPUT: extremes: output mismatch
--- run g33-111 (opt-029 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    B, N = x.shape
    g = x.view(B, -1, 64)
    s = (g.abs().amax(-1, keepdim=True) / 7.0).clamp_min_(1e-8)
    q = (g / s).round_().clamp_(-8, 7)
    return q.view(x.shape)
COMPILER/RUNTIME OUTPUT: uniform: shape (1, 4096) != golden (1, 64, 64)
--- run g33-112 (opt-029 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    n = x.shape[1]
    ng = n // 64
    pad = n - ng * 64
    if pad != 0:
        xp = torch.nn.functional.pad(x, (0, pad), value=0.0)
    else:
        xp = x
    g = xp.view(1, ng, 64)
    s = (g.abs().amax(2, keepdim=True) / 7.0)
    s = torch.where(s > 0, s, torch.ones_like(s))
    q = (g / s).round_().clamp_(-8, 7)
    out = (q * s).view(1, n)
    return out
COMPILER/RUNTIME OUTPUT: banned fused-op delegation: torch.nn.functional.pad
--- run g33-113 (opt-027 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    d = (x - mu).pow_(2).mean(-1, keepdim=True)
    return (x - mu).mul_(d.add_(1e-5).rsqrt_()).mul_(w).add_(b)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-114 (opt-029 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    x = x.view(1, 64, 64)
    s = x.abs().amax(2, keepdim=True).mul_(1.0 / 7.0)
    s.clamp_(min=1e-30)
    out = x.div_(s).round_().clamp_(-8, 7).view_as(x.view(1, 4096))
    return out
COMPILER/RUNTIME OUTPUT: uniform: shape (1, 4096) != golden (1, 64, 64)
--- run g33-115 (opt-029 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.view(1, 64, 64)
    s = G.abs().amax(2, keepdim=True).mul_(1.0/7.0).clamp_(min=1e-8)
    Q = (G.div_(s)).round_().clamp_(-8, 7)
    return Q.view(1, 4096)
COMPILER/RUNTIME OUTPUT: uniform: shape (1, 4096) != golden (1, 64, 64)
--- run g33-116 (opt-030 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = 64
    x = x.view(x.shape[0], -1, G)
    s = x.abs().amax(-1, keepdim=True).div_(7.0)
    s = s.clamp_(min=1e-12)
    out = x.div_(s).round_().clamp_(-8, 7)
    return out.mul_(s).view(x.shape[0], -1)
COMPILER/RUNTIME OUTPUT: uniform: shape (4, 8192) != golden (4, 128, 64)
--- run g33-117 (opt-030 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = 64
    xg = x.reshape(4, -1, G)
    s = xg.abs().amax(-1, keepdim=True).mul_(1/7).clamp_(1e-8)
    q = (xg.div(s)).round_().clamp_(-8, 7)
    return q.view_as(x)
COMPILER/RUNTIME OUTPUT: uniform: shape (4, 8192) != golden (4, 128, 64)
--- run g33-118 (opt-030 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = 64
    B, T = x.shape
    n = T // G
    pad = (G - T % G) % G
    if pad:
        x = torch.nn.functional.pad(x, (0, pad), "constant", 0)
    xg = x.view(B, n, G)
    amax = xg.abs().amax(2)
    s = (amax / 7).clamp(min=1e-12)
    q = torch.round(xg / s.unsqueeze(2)).clamp_(-8, 7)
    out = q.view(B, T)
    if pad:
        out = out[:, :T]
    return out
COMPILER/RUNTIME OUTPUT: banned fused-op delegation: torch.nn.functional.pad
--- run g33-119 (opt-030 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    xg = x.view(4, 128, 64)
    amax = xg.abs().amax(-1, keepdim=True)
    s = amax / 7.0
    q = xg / s
    q = q.add(0.5).floor_().clamp_(-8, 7)
    return q.view(4, 8192)
COMPILER/RUNTIME OUTPUT: uniform: shape (4, 8192) != golden (4, 128, 64)
--- run g33-120 (opt-031 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    xg = x.view(16, 32, 64)
    s = xg.abs().amax(2, keepdim=True).mul_(1/7.0).clamp_(min=1e-30)
    q = xg.div_(s).round_().clamp_(-8, 7).mul_(s)
    return q.view_as(x)
COMPILER/RUNTIME OUTPUT: uniform: shape (16, 2048) != golden (16, 32, 64)
--- run g33-121 (opt-031 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = 64
    xg = x.reshape(16, -1, G)
    amax = xg.abs().amax(-1, keepdim=True)
    s = (amax / 7.0).clamp(min=1e-8)
    out = (xg / s).round_().clamp_(-8, 7)
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-122 (opt-031 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = 64
    xg = x.unflatten(1, -1, G)
    s = xg.abs().amax(2, keepdim=True).div_(7)
    s = s.clamp_min_(1e-8)
    return x.div(s).round_().clamp_(-8, 7).flatten(1)
COMPILER/RUNTIME OUTPUT: TypeError: Tensor.unflatten() takes 3 positional arguments but 4 were given
--- run g33-123 (opt-031 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    g = x.view(16, 32, 64)
    s = (g.abs().amax(2, keepdim=True) * (1/7.0)).clamp(min=1e-12)
    out = (g / s).round_().clamp_(-8, 7)
    return out.view(16, 2048)
COMPILER/RUNTIME OUTPUT: uniform: shape (16, 2048) != golden (16, 32, 64)
--- run g33-124 (opt-032 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = 64
    xg = x.view(3, -1, G)
    amax = xg.abs().amax(-1, keepdim=True)
    s = (amax / 7.0).clamp_(min=1e-8)
    xg.div_(s).round_().clamp_(-8, 7)
    return xg.view_as(x)
COMPILER/RUNTIME OUTPUT: uniform: shape (3, 4160) != golden (3, 65, 64)
--- run g33-125 (opt-032 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[1] // 64
    g = x.view(3, G, 64)
    s = g.abs().amax(2, keepdim=True).clamp_min_(1e-8).mul_(1.0/7.0)
    q = (g / s).round_().clamp_(-8, 7)
    return q.view(3, -1)
COMPILER/RUNTIME OUTPUT: uniform: shape (3, 4160) != golden (3, 65, 64)
--- run g33-126 (opt-033 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * (x.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt() * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-127 (opt-032 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    xg = x.view(x.shape[0], -1, 64)
    amax = xg.abs().amax(-1, keepdim=True)
    s = (amax / 7.0).clamp_(min=1e-8)
    out = (xg / s).round_().clamp_(-8, 7).view_as(x)
    return out
COMPILER/RUNTIME OUTPUT: uniform: shape (3, 4160) != golden (3, 65, 64)
--- run g33-128 (opt-033 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * (x.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt() * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-129 (opt-032 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    g = x.view(3, 65, 64)
    amax = g.abs().amax(2, keepdim=True)
    s = (amax / 7.0).clamp(min=1e-8)
    q = (g / s).round_().clamp_(-8, 7)
    return q.view(3, 4160)
COMPILER/RUNTIME OUTPUT: uniform: shape (3, 4160) != golden (3, 65, 64)
--- run g33-130 (opt-033 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * (x.pow(2).mean(-1, keepdim=True) + 1e-6).pow(-0.5) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-131 (opt-033 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * (x.pow(2).mean(-1, keepdim=True).add_(1e-6).rsqrt()).mul_(w)
COMPILER/RUNTIME OUTPUT: RuntimeError: output with shape [1, 1] doesn't match the broadcast shape [1, 4096]
--- run g33-132 (opt-034 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * (x.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-133 (opt-034 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    s = x.pow(2).mean(-1, keepdim=True)
    return (x * s.add_(1e-6).rsqrt()).mul_(w)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-134 (opt-034 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * w * (x.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt()
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-135 (opt-034 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x.mul_(w).div_(x.pow_(2).mean(-1, keepdim=True).add_(1e-6).sqrt_())
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g33-136 (opt-035 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * w * torch.rsqrt(x.pow(2).mean(-1, keepdim=True).add_(1e-6))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-137 (opt-035 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * w * (x.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt()
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-138 (opt-035 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * w * (x.pow(2).mean(-1, keepdim=True) + 1e-6).pow(-0.5)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-139 (opt-035 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * w * (1e-6 + x.pow(2).mean(-1, keepdim=True)).rsqrt()
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-140 (opt-036 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * (x.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-141 (opt-036 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * ((x * x).mean(-1, keepdim=True) + 1e-6).rsqrt() * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-142 (opt-036 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * (x.pow(2).mean(-1, keepdim=True) + 1e-6).pow(-0.5) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-143 (opt-036 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x / (x.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-144 (opt-037 | family rope | turn 1)
CODE:
def forward(q, t):
    h = q.shape[-1] // 2
    a, b = q[..., :h], q[..., h:]
    out = torch.empty_like(q)
    out[..., :h] = a * t - b * (1 - t)
    out[..., h:] = b * t + a * (1 - t)
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (8) must match the size of tensor b (64) at non-singleton dimension 1
--- run g33-145 (opt-037 | family rope | turn 1)
CODE:
def forward(q, t):
    h = q.shape[-1] // 2
    t = t[: q.shape[-2]]
    a, b = q[..., :h], q[..., h:]
    out = torch.empty_like(q)
    out[..., :h] = a * t - b * t
    out[..., h:] = b * t + a * t
    return out
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g33-146 (opt-037 | family rope | turn 1)
CODE:
def forward(q, t):
    d = q.shape[-1]
    h = d // 2
    t = t[:q.shape[-2]]
    c, s = t.cos(), t.sin()
    out = torch.empty_like(q)
    out[..., :h] = q[..., :h] * c - q[..., h:] * s
    out[..., h:] = q[..., :h] * s + q[..., h:] * c
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-147 (opt-037 | family rope | turn 1)
CODE:
def forward(q, t):
    d = q.shape[-1]
    h = d // 2
    t = t[:q.shape[-2]].expand(q.shape[:-1] + (h,))
    c = torch.cos(t)
    s = torch.sin(t)
    a = q[..., :h]
    b = q[..., h:]
    out = torch.empty_like(q)
    out[..., :h] = a * c - b * s
    out[..., h:] = a * s + b * c
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-148 (opt-038 | family rope | turn 1)
CODE:
def forward(q, t):
    d = q.shape[-1]
    h = d // 2
    a, b = q[..., :h], q[..., h:]
    out = torch.empty_like(q)
    out[..., :h] = a * t - b * (1 - t)
    out[..., h:] = b * t + a * (1 - t)
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (16) must match the size of tensor b (128) at non-singleton dimension 1
--- run g33-149 (opt-038 | family rope | turn 1)
CODE:
def forward(q, t):
    n = q.shape[-1]
    h = n // 2
    a, b = q[..., :h], q[..., h:]
    c, s = torch.cos(t), torch.sin(t)
    out = torch.empty_like(q)
    out[..., :h] = q[..., :h] * c - q[..., h:] * s
    out[..., h:] = q[..., :h] * s + q[..., h:] * c
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (16) must match the size of tensor b (128) at non-singleton dimension 1
--- run g33-150 (opt-038 | family rope | turn 1)
CODE:
def forward(q, t):
    h = q.shape[-1] // 2
    t = t[: q.shape[-2]]
    c = torch.cos(t)
    s = torch.sin(t)
    out = torch.empty_like(q)
    out[..., :h] = (q[..., :h] * c - q[..., h:] * s)
    out[..., h:] = (q[..., :h] * s + q[..., h:] * c)
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-151 (opt-038 | family rope | turn 1)
CODE:
def forward(q, t):
    h = q.shape[-1] // 2
    ct = torch.cos(t)
    st = torch.sin(t)
    a = q[..., :h]
    b = q[..., h:]
    out = torch.empty_like(q)
    out[..., :h] = a * ct - b * st
    out[..., h:] = a * st + b * ct
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (16) must match the size of tensor b (128) at non-singleton dimension 1
--- run g33-152 (opt-039 | family rope | turn 1)
CODE:
def forward(q, t):
    h = q.shape[-1] // 2
    t = t[: q.shape[-2], : h]
    a, b = q.split(h, -1)
    out = torch.empty_like(q)
    out[..., :h] = a * t.cos() - b * t.sin()
    out[..., h:] = b * t.cos() + a * t.sin()
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-153 (opt-039 | family rope | turn 1)
CODE:
def forward(q, t):
    h = q.shape[-1] // 2
    a = q[..., :h]
    b = q[..., h:]
    out = torch.empty_like(q)
    out[..., :h] = a * t - b * (1 - t)
    out[..., h:] = b * t + a * (1 - t)
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (4) must match the size of tensor b (256) at non-singleton dimension 1
--- run g33-154 (opt-040 | family rope | turn 1)
CODE:
def forward(q, t):
    h = q.shape[-1] // 2
    a, b = q[..., :h], q[..., h:]
    c, s = t.cos(), t.sin()
    out = torch.empty_like(q)
    out[..., :h] = a * c - b * s
    out[..., h:] = a * s + b * c
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (6) must match the size of tensor b (66) at non-singleton dimension 1
--- run g33-155 (opt-039 | family rope | turn 1)
CODE:
def forward(q, t):
    # t: [256, 256] → extract diagonal (positions) → [256] → [1, 1, 256]
    idx = torch.arange(256, device=t.device)
    t1 = t[idx, idx].view(1, 1, -1)
    c = torch.cos(t1)
    s = torch.sin(t1)
    # Split q [1, 4, 512] → two [1, 4, 256] halves
    a = q[..., :256]
    b = q[..., 256:]
    # Preallocate output and fill via slices (no cat)
    out = torch.empty_like(q)
    out[..., :256] = a * c - b * s
    out[..., 256:] = a * s + b * c
    return out
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g33-156 (opt-040 | family rope | turn 1)
CODE:
def forward(q, t):
    h = q.shape[-1] // 2
    half = h // 2
    full = q.shape[-1]
    t = t[: q.shape[1], : half].expand_as(q)
    c = torch.cos(t)
    s = torch.sin(t)
    a = q[..., :half]
    b = q[..., half : 2 * half]
    out = torch.empty_like(q)
    out[..., :half] = a * c - b * s
    out[..., half : 2 * half] = a * s + b * c
    out[..., 2 * half :] = q[..., 2 * half :]
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The expanded size of the tensor (130) must match the existing size (32) at non-singleton dimension 2.  Target sizes: [3, 6, 130].  Tensor sizes: [6, 32]
--- run g33-157 (opt-040 | family rope | turn 1)
CODE:
def forward(q, t):
    h = q.size(-1) // 2
    a, b = q[..., :h], q[..., h:]
    out = torch.empty_like(q)
    out[..., :h] = a * t - b * (1 - t)
    out[..., h:] = b * t + a * (1 - t)
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (6) must match the size of tensor b (66) at non-singleton dimension 1
--- run g33-158 (opt-040 | family rope | turn 1)
CODE:
def forward(q, t):
    h = q.shape[-1] // 2
    a, b = q[..., :h], q[..., h:]
    out = torch.empty_like(q)
    out[..., :h] = a * t - b * (1 - t)
    out[..., h:] = b * t + a * (1 - t)
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (6) must match the size of tensor b (66) at non-singleton dimension 1
--- run g33-159 (opt-041 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return torch.addcmul(y, x, s)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-160 (opt-041 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return torch.addcmul(y, x, s)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-161 (opt-041 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x.mul_(s).add_(y)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-162 (opt-041 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x.mul_(s).add_(y)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-163 (opt-039 | family rope | turn 1)
CODE:
def forward(q, t):
    # q: [1, 4, 512], t: [256, 256]
    # t is the rotation table (position x freq), broadcast to q's leading dims via
    # a trailing view [1, 1, 256] so it broadcasts against q's [1, 4, 512].
    # Split last dim in halves (256 each), apply rotation, reassemble via
    # preallocated output + slice assignment (cat is banned).
    h = t.shape[-1]              # 256 = 512 // 2
    c = t.cos().unsqueeze(1)     # [256, 1, 256]
    s = t.sin().unsqueeze(1)     # [256, 1, 256]

    a = q[..., :h]              # first half, view [1, 4, 256]
    b = q[..., h:]              # second half, view [1, 4, 256]

    out = torch.empty_like(q)   # single preallocation, no copy
    out[..., :h] = a * c - b * s
    out[..., h:] = a * s + b * c
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The expanded size of the tensor (1) must match the existing size (256) at non-singleton dimension 0.  Target sizes: [1, 4, 256].  Tensor sizes: [256, 4, 256]
--- run g33-164 (opt-042 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x.mul_(s).add_(y)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-165 (opt-042 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return torch.addcmul(y, x, s)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-166 (opt-042 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    x.mul_(s)
    x.add_(y)
    return x
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-167 (opt-042 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return torch.addcmul(y, x, s)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-168 (opt-043 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return torch.addcmul(y, x, s)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-169 (opt-043 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x.mul_(s).add_(y)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-170 (opt-043 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x.mul_(s).add_(y)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-171 (opt-044 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    x.mul_(s).add_(y)
    return x
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-172 (opt-044 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return torch.addcmul(y, x, s)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-173 (opt-043 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x.mul_(s).add_(y)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-174 (opt-044 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return torch.addcmul(x, s, y)
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g33-175 (opt-044 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x.mul(s).add_(y)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-176 (opt-045 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-177 (opt-045 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return (g * torch.sigmoid(g)) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-178 (opt-045 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return (g * torch.sigmoid(g)) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-179 (opt-045 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g.mul(torch.sigmoid(g)).mul_(u)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-180 (opt-046 | family silu_mul | turn 1)
CODE:
def forward(g, u): return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-181 (opt-046 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g.mul(torch.sigmoid(g)).mul_(u)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-182 (opt-046 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return (g * torch.sigmoid(g)) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-183 (opt-046 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-184 (opt-047 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return (g * torch.sigmoid(g)) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-185 (opt-047 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-186 (opt-047 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-187 (opt-047 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g.mul(torch.sigmoid(g)).mul_(u)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-188 (opt-048 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-189 (opt-048 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g.mul(torch.sigmoid(g)).mul_(u)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-190 (opt-048 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g.mul(torch.sigmoid(g)).mul_(u)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-191 (opt-048 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-192 (opt-049 | family softmax | turn 1)
CODE:
def forward(x):
    e = x.exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: extremes: output mismatch
--- run g33-193 (opt-049 | family softmax | turn 1)
CODE:
def forward(x):
    return (x - x.amax(-1, keepdim=True)).exp_().div_(x.exp().sum(-1, keepdim=True))
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g33-194 (opt-049 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    return ((x - m).exp_().div_((x - m).exp_().sum(-1, keepdim=True))).exp_()
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g33-195 (opt-049 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-196 (opt-050 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-197 (opt-050 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    return ((x - m).exp_().div_(x.sub(m).exp_().sum(-1, keepdim=True))).clamp_(0, 1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-198 (opt-050 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-199 (opt-050 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-200 (opt-051 | family softmax | turn 1)
CODE:
def forward(x):
    e = x.exp()
    s = e.sum(-1, keepdim=True)
    return e / s
COMPILER/RUNTIME OUTPUT: extremes: output mismatch
--- run g33-201 (opt-051 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-202 (opt-051 | family softmax | turn 1)
CODE:
def forward(x):
    e = x.exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: extremes: output mismatch
--- run g33-203 (opt-052 | family softmax | turn 1)
CODE:
def forward(x):
    e = x.exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: extremes: output mismatch
--- run g33-204 (opt-051 | family softmax | turn 1)
CODE:
def forward(x):
    return (x - x.amax(-1, keepdim=True)).exp().div(x.exp().sum(-1, keepdim=True))
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g33-205 (opt-052 | family softmax | turn 1)
CODE:
def forward(x):
    x = x - x.amax(-1, keepdim=True)
    x = x.exp()
    return x / x.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-206 (opt-053 | family topk8 | turn 1)
CODE:
def forward(w):
    v, _ = torch.sort(w, descending=True)
    t = v[..., :8].sum(-1, keepdim=True)
    return v[..., :8].div(t)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-207 (opt-052 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-208 (opt-052 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-209 (opt-053 | family topk8 | turn 1)
CODE:
def forward(w):
    v, _ = torch.sort(w, dim=-1, descending=True)
    v = v[..., :8]
    return v / v.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-210 (opt-053 | family topk8 | turn 1)
CODE:
def forward(w):
    s, _ = w.shape
    v, _ = torch.sort(w, descending=True)
    t = v[:, :8]
    return t / t.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-211 (opt-053 | family topk8 | turn 1)
CODE:
def forward(w):
    v, _ = torch.sort(w, dim=-1, descending=True)
    v = v[..., :8]
    s = v.sum(-1, keepdim=True)
    return v / s
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-212 (opt-054 | family topk8 | turn 1)
CODE:
def forward(w):
    k = 8
    s, n = w.shape
    vals, _ = w.sort(-1, descending=True)
    v = vals[..., :k]
    return v / v.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-213 (opt-054 | family topk8 | turn 1)
CODE:
def forward(w):
    v, _ = w.sort(dim=-1, descending=True)
    v = v[..., :8]
    return v / v.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-214 (opt-054 | family topk8 | turn 1)
CODE:
def forward(w):
    v, _ = w.sort(-1, descending=True)
    v = v[..., :8]
    return v / v.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-215 (opt-054 | family topk8 | turn 1)
CODE:
def forward(w):
    k = 8
    v, _ = w.sort(-1, descending=True)
    v = v[..., :k]
    return v / v.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-216 (opt-055 | family topk8 | turn 1)
CODE:
def forward(w):
    out, _ = w.sort(-1)
    t = out[..., -8:]
    return t / t.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g33-217 (opt-055 | family topk8 | turn 1)
CODE:
def forward(w):
    s, w, _ = w.sort(-1)
    v = s[..., -8:]
    return v / v.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ValueError: not enough values to unpack (expected 3, got 2)
--- run g33-218 (opt-055 | family topk8 | turn 1)
CODE:
def forward(w):
    v, _ = torch.sort(w, dim=-1, descending=True)
    t = v[..., :8]
    return t / t.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-219 (opt-055 | family topk8 | turn 1)
CODE:
def forward(w):
    s, _ = w.shape
    v, _ = torch.sort(w, dim=-1, descending=True)
    k = v[..., :8]
    return k / k.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-220 (opt-056 | family topk8 | turn 1)
CODE:
def forward(w):
    s, _ = w.shape
    v, _ = torch.sort(w, -1, True)
    k = v[..., :8]
    return k / k.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-221 (opt-056 | family topk8 | turn 1)
CODE:
def forward(w):
    w, _ = torch.sort(w, descending=True)
    t = w[..., :8]
    return t / t.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-222 (opt-057 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-223 (opt-057 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-224 (opt-057 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-225 (opt-056 | family topk8 | turn 1)
CODE:
def forward(w):
    v, i = w.sort(-1, descending=True)
    v = v[..., :8]
    s = v.sum(-1, keepdim=True)
    return v.div(s)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-226 (opt-057 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-227 (opt-056 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = w.sort(-1, descending=True)
    k = 8
    v = vals[..., :k]
    return v / v.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-228 (opt-058 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-229 (opt-058 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-230 (opt-058 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-231 (opt-058 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-232 (opt-059 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-233 (opt-059 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-234 (opt-059 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-235 (opt-059 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-236 (opt-060 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-237 (opt-060 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-238 (opt-060 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g33-239 (opt-060 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
=== GENERATION g331 (240 runs) ===
--- run g331-0 (opt-001 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    # q, k, v: [1, 32, 64]
    T = q.shape[-2]
    q4 = q.unsqueeze(2)
    k4 = k.unsqueeze(1)
    sc = (q4 * k4).sum(-1) * (64 ** -0.5)
    idx = torch.arange(T)
    sc = sc + (idx[None, :] > idx[:, None]) * -1e9
    w = (sc - sc.amax(-1, keepdim=True)).exp()
    w = w / w.sum(-1, keepdim=True)
    return (w.unsqueeze(-1) * v.unsqueeze(1)).sum(2)
COMPILER/RUNTIME OUTPUT: RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!
--- run g331-1 (opt-001 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, H, T, D = q.shape
    scale = D ** -0.5
    # scores via explicit broadcast-sum (no @, no matmul)
    scores = ((q.unsqueeze(2) * k.unsqueeze(1)).sum(-1)) * scale  # [B,H,T,T]
    # causal mask: strictly-upper-triangle -> -inf
    mask = torch.triu(ones=(T, T), offset=1, dtype=torch.bool)
    scores = scores.masked_fill(-float("inf")).masked_fill(mask)
    # softmax
    scores = scores - scores.amax(-1, keepdim=True)
    w = scores.exp()
    w = w / w.sum(-1, keepdim=True)
    # weighted sum over values (no @)
    return (w.unsqueeze(-1) * v.unsqueeze(1)).sum(2)
COMPILER/RUNTIME OUTPUT: ValueError: not enough values to unpack (expected 4, got 3)
--- run g331-2 (opt-002 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    # shapes: [B, H, T, D] = [2, 2, 64, 64]
    scale = q.shape[-1] ** -0.5
    # scores = q @ k^T via broadcasting: [B,H,T,D] x [B,H,D,T] -> [B,H,T,T]
    scores = (q.unsqueeze(-2) * k.unsqueeze(-3)).sum(-1) * scale
    # causal mask: strictly-upper-triangle -> -inf
    mask = torch.triu(ones=(64, 64), offset=1, dtype=torch.bool)
    scores = scores.masked_fill(-float("inf")).where(~mask, scores)
    # manual softmax (stable)
    m = scores.amax(-1, keepdim=True)
    e = (scores - m).exp()
    out = (e / e.sum(-1, keepdim=True)) @ v  # wait, @ banned
    ...
COMPILER/RUNTIME OUTPUT: banned delegation: @ matmul operator
--- run g331-3 (opt-002 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    # Shapes: q,k,v = [B, T, D]; D = 128
    B = q.shape[0]
    T = q.shape[1]
    D = q.shape[2]
    scale = D ** -0.5
    # scores = q @ k^T / sqrt(d_k) via broadcasting
    # [B, T, D] x [B, D, T] -> [B, T, T]
    scores = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) * scale
    # causal mask: set strictly-upper-triangle to -inf
    # build mask once without loops
    idx = torch.arange(T, device=q.device)
    causal = idx.unsqueeze(-1) < idx.unsqueeze(0)  # [T, T] True above diag
    scores = scores.masked_fill(-float('inf'), causal)
    # manual softmax over last dim
    m = scores.amax(-1, keepdim=True)
    e = (scores - m).exp()
    out = (e / e.sum(-1, keepdim=True)) @ v  # will replace: no @ allowed
    return out
COMPILER/RUNTIME OUTPUT: banned delegation: @ matmul operator
--- run g331-4 (opt-001 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    # q, k, v: [1, 32, 64] -> B=1, T=32, D=64
    # matmul via einsum is banned; use broadcasting + sum for batched matmul.
    # scores[b,h,i,j] = sum_d q[b,h,i,d] * k[b,h,j,d]
    # We expand to [B,H,T,T] by broadcasting over the head dim if present.
    # Shapes: q [1,32,64]. Treat dim1 as heads=1 (single-head).
    # q_i . k_j = (q[:,:,None,:] * k[:,None,:,:]).sum(-1)
    scale = q.shape[-1] ** -0.5
    s = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) * scale  # [1,32,32]
    T = q.shape[1]
    # causal mask: keep j<=i
    idx = torch.arange(T, device=q.device)
    mask = (idx[None, :] > idx[:, None])
    s = s.masked_fill(float("-inf"), mask)
    # softmax(s) along last dim
    m = s.amax(-1, keepdim=True)
    e = (s - m).exp()
    w = e / e.sum(-1, keepdim=True)
    # out_i = sum_j w[i,j] * v[j]
    out = (w.unsqueeze(-1) * v.unsqueeze(1)).sum(2)
    return out
COMPILER/RUNTIME OUTPUT: TypeError: masked_fill() received an invalid combination of arguments - got (float, Tensor), but expected one of:
 * (Tensor mask, Tensor value)
      didn't match because some of the arguments have invalid types: (!float!, Tensor)
 * (Tensor mask, Number value)
      didn't match because some of the arguments have invalid types: (!float!, !Tensor!)
--- run g331-5 (opt-002 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, T, D = q.shape
    scale = D ** -0.5
    # scores = q @ k^T via elementwise multiply + sum
    # q: [B, T, D], k: [B, T, D]
    # scores: [B, T, T]
    scores = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) * scale
    # causal mask: strictly upper triangle -> -inf
    mask = torch.triu(ones=(T, T), offset=1).to(scores.device)
    scores = scores + mask * (-1e9)
    # manual softmax
    scores = scores - scores.amax(-1, keepdim=True)
    e = (scores * scale / scale).exp()  # already scaled above, just exp
    out = (e.unsqueeze(-1) * v.unsqueeze(1)).sum(2) / e.sum(-1, keepdim=True)
    return out
COMPILER/RUNTIME OUTPUT: TypeError: triu() missing 1 required positional arguments: "input"
--- run g331-6 (opt-001 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, T, D = q.shape
    scale = D ** -0.5
    s = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) * scale
    s = s + torch.tril(torch.ones(T, T, device=q.device, dtype=torch.float32), -1).log().unsqueeze(0)
    w = (s - s.amax(-1, keepdim=True)).exp()
    out = (w * v.unsqueeze(1)).sum(2) / w.sum(-1, keepdim=True)
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (32) must match the size of tensor b (64) at non-singleton dimension 3
--- run g331-7 (opt-003 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    T = q.size(1)
    s = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) * (q.size(-1) ** -0.5)
    s = s.masked_fill("triu", float("-inf"))
    w = (s - s.amax(-1, keepdim=True)).exp()
    return (w / w.sum(-1, keepdim=True)) @ v
COMPILER/RUNTIME OUTPUT: banned delegation: @ matmul operator
--- run g331-8 (opt-003 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    # q, k, v: [1, T, D]
    # scores: [1, T, T] via broadcasting sum
    T = q.shape[1]
    d = q.shape[2]
    scale = d ** -0.5

    # scores[b, i, j] = sum_d q[b,i,d]*k[b,j,d]
    scores = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) * scale

    # causal mask: j > i -> -inf
    idx = torch.arange(T, device=q.device)
    mask = (idx[None, :] > idx[:, None]).to(q.dtype)
    scores = scores + mask * -1e9

    # softmax: shift for stability, exp, sum, divide
    scores = scores - scores.amax(-1, keepdim=True)
    w = torch.exp(scores)
    w = w / w.sum(-1, keepdim=True)

    # out[b, i, d] = sum_j w[b,i,j] * v[b,j,d]
    return (w.unsqueeze(-1) * v.unsqueeze(1)).sum(2)
COMPILER/RUNTIME OUTPUT: extremes: output mismatch
--- run g331-9 (opt-003 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    # q, k, v: [B, T, D] float32
    B, T, D = q.shape
    # scores = q @ k^T / sqrt(D) via broadcast + sum (no @/matmul)
    scores = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) * (D ** -0.5)
    # causal mask: strictly-upper-triangle -> -inf
    causal = torch.ones(T, T, device=q.device, dtype=torch.bool).triu(1)
    scores = scores.masked_fill(-float("inf"), causal)
    # softmax (manual, numerically stable)
    m = scores.amax(-1, keepdim=True)
    w = (scores - m).exp()
    w = w / w.sum(-1, keepdim=True)
    # out = w @ v via broadcast + sum
    return (w.unsqueeze(-1) * v.unsqueeze(1)).sum(2)
COMPILER/RUNTIME OUTPUT: TypeError: masked_fill() received an invalid combination of arguments - got (float, Tensor), but expected one of:
 * (Tensor mask, Tensor value)
      didn't match because some of the arguments have invalid types: (!float!, Tensor)
 * (Tensor mask, Number value)
      didn't match because some of the arguments have invalid types: (!float!, !Tensor!)
--- run g331-10 (opt-002 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, T, D = q.shape
    scale = D ** -0.5
    # Batched matmul via einsum-free approach using elementwise ops
    # q: [B, T, D], k: [B, T, D]
    # scores: [B, T, T]
    # We need sum over D dim of q[..., i, :] * k[..., j, :]
    # Use broadcasting: q[:,:,None,:] * k[:,None,:,:] then sum over -1
    # But that's O(B*T*T*D) memory for the product - fine for T=64
    # scores = (q @ k^T) * scale
    # Without @: use expand + sum
    q_exp = q[:, :, None, :]  # [B, T, 1, D]
    k_exp = k[:, None, :, :]  # [B, 1, T, D]
    scores = (q_exp * k_exp).sum(-1) * scale  # [B, T, T]
    # Causal mask: mask strictly upper triangle
    idx = torch.arange(T, device=q.device)
    mask = (idx[None, :] > idx[:, None])  # [T, T] True where we want -inf
    scores = scores.masked_fill(float('-inf'), mask)
    # Softmax
    mx = scores.amax(-1, keepdim=True)
    e = torch.exp(scores - mx)
    out = (e / e.sum(-1, keepdim=True))
    # out @ v: [B, T, T] @ [B, T, D] -> [B, T, D]
    out_exp = out[..., None]  # [B, T, T, 1]
    result = (out_exp * v[:, None, :, :]).sum(2)  # v[:, None, :, :] is [B, 1, T, D]
    return result
COMPILER/RUNTIME OUTPUT: TypeError: masked_fill() received an invalid combination of arguments - got (float, Tensor), but expected one of:
 * (Tensor mask, Tensor value)
      didn't match because some of the arguments have invalid types: (!float!, Tensor)
 * (Tensor mask, Number value)
      didn't match because some of the arguments have invalid types: (!float!, !Tensor!)
--- run g331-11 (opt-003 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    T = q.shape[1]
    d = q.shape[2]
    scale = 1.0 / (d ** 0.5)
    # q, k: [1, T, d]
    # Expand for broadcasting: q_i and k_j -> score[i,j]
    # scores[b, h, i, j] = sum_d q[b,i,d] * k[b,j,d]
    # With heads=1 (single head): [1, T, T]
    # q: [1, T, d] -> [1, T, 1, d] ... actually let's keep [1, T, d]
    # scores = (q @ k^T) * scale -> manual: sum over d
    # q: [1, T, d], k: [1, T, d]
    # We want [1, T, T]: sum_d q[1,i,d]*k[1,j,d]
    # Use broadcasting: q[:,:,None,:] * k[:,None,:,:] -> [1,T,T,d] then sum over d
    # But T=128, d=64 -> [1,128,128,64] is fine
    scores = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) * scale
    # Causal mask: set j > i to -inf
    # Create mask: [T, T] where j > i is True
    idx = torch.arange(T, device=q.device)
    causal_mask = idx[None, :] > idx[:, None]  # [T, T], True where j > i
    scores = scores.masked_fill(float('-inf'), causal_mask)
    # Manual softmax: subtract max, exp, sum, divide
    scores_max = scores.amax(-1, keepdim=True)
    exp_scores = (scores - scores_max).exp()
    out = (exp_scores * v.unsqueeze(1)).sum(2)
    # Wait, v is [1, T, d], exp_scores is [1, T, T]
    # out[b, i, c] = sum_j weights[b,i,j] * v[b,j,c]
    # exp_scores: [1, T, T], v: [1, T,
COMPILER/RUNTIME OUTPUT: TypeError: masked_fill() received an invalid combination of arguments - got (float, Tensor), but expected one of:
 * (Tensor mask, Tensor value)
      didn't match because some of the arguments have invalid types: (!float!, Tensor)
 * (Tensor mask, Number value)
      didn't match because some of the arguments have invalid types: (!float!, !Tensor!)
--- run g331-12 (opt-004 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, T, D = q.shape
    scale = D ** -0.5
    # scores: [B, T, T] via broadcasting
    scores = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) * scale
    # causal mask: write into output, no cat
    mask = torch.ones(T, T, device=q.device, dtype=torch.float32).triu(1)
    scores = scores.masked_fill(-torch.inf, mask.bool())
    # softmax with max subtraction
    mx = scores.amax(-1, keepdim=True)
    w = (scores - mx).exp()
    w = w / w.sum(-1, keepdim=True)
    # out: [B, T, D] via broadcasting
    return (w.unsqueeze(-1) * v.unsqueeze(1)).sum(2)
COMPILER/RUNTIME OUTPUT: TypeError: masked_fill() received an invalid combination of arguments - got (float, Tensor), but expected one of:
 * (Tensor mask, Tensor value)
      didn't match because some of the arguments have invalid types: (!float!, Tensor)
 * (Tensor mask, Number value)
      didn't match because some of the arguments have invalid types: (!float!, !Tensor!)
--- run g331-13 (opt-004 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, T, D = q.shape
    scale = D ** -0.5
    # scores[b,i,j] = sum_d q[b,i,d]*k[b,j,d]
    scores = (q[:, :, None, :] * k[:, None, :, :]).sum(-1) * scale
    # causal mask: keep j<=i, mask j>i
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=q.device))
    scores = torch.where(causal, scores, torch.tensor(float('-inf'), device=q.device))
    # softmax
    m = torch.amax(scores, -1, keepdim=True)
    e = torch.exp(scores - m)
    out = (e * v[:, None, :, :]).sum(-2) / e.sum(-1, keepdim=True)
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (33) must match the size of tensor b (66) at non-singleton dimension 3
--- run g331-14 (opt-005 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.float().reshape(1, 64, 64) * s).reshape(1, 4096)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-15 (opt-005 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.float() * s).reshape(1, -1)
COMPILER/RUNTIME OUTPUT: uniform: shape (1, 262144) != golden (1, 4096)
--- run g331-16 (opt-004 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    # q, k, v: [B, T, d_k]
    B, T, d = q.shape
    scale = d ** -0.5

    # scores[b,i,j] = sum_c q[b,i,c] * k[b,j,c]
    # Use broadcasting: [B,T,1,d] * [B,1,T,d] -> [B,T,T,d], sum over d
    scores = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) * scale

    # Causal mask: strictly upper triangle -> -inf
    # Create mask with triu (or manual)
    mask = torch.triu(1, T, T, device=q.device, dtype=torch.bool)
    scores = scores.masked_fill(-float('inf'), mask)

    # Softmax: subtract max for numerical stability
    row_max = scores.amax(-1, keepdim=True)
    exp_scores = (scores - row_max).exp()
    out = (exp_scores * v.unsqueeze(1)).sum(2) / exp_scores.sum(-1, keepdim=True)
    return out
COMPILER/RUNTIME OUTPUT: TypeError: triu() takes from 1 to 2 positional arguments but 3 were given
--- run g331-17 (opt-005 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.float().reshape(1, -1, 64) * s).reshape(1, -1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-18 (opt-005 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.float().reshape(1, 64, 64) * s).reshape(1, 4096)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-19 (opt-006 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q * s).flatten(1)
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (4) must match the size of tensor b (128) at non-singleton dimension 1
--- run g331-20 (opt-006 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.float() * s).reshape(q.shape)
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (4) must match the size of tensor b (128) at non-singleton dimension 1
--- run g331-21 (opt-006 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.float() * s).view(q.shape)
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (4) must match the size of tensor b (128) at non-singleton dimension 1
--- run g331-22 (opt-006 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q * s).view(4, 8192)
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (4) must match the size of tensor b (128) at non-singleton dimension 1
--- run g331-23 (opt-007 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.reshape(q.shape[0], -1, 64) * s).reshape(q.shape)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-24 (opt-007 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.float() * s).reshape(q.shape)
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (16) must match the size of tensor b (32) at non-singleton dimension 1
--- run g331-25 (opt-007 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows, cols = q.shape
    groups = cols // 64
    return (q.float() * s).view(rows, cols)
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (16) must match the size of tensor b (32) at non-singleton dimension 1
--- run g331-26 (opt-008 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q * s).reshape(q.shape)
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (3) must match the size of tensor b (65) at non-singleton dimension 1
--- run g331-27 (opt-008 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s): return (q.float() * s).reshape(q.shape)
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (3) must match the size of tensor b (65) at non-singleton dimension 1
--- run g331-28 (opt-007 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.float().reshape(16, 32, 64) * s).reshape(16, 2048)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-29 (opt-008 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    r = q.shape[0]
    return (q.float() * s).view(r, -1)
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (3) must match the size of tensor b (65) at non-singleton dimension 1
--- run g331-30 (opt-008 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q * s).reshape(q.shape)
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (3) must match the size of tensor b (65) at non-singleton dimension 1
--- run g331-31 (opt-009 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5*x*(1+tanh(0.7978845608*(x+0.044715*x*x*x)))
COMPILER/RUNTIME OUTPUT: NameError: name 'tanh' is not defined
--- run g331-32 (opt-009 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-33 (opt-009 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-34 (opt-009 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return x * torch.sigmoid(1.702 * (x + 0.044715 * x * x * x))
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g331-35 (opt-004 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, T, D = q.shape
    scale = D ** -0.5
    # QK^T via broadcasting: [B,T,D,1] * [B,1,T,D] -> sum over D
    scores = ((q[..., :, None] * k[..., None, :]).sum(-2)) * scale
    # causal mask: keep j <= i
    mask = torch.arange(T, device=q.device)
    scores = scores + (mask[None, None, :] > mask[None, :, None]).float() * -1e9
    # softmax
    m = scores.amax(-1, keepdim=True)
    w = (scores - m).exp()
    w = w / w.sum(-1, keepdim=True)
    # weighted sum over keys: [B,T,T] * [B,1,T,D] -> sum over keys
    return (w[..., :, None] * v[:, None, :, :]).sum(-2)
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (66) must match the size of tensor b (33) at non-singleton dimension 2
--- run g331-36 (opt-010 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-37 (opt-010 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-38 (opt-010 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    inner = 0.7978845608 * (x + 0.044715 * x * x * x)
    return 0.5 * x * (1.0 + torch.tanh(inner))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-39 (opt-011 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return x * 0.5 * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-40 (opt-010 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-41 (opt-011 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    k = (2.0 / math.pi) ** 0.5
    inner = k * (x + 0.044715 * x * x * x)
    return 0.5 * x * (1.0 + torch.tanh(inner))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-42 (opt-011 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-43 (opt-011 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-44 (opt-012 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    k = (2 / math.pi) ** 0.5
    inner = k * (x + 0.044715 * x * x * x)
    return 0.5 * x * (1 + torch.tanh(inner))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-45 (opt-012 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-46 (opt-012 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-47 (opt-012 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-48 (opt-013 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a[:, :, None] * b[None, :, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-49 (opt-013 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a[:, :, None] * b[None, :, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-50 (opt-013 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-51 (opt-013 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a[..., :, None] * b[None, ...]).sum(-2)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-52 (opt-014 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a[:, :, None] * b[None, :, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-53 (opt-014 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-54 (opt-014 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a[:, :, None] * b[None, :, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-55 (opt-014 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a[:, :, None] * b[None, :, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-56 (opt-016 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a[:, :, None] * b[None, :, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-57 (opt-016 | family gemm | turn 1)
CODE:
def forward(a, b):
    # a: [M, K], b: [K, N] -> out: [M, N]
    return (a[..., :, None] * b[None, :, :]).sum(-2)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-58 (opt-016 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-59 (opt-016 | family gemm | turn 1)
CODE:
def forward(a, b):
    # a: [M, K], b: [K, N] -> out: [M, N]
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-60 (opt-017 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-61 (opt-017 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-62 (opt-017 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-63 (opt-017 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-64 (opt-015 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a[:, :, None] * b[None, :, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-65 (opt-015 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a[..., :, None] * b[None, :, :]).sum(-2)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-66 (opt-015 | family gemm | turn 1)
CODE:
def forward(a, b):
    # a: [M, K], b: [K, N]
    # Use broadcasting: a[:, :, None] * b[None, :, :] -> [M, K, N], then sum over K
    return (a[:, :, None] * b[None, :, :]).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-67 (opt-015 | family gemm | turn 1)
CODE:
def forward(a, b):
    # a: [M, K], b: [K, N]
    # out[i,j] = sum_k a[i,k] * b[k,j]
    # Expand a to [M, K, N] and multiply by b[None, :, j] -> [M, K, N]
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-68 (opt-018 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-69 (opt-018 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-70 (opt-019 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-71 (opt-019 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x[None, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-72 (opt-018 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-73 (opt-018 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-74 (opt-019 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-75 (opt-019 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-76 (opt-020 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-77 (opt-020 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-78 (opt-020 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-79 (opt-020 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-80 (opt-021 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((*k.shape[:-2], k.shape[-2] + k_new.shape[-2], k.shape[-1]))
    out[..., : k.shape[-2], :] = k
    out[..., k.shape[-2] :, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-81 (opt-021 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    n = k.size(-2)
    m = k_new.size(-2)
    out = k.new_empty((*k.shape[:-2], n + m, k.size(-1)))
    out[..., :n, :] = k
    out[..., n:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-82 (opt-021 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((*k.shape[:-2], k.shape[-2] + k_new.shape[-2], k.shape[-1]))
    out[..., : k.shape[-2], :] = k
    out[..., k.shape[-2] :, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-83 (opt-021 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((*k.shape[:-2], k.shape[-2] + k_new.shape[-2], k.shape[-1]))
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-84 (opt-022 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    n = k.shape[-2]
    out = k.new_empty(*k.shape[:-2], n + k_new.shape[-2], k.shape[-1])
    out[..., :n, :] = k
    out[..., n:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-85 (opt-022 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((*k.shape[:-2], k.shape[-2] + k_new.shape[-2], k.shape[-1]))
    out[..., : k.shape[-2], :] = k
    out[..., k.shape[-2] :, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-86 (opt-022 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    n = k.size(-2) + k_new.size(-2)
    out = k.new_empty((*k.shape[:-2], n, k.size(-1)))
    out[..., :k.size(-2), :] = k
    out[..., k.size(-2):, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-87 (opt-022 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((*k.shape[:-2], k.shape[-2] + k_new.shape[-2], k.shape[-1]))
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-88 (opt-023 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((*k.shape[:-2], k.shape[-2] + k_new.shape[-2], k.shape[-1]))
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-89 (opt-023 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((*k.shape[:-2], k.shape[-2] + k_new.shape[-2], k.shape[-1]))
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-90 (opt-023 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((*k.shape[:-2], k.shape[-2] + k_new.shape[-2], k.shape[-1]))
    out[..., : k.shape[-2], :] = k
    out[..., k.shape[-2] :, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-91 (opt-023 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    n = k.size(-2)
    m = k_new.size(-2)
    out = k.new_empty((*k.shape[:-2], n + m, k.size(-1)))
    out[..., :n, :] = k
    out[..., n:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-92 (opt-024 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty(k.shape[:-2] + (k.shape[-2] + k_new.shape[-2], k.shape[-1]))
    out[..., : k.shape[-2], :] = k
    out[..., k.shape[-2] :, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-93 (opt-024 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((*k.shape[:-2], k.shape[-2] + k_new.shape[-2], k.shape[-1]))
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-94 (opt-024 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((*k.shape[:-2], k.shape[-2] + k_new.shape[-2], k.shape[-1]))
    out[..., :k.shape[-2], :] = k
    out[..., k.shape[-2]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-95 (opt-024 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((*k.shape[:-2], k.shape[-2] + k_new.shape[-2], k.shape[-1]))
    out[..., : k.shape[-2], :] = k
    out[..., k.shape[-2] :, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-96 (opt-025 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    m = x.mean(-1, keepdim=True)
    v = x.var(-1, unbiased=False, keepdim=True)
    return (x - m) * torch.rsqrt(v + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-97 (opt-025 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    inv = (x - mu).pow(2).mean(-1, keepdim=True).add(1e-5).rsqrt()
    return (x - mu) * inv * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-98 (opt-025 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = x.sub(mu).pow(2).mean(-1, keepdim=True)
    return (x - mu) / (var + 1e-5).sqrt() * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-99 (opt-025 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return (x - mu) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-100 (opt-026 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    return (x - mu) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-101 (opt-026 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    return (x - mu) * torch.rsqrt(x.var(-1, keepdim=True, unbiased=False) + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-102 (opt-026 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    m = x.mean(-1, keepdim=True)
    v = x.var(-1, unbiased=False, keepdim=True)
    return (x - m) * torch.rsqrt(v + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-103 (opt-026 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    m = x.mean(-1, keepdim=True)
    v = x.var(-1, keepdim=True, unbiased=False)
    return (x - m) * torch.rsqrt(v + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-104 (opt-027 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    x = x - mu
    out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * w + b
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-105 (opt-027 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    return (x - mu) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-106 (opt-027 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    return (x - mu) / (var + 1e-5).sqrt() * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-107 (opt-027 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    return (x - mu) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-108 (opt-028 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    return (x - mu) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: extremes: output mismatch
--- run g331-109 (opt-028 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    return (x - mu) / (var + 1e-5).sqrt() * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-110 (opt-028 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    return (x - mu) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: extremes: output mismatch
--- run g331-111 (opt-028 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    return (x - mu) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: extremes: output mismatch
--- run g331-112 (opt-029 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    xg = x.unflatten(-1, x.size(-1) // 64, 64)
    s = xg.abs().amax(-1, True).clamp(min=1e-8) / 7.0
    return xg / s
COMPILER/RUNTIME OUTPUT: TypeError: Tensor.unflatten() takes 3 positional arguments but 4 were given
--- run g331-113 (opt-029 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    xg = x.reshape(*x.shape[:-1], -1, 64)
    s = xg.abs().amax(-1, keepdim=True) / 7.0
    s = torch.where(s > 0, s, torch.ones_like(s))
    return torch.round(xg / s).clamp(-8, 7).to(torch.int8)
COMPILER/RUNTIME OUTPUT: RuntimeError: Char did not match Float
--- run g331-114 (opt-029 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[-1] // 64
    xg = x.reshape(*x.shape[:-1], G, 64)
    s = xg.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7.0
    return ((xg / s).round().clamp(-8, 7).to(torch.int8), s)
COMPILER/RUNTIME OUTPUT: uniform: non-tensor output
--- run g331-115 (opt-029 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[-1] // 64
    g = x.reshape(*x.shape[:-1], G, 64)
    s = g.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7.0
    out = (g / s).round().clamp(-8, 7)
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-116 (opt-030 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    g = x.reshape(x.shape[:-1] + [x.shape[-1] // 64])
    amax = g.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    s = amax / 7.0
    q = torch.round(g / s).clamp(-8, 7)
    return q.to(torch.int8)
COMPILER/RUNTIME OUTPUT: TypeError: can only concatenate tuple (not list) to torch.Size
--- run g331-117 (opt-030 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G, N = x.shape
    ng = N // 64
    xg = x.reshape(G, ng, 64)
    s = xg.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7.0
    q = (xg / s).round().clamp(-8, 7)
    return q.to(torch.int8)
COMPILER/RUNTIME OUTPUT: RuntimeError: Char did not match Float
--- run g331-118 (opt-030 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[-1] // 64
    g = x.unflatten(1, G, 64)
    s = g.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7.0
    q = torch.round(g / s).clamp(-8, 7)
    return (q + 8).to(torch.uint8)
COMPILER/RUNTIME OUTPUT: TypeError: Tensor.unflatten() takes 3 positional arguments but 4 were given
--- run g331-119 (opt-030 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[-1] // 64
    g = x.reshape(x.shape[:-1] + (G, 64))
    s = g.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7.0
    out = (g / s).round().clamp(-8, 7).to(torch.int8)
    return out, s
COMPILER/RUNTIME OUTPUT: uniform: non-tensor output
--- run g331-120 (opt-031 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    x = x.float()
    n = x.shape[-1]
    G = (n + 63) // 64
    xp = x
    if n % 64 != 0:
        pad = G * 64 - n
        xp = torch.nn.functional.pad(x, [0, pad])
    g = xp.unflatten(-1, G, 64)
    a = g.abs().amax(-1)
    s = torch.clamp(a / 7.0, min=1e-8)
    out = torch.clamp(torch.round(g / s), -8, 7)
    return out.to(torch.int8)
COMPILER/RUNTIME OUTPUT: banned fused-op delegation: torch.nn.functional.pad
--- run g331-121 (opt-031 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[-1] // 64
    g = x.reshape(x.shape[:-1] + (G, 64))
    s = g.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7.0
    out = (g / s).round().clamp(-8, 7).to(torch.int8)
    return out, s
COMPILER/RUNTIME OUTPUT: uniform: non-tensor output
--- run g331-122 (opt-031 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    # x: [16, 2048], group_size=64, 32 groups
    G = x.shape[-1] // 64
    xg = x.reshape(x.shape[:-1] + (G, 64))
    amax = xg.abs().amax(-1, keepdim=True)
    s = amax / 7.0
    s = torch.where(s > 0, s, torch.ones_like(s))
    out = torch.round(xg / s).clamp(-8, 7)
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-123 (opt-031 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[-1] // 64
    g = x.reshape(*x.shape[:-1], G, 64)
    amax = g.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    s = amax / 7.0
    q = torch.clamp(torch.round(g / s), -8, 7)
    return (q + 8).to(torch.uint8)
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g331-124 (opt-032 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[-1] // 64
    xg = x.reshape(*x.shape[:-1], G, 64)
    s = xg.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7.0
    q = torch.clamp(torch.round(xg / s), -8, 7)
    return q.to(torch.int8), s
COMPILER/RUNTIME OUTPUT: uniform: non-tensor output
--- run g331-125 (opt-032 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[-1] // 64
    xg = x.reshape(*x.shape[:-1], G, 64)
    s = xg.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7.0
    q = (xg / s).round().clamp(-8, 7)
    return (q, s)
COMPILER/RUNTIME OUTPUT: uniform: non-tensor output
--- run g331-126 (opt-033 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-127 (opt-032 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    xg = x.reshape(3, -1, 64).abs()
    s = xg.amax(-1, keepdim=True).clamp(min=1e-8) / 7.0
    xq = torch.round(x / s).clamp(-8, 7)
    return (xq, s)
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (3) must match the size of tensor b (65) at non-singleton dimension 1
--- run g331-128 (opt-033 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-129 (opt-032 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    # x: [3, 4160], group_size=64, num_groups=65
    xg = x.reshape(3, 65, 64)
    amax = xg.abs().amax(-1, keepdim=True)
    s = amax / 7.0
    s = torch.where(s > 0, s, torch.ones_like(s))
    out = torch.round(xg / s).clamp(-8, 7)
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-130 (opt-033 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-131 (opt-033 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-132 (opt-034 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    inv = (x.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt()
    return x * inv * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-133 (opt-034 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-134 (opt-034 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-135 (opt-034 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-136 (opt-035 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-137 (opt-035 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-138 (opt-035 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-139 (opt-036 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-140 (opt-035 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-141 (opt-036 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-142 (opt-036 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-143 (opt-036 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-144 (opt-037 | family rope | turn 1)
CODE:
def forward(q, t):
    half = q.shape[-1] // 2
    n = q.shape[-2]
    cos_t = torch.cos(t[:n])
    sin_t = torch.sin(t[:n])
    a, b = q[..., :half], q[..., half:]
    out = q.clone()
    out[..., :half] = a * cos_t - b * sin_t
    out[..., half:] = b * cos_t + a * sin_t
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-145 (opt-037 | family rope | turn 1)
CODE:
def forward(q, t):
    n, h, s, d = q.shape
    half = d // 2
    # t: [S, half] -> [1, 1, S, half]
    t = t[:s].unsqueeze(0).unsqueeze(1)
    cos, sin = t.cos(), t.sin()
    a, b = q[..., :half], q[..., half:]
    out = q.clone()
    out[..., :half] = a * cos - b * sin
    out[..., half:] = b * cos + a * sin
    return out
COMPILER/RUNTIME OUTPUT: ValueError: not enough values to unpack (expected 4, got 3)
--- run g331-146 (opt-038 | family rope | turn 1)
CODE:
def forward(q, t):
    n = q.shape[-2]
    c = torch.cos(t[:n])
    s = torch.sin(t[:n])
    a, b = q.chunk(2, dim=-1)
    return torch.stack((a * c - b * s, b * c + a * s), -3).flatten(-3)
COMPILER/RUNTIME OUTPUT: banned call: torch.stack
--- run g331-147 (opt-037 | family rope | turn 1)
CODE:
def forward(q, t):
    # t: [seq, half_dim] -> expand to [1, seq, half_dim]
    T = q.size(-2)
    H = q.size(-3)
    half = t.size(-1)
    cos_t = torch.cos(t[:T]).unsqueeze(0)  # [1, T, half]
    sin_t = torch.sin(t[:T]).unsqueeze(0)

    # split last dim
    x1 = q[..., :half]
    x2 = q[..., half:]

    # rotate: out1 = x1*cos - x2*sin, out2 = x1*sin + x2*cos
    r1 = x1 * cos_t - x2 * sin_t
    r2 = x2 * cos_t + x1 * sin_t

    # interleave back without cat: preallocate and slice-assign
    out = torch.empty_like(q)
    out[..., :half] = r1
    out[..., half:] = r2
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-148 (opt-038 | family rope | turn 1)
CODE:
def forward(q, t):
    cos_t = torch.cos(t)
    sin_t = torch.sin(t)
    h = q.shape[-1] // 2
    a = q[..., :h]
    b = q[..., h:]
    out = torch.empty_like(q)
    out[..., :h] = a * cos_t - b * sin_t
    out[..., h:] = b * cos_t + a * sin_t
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (16) must match the size of tensor b (128) at non-singleton dimension 1
--- run g331-149 (opt-038 | family rope | turn 1)
CODE:
def forward(q, t):
    # q: [4, 16, 256], t: [128, 128]
    cos_t = t.cos()
    sin_t = t.sin()
    h = q.shape[-1] // 2
    # broadcast t to q's leading dims (q[:-2] + [seq])
COMPILER/RUNTIME OUTPUT: uniform: non-tensor output
--- run g331-150 (opt-038 | family rope | turn 1)
CODE:
def forward(q, t):
    T = q.shape[-2]
    H = q.shape[-3]
    rot = t[:T]
    cos, sin = rot.cos(), rot.sin()
    half = q.shape[-1] // 2
    a, b = q[..., :half], q[..., half:]
    out = torch.empty_like(q)
    out[..., :half] = a * cos - b * sin
    out[..., half:] = b * cos + a * sin
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-151 (opt-039 | family rope | turn 1)
CODE:
def forward(q, t):
    cos, sin = t.cos(), t.sin()
    x, y = q[..., : q.shape[-1] // 2], q[..., q.shape[-1] // 2 :]
    out = torch.empty_like(q)
    out[..., : q.shape[-1] // 2] = x * cos - y * sin
    out[..., q.shape[-1] // 2 :] = y * cos + x * sin
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (4) must match the size of tensor b (256) at non-singleton dimension 1
--- run g331-152 (opt-037 | family rope | turn 1)
CODE:
def forward(q, t):
    # q: [B, H, S, D], t: [S, 2] (rotation table with angles)
    # Split q in half along last dim
    half = q.shape[-1] // 2
    a, b = q[..., :half], q[..., half:]
    
    # cos/sin from t, expand to broadcast
    cos_t = torch.cos(t)
    sin_t = torch.sin(t)
    
    # Broadcast: q is [B, H, S, D], t is [S, 2]
    # We need cos/sin broadcast over B, H, and half
    # t: [S, 2] -> split to cos/sin, then unsqueeze for broadcasting
    # cos_t, sin_t: [S] each -> reshape to [1, 1, S]
    if cos_t.dim() == 2:
        cos_t = cos_t[:, 0]
        sin_t = sin_t[:, 1]
    # Now cos_t, sin_t: [S]
    # Reshape for broadcasting with q [B, H, S, half]
    cos_t = cos_t.unsqueeze(0).unsqueeze(0)  # [1, 1, S]
    sin_t = sin_t.unsqueeze(0).unsqueeze(0)  # [1, 1, S]
    
    out_a = a * cos_t - b * sin_t
    out_b = a * sin_t + b * cos_t
    
    # Interleave or concat - but cat is banned, so use preallocated output
    out = torch.empty_like(q)
    out[..., :half] = out_a
    out[..., half:] = out_b
    return out
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g331-153 (opt-039 | family rope | turn 1)
CODE:
def forward(q, t):
    # q: [1, 4, 512], t: [256, 256]
    # Broadcast t to q's shape (last dim of q indexes into t's rows)
    cos_t = torch.cos(t)[: q.shape[-2]]
    sin_t = torch.sin(t)[: q.shape[-2]]
    half = q.shape[-1] // 2
    a, b = q[..., :half], q[..., half:]
    # Preallocate output, fill halves via slices (no cat)
    out = torch.empty_like(q)
    out[..., :half] = a * cos_t - b * sin_t
    out[..., half:] = b * cos_t + a * sin_t
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-154 (opt-040 | family rope | turn 1)
CODE:
def forward(q, t):
    # q: [3, 6, 130], t: [66, 65]
    # broadcast t to [3, 6, 65]
    t = t[:6].unsqueeze(0).expand(3, -1, -1)
    cos, sin = t.cos(), t.sin()
    a, b = q[..., :65], q[..., 65:]
    return (a*cos - b*sin, a*sin + b*cos)
COMPILER/RUNTIME OUTPUT: uniform: non-tensor output
--- run g331-155 (opt-039 | family rope | turn 1)
CODE:
def forward(q, t):
    # t: [seq, 2] -> cos/sin of shape [seq, head_dim//2]
    cos = torch.cos(t)
    sin = torch.sin(t)
    # Broadcast to q's shape: [1, seq, head_dim//2]
    cos = cos[None, :, None, :]
    sin = sin[None, :, None, :]
    # Split last dim (head_dim) in halves
    a, b = q[..., : q.shape[-1] // 2], q[..., q.shape[-1] // 2:]
    # Preallocate output and write rotated halves via slice assignment (no cat)
    out = torch.empty_like(q)
    out[..., : q.shape[-1] // 2] = a * cos - b * sin
    out[..., q.shape[-1] // 2:] = b * cos + a * sin
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The expanded size of the tensor (1) must match the existing size (256) at non-singleton dimension 0.  Target sizes: [1, 4, 256].  Tensor sizes: [256, 4, 256]
--- run g331-156 (opt-040 | family rope | turn 1)
CODE:
def forward(q, t):
    # t: [66, 65] -> [65, 1]
    cos = torch.cos(t)[:, :-1]
    sin = torch.sin(t)[:, :-1]
    # q: [3, 6, 130] -> [3, 6, 65, 2]
    q = q.reshape(*q.shape[:-1], -1, 2)
    out = torch.empty_like(q)
    out[..., 0] = q[..., 0] * cos - q[..., 1] * sin
    out[..., 1] = q[..., 0] * sin + q[..., 1] * cos
    return out.reshape(*q.shape[:-2], -1)
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (65) must match the size of tensor b (64) at non-singleton dimension 2
--- run g331-157 (opt-041 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-158 (opt-041 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-159 (opt-040 | family rope | turn 1)
CODE:
def forward(q, t):
    H, D = q.shape[-3], q.shape[-1]
    half = D // 2
    pos = torch.arange(q.shape[-2], device=q.device)
    theta = t[pos]
    cos, sin = torch.cos(theta), torch.sin(theta)
    cos = cos[None, None, ...]
    sin = sin[None, None, ...]
    a = q[..., :half]
    b = q[..., half:]
    out = torch.empty_like(q)
    out[..., :half] = a * cos - b * sin
    out[..., half:] = b * cos + a * sin
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-160 (opt-041 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return torch.add(torch.mul(x, s), y)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-161 (opt-041 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-162 (opt-042 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return torch.addcmul(y, x, s)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-163 (opt-042 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return torch.addcmul(y, x, s)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-164 (opt-042 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-165 (opt-043 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-166 (opt-042 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return torch.addcmul(y, x, s)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-167 (opt-043 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-168 (opt-039 | family rope | turn 1)
CODE:
def forward(q, t):
    # t: [seq, head_dim/2] -> broadcast to q [batch, heads, seq, head_dim]
    # Expand t to match q's leading dims
    t = t[: q.shape[2]]  # [seq, half_dim]
    # Create broadcast shape: [1, 1, seq, half_dim]
    # q is [1, 4, 512, head_dim] - need to broadcast t over batch and heads
    # t is [256, 256] but we only need [seq, half_dim] where half_dim = q.shape[-1]//2
    half = q.shape[-1] // 2
    # t is [seq, seq] - use diagonal or take first half_dim columns
    # Actually t is the rotation table [seq, half_dim] typically, but shape says [256,256]
    # With seq=512... t is [256, 256], q seq dim is 512
    # t likely represents positions, use it as [seq, half_dim] by taking appropriate slice
    # t: [256, 256] - half_dim = q.shape[-1]//2. Let's assume t is [seq, half_dim] where half=256
    # q: [1, 4, 512, 512] so half=256, and t is [256, 256]
    # Actually t should be [seq, half_dim] = [512, 256]... but shape is [256,256]
    # Let's just use t as given: [256, 256], half_dim=256, so t is [seq?, half_dim]
    # We need t broadcastable with q[..., :half] which is [1, 4, 512, 256]
    # t [256, 256] can broadcast with [1, 4, 512, 256] -> need [1, 1, seq, half]
    # t has shape [256, 256], we need to expand
COMPILER/RUNTIME OUTPUT: uniform: non-tensor output
--- run g331-169 (opt-043 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return torch.addcmul(y, x, s)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-170 (opt-043 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-171 (opt-040 | family rope | turn 1)
CODE:
(no source emitted - generation produced no kernel)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-172 (opt-044 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-173 (opt-044 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return torch.addcmul(y, x, s)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-174 (opt-044 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return torch.addcmul(y, x, s)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-175 (opt-044 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-176 (opt-045 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-177 (opt-045 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-178 (opt-045 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-179 (opt-045 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-180 (opt-046 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-181 (opt-046 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-182 (opt-046 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-183 (opt-046 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-184 (opt-047 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-185 (opt-047 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-186 (opt-047 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-187 (opt-047 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-188 (opt-048 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-189 (opt-048 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-190 (opt-048 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-191 (opt-048 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-192 (opt-049 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-193 (opt-049 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-194 (opt-049 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-195 (opt-049 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-196 (opt-050 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-197 (opt-050 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-198 (opt-050 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-199 (opt-050 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-200 (opt-051 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-201 (opt-051 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-202 (opt-051 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-203 (opt-051 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-204 (opt-052 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    x = x - m
    e = x.exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-205 (opt-052 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-206 (opt-052 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-207 (opt-052 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-208 (opt-053 | family topk8 | turn 1)
CODE:
def forward(w):
    v, i = torch.sort(w, descending=True, stable=True)
    v = v[..., :8]
    return torch.exp(v) / (torch.exp(v).sum(-1, keepdim=True))
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g331-209 (opt-053 | family topk8 | turn 1)
CODE:
def forward(w):
    v, i = torch.sort(w, dim=-1, descending=True)
    v = v[..., :8]
    return v / v.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-210 (opt-053 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, idx = torch.sort(w, descending=True, stable=True)
    v = vals[..., :8].clamp(min=1e-38)
    return v / v.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-211 (opt-053 | family topk8 | turn 1)
CODE:
def forward(w):
    v, i = torch.sort(w, dim=-1, descending=True)
    v = v[..., :8]
    v = torch.clamp(v, min=1e-20)
    return v / v.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-212 (opt-054 | family topk8 | turn 1)
CODE:
def forward(w):
    v, _ = torch.sort(w, descending=True, stable=True)
    v = v[..., :8]
    return v / v.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-213 (opt-054 | family topk8 | turn 1)
CODE:
def forward(w):
    v, i = torch.sort(w, dim=-1, descending=True)
    v = v[..., :8]
    return torch.exp(v) / torch.exp(v).sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g331-214 (opt-054 | family topk8 | turn 1)
CODE:
def forward(w):
    v, _ = torch.sort(w, dim=-1, descending=True)
    v = v[..., :8]
    v = torch.exp(v - v[..., :1])
    return v / v.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g331-215 (opt-055 | family topk8 | turn 1)
CODE:
def forward(w):
    v, i = torch.sort(w, dim=-1, descending=True)
    t = v[..., :8]
    return torch.exp(t) / (torch.exp(t).sum(-1, keepdim=True))
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g331-216 (opt-054 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return torch.exp(top - top.amax(-1, keepdim=True))
    
# Fix: need normalization, let me redo properly

def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    shifted = top - top.amax(-1, keepdim=True)
    exps = torch.exp(shifted)
    return exps / exps.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g331-217 (opt-055 | family topk8 | turn 1)
CODE:
def forward(w):
    v, i = torch.sort(w, -1, True)
    v8 = v[..., :8]
    return v8 / (v8.sum(-1, keepdim=True) + 1e-10)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-218 (opt-055 | family topk8 | turn 1)
CODE:
def forward(w):
    v, _ = torch.sort(w, dim=-1, descending=True)
    t = v[..., :8]
    return t / (t.sum(-1, keepdim=True) + 1e-38)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-219 (opt-055 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    t = vals[..., :8]
    return torch.exp(t) / torch.exp(t).sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g331-220 (opt-056 | family topk8 | turn 1)
CODE:
def forward(w):
    k = 8
    v, _ = torch.sort(w, dim=-1, descending=True)
    v = v[..., :k]
    return v / v.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-221 (opt-056 | family topk8 | turn 1)
CODE:
def forward(w):
    v, _ = torch.sort(w, dim=-1, descending=True)
    t = v[..., :8]
    return torch.exp(t - t[..., :1]) / torch.sum(torch.exp(t - t[..., :1]), -1, keepdim=True)
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g331-222 (opt-056 | family topk8 | turn 1)
CODE:
def forward(w):
    v, _ = torch.sort(w, dim=-1, descending=True)
    v = v[..., :8]
    return torch.exp(v) / torch.exp(v).sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g331-223 (opt-057 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-224 (opt-057 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-225 (opt-057 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-226 (opt-056 | family topk8 | turn 1)
CODE:
def forward(w):
    v, _ = torch.sort(w, dim=-1, descending=True)
    v = v[..., :8]
    return v / (v.sum(-1, keepdim=True) + 1e-9)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-227 (opt-057 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-228 (opt-058 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-229 (opt-058 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-230 (opt-058 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-231 (opt-058 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-232 (opt-059 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-233 (opt-059 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-234 (opt-059 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-235 (opt-059 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-236 (opt-060 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-237 (opt-060 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-238 (opt-060 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g331-239 (opt-060 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
=== GENERATION g34 (240 runs) ===
--- run g34-0 (opt-001 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, T, d = q.shape
    scale = 1.0 / math.sqrt(d)
    # q: [B, T, d], k: [B, T, d] -> scores: [B, T, T]
    # Manual batch matmul via broadcast + sum over contraction dim
    scores = (q.unsqueeze(3) * k.unsqueeze(2)).sum(-1) * scale
    # Causal mask: strictly upper triangle -> -inf
    idx = torch.arange(T, device=q.device)
    mask = idx[None, :] > idx[:, None]
    scores = scores.masked_fill(-float("inf"), mask)
    # Softmax from scratch
    scores = scores - scores.amax(-1, keepdim=True)
    ex = torch.exp(scores)
    out = (ex.unsqueeze(3) * v.unsqueeze(1)).sum(2) / ex.sum(-1, keepdim=True)
    return out
COMPILER/RUNTIME OUTPUT: TypeError: masked_fill() received an invalid combination of arguments - got (float, Tensor), but expected one of:
 * (Tensor mask, Tensor value)
      didn't match because some of the arguments have invalid types: (!float!, Tensor)
 * (Tensor mask, Number value)
      didn't match because some of the arguments have invalid types: (!float!, !Tensor!)
--- run g34-1 (opt-002 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, T, D = q.shape
    scale = 1.0 / math.sqrt(float(D))
    # q: [B,T,D], k: [B,T,D] -> scores [B,T,T]
    # broadcast q [B,T,1,D] * k [B,1,T,D] -> [B,T,T,D], sum over D
    scores = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) * scale
    # causal mask: strictly upper triangle -> -inf
    causal = torch.triu(ones=(T, T), diagonal=1).to(scores.device)
    scores = scores + causal * float("-inf")
    # softmax (manual, numerically stable)
    m = scores.amax(-1, keepdim=True).clamp(min=-1e20)
    s = (scores - m).exp()
    out = (s * v.unsqueeze(1)).sum(3)
    out = out / s.sum(-1, keepdim=True)
    return out
COMPILER/RUNTIME OUTPUT: TypeError: triu() missing 1 required positional arguments: "input"
--- run g34-2 (opt-002 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, S, d = q.shape
    scale = 1.0 / (d ** 0.5)
    # scores[b, i, j] = sum_d q[b, i, d] * k[b, j, d]
    # (B, S, 1, d) * (B, 1, S, d) -> sum over d -> (B, S, S)
    scores = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) * scale
    # causal mask: zero out the lower-triangular part
    mask = torch.triu(1, device=q.device, dtype=q.dtype).bool()
    scores = scores.masked_fill(mask, float("-inf"))
    # numerically stable softmax
    m = scores.amax(-1, keepdim=True).values
    w = torch.exp(scores - m)
    out = (w.unsqueeze(-1) * v.unsqueeze(1)).sum(2) / w.sum(-1, keepdim=True)
    return out
COMPILER/RUNTIME OUTPUT: TypeError: triu(): argument 'input' (position 1) must be Tensor, not int
--- run g34-3 (opt-001 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, T, d = q.shape
    scale = 1.0 / (d ** 0.5)
    # scores[b,i,j] = sum over d of q[b,i,d]*k[b,j,d]
    # broadcast: [B,T,1,d] * [B,1,T,d] -> [B,T,T,d]
    # sum over d -> [B,T,T]
    scores = (q[:, :, None, :] * k[:, None, :, :]).sum(-1) * scale
    # causal mask: strictly-upper-triangle (j > i) -> -inf
    # build mask via arange comparison
    idx = torch.arange(T, device=q.device)
    mask = (idx[None, :] > idx[:, None]).to(scores.dtype)
    scores = scores.masked_fill(mask, float('-inf'))
    # softmax: subtract row-max for numerical stability
    row_max = scores.amax(-1, keepdim=True)
    # clamp nan (entirely masked rows won't happen with causal)
    row_max = torch.where(torch.isinf(row_max), torch.zeros_like(row_max), row_max)
    w = torch.exp(scores - row_max)
    w = w / w.sum(-1, keepdim=True)
    # out[b,i,:] = sum_j w[b,i,j]*v[b,j,:]
    # [B,T,T,1] * [B,1,T,d] -> [B,T,T,d], sum over j -> [B,T,d]
    out = (w[..., None] * v[:, None, :, :]).sum(2)
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: masked_fill only supports boolean masks, but got dtype Float
--- run g34-4 (opt-001 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, T, D = q.shape
    scale = 1.0 / math.sqrt(float(D))
    # scores[b,i,j] = sum_d q[b,i,d]*k[b,j,d]
    scores = (q.unsqueeze(3) * k.unsqueeze(2)).sum(-1) * scale
    # causal mask: write +inf then fill strictly-upper triangle with -inf
    mask = torch.full((T, T), float('inf'), device=q.device, dtype=q.dtype)
    mask = torch.triu(mask, diagonal=1)
    scores = scores - mask
    # numerically-stable softmax along last dim
    m, _ = scores.max(-1, keepdim=True)
    w = torch.exp(scores - m)
    w = w / w.sum(-1, keepdim=True)
    # out[b,i,d] = sum_j w[b,i,j]*v[b,j,d]
    return (w.unsqueeze(3) * v.unsqueeze(2)).sum(2)
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (64) must match the size of tensor b (32) at non-singleton dimension 2
--- run g34-5 (opt-002 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, T, D = q.shape
    # scores[b, i, j] = sum_d q[b, i, d] * k[b, j, d]
    # via broadcasting: [B,T,1,D] * [B,1,T,D] -> [B,T,T,D] -> sum over D
    scores = (q[:, :, None, :] * k[:, None, :, :]).sum(-1)
    scores = scores / math.sqrt(D)

    # Causal mask: where j > i set to -inf
    mask = torch.triu(1, device=q.device, dtype=q.dtype)
    scores = scores.masked_fill(mask, float("-inf"))

    # softmax: subtract row-max for numerical stability
    row_max = scores.amax(-1, keepdim=True).values
    p = torch.exp(scores - row_max)
    p = p / p.sum(-1, keepdim=True)

    # out[b, i, d] = sum_j p[b, i, j] * v[b, j, d]
    out = (p[..., :, None] * v[:, None, :, :]).sum(2)
    return out
COMPILER/RUNTIME OUTPUT: TypeError: triu(): argument 'input' (position 1) must be Tensor, not int
--- run g34-6 (opt-002 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, T, d = q.shape
    scale = 1.0 / math.sqrt(d)
    # scores[b, i, j] = sum_c q[b,i,c] * k[b,j,c] via broadcasting
    scores = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) * scale
    # causal mask: set j > i to -inf
    idx = torch.arange(T, device=q.device)
    mask = idx.unsqueeze(0) > idx.unsqueeze(1)
    scores = scores.masked_fill(float("-inf"), mask)
    # row-wise softmax
    row_max = scores.amax(-1, keepdim=True)
    row_max = torch.nan_to_num(row_max, 0.0)
    w = torch.exp(scores - row_max)
    w = w / w.sum(-1, keepdim=True)
    # out[b,i,c] = sum_j w[b,i,j] * v[b,j,c] via broadcasting
    return (w.unsqueeze(-1) * v.unsqueeze(1)).sum(2)
COMPILER/RUNTIME OUTPUT: TypeError: masked_fill() received an invalid combination of arguments - got (float, Tensor), but expected one of:
 * (Tensor mask, Tensor value)
      didn't match because some of the arguments have invalid types: (!float!, Tensor)
 * (Tensor mask, Number value)
      didn't match because some of the arguments have invalid types: (!float!, !Tensor!)
--- run g34-7 (opt-001 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, T, D = q.shape
    # q: [B, T, D], k: [B, T, D], v: [B, T, D]
    # scores = (q @ k^T) / sqrt(D) via einsum-free approach using broadcasting
    # q.unsqueeze(2): [B, T, 1, D], k.unsqueeze(1): [B, 1, T, D] -> broadcast -> [B, T, T, D]
    # sum over D -> [B, T, T]
    scale = 1.0 / (D ** 0.5)
    # Compute QK^T without matmul: (q_i . k_j) for all i,j
    # q: [B, T, D] -> [B, T, 1, D]
    # k: [B, T, D] -> [B, 1, T, D]
    scores = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1)  # [B, T, T]
    scores = scores * scale
    # Causal mask: strictly-upper-triangle -> -inf
    # Create mask: [T, T] where mask[i,j] = 1 if j > i
    mask = torch.triu(1, device=q.device, dtype=torch.float32)  # [T, T], 1 above diag
    # Wait, torch.triu might not exist. Use triu or triu_ 
    # Actually torch.triu exists as torch.triu. Let me use torch.arange comparison
    idx = torch.arange(T, device=q.device)
    causal = (idx.unsqueeze(0) >= idx.unsqueeze(1))  # [T, T], True where j <= i (lower triangle + diag)
    scores = scores.masked_fill(~causal, float("-inf"))  # [B, T, T]
    # Softmax along last dim
    # Numerical stability: subtract max
    max_vals = scores.amax(-1, keepdim=True)  # [B, T, 1]
    # Handle -inf rows (shouldn't happen with causal mask, diag always True)
    exp_scores = (scores - max_vals).exp()
COMPILER/RUNTIME OUTPUT: TypeError: triu(): argument 'input' (position 1) must be Tensor, not int
--- run g34-8 (opt-003 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, N, D = q.shape
    scale = 1.0 / (D ** 0.5)
    # scores[b, i, j] = sum_d q[b, i, d] * k[b, j, d]
    scores = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) * scale
    # causal mask: set strictly upper triangle to -inf
    idx = torch.arange(N, device=q.device)
    mask = idx.unsqueeze(0) > idx.unsqueeze(1)
    scores = scores.masked_fill(float('-inf'), mask)
    # softmax (numerically stable)
    mx = scores.amax(-1, keepdim=True).values
    e = (scores - mx).exp()
    out = (e.unsqueeze(-1) * v.unsqueeze(1)).sum(2) / e.sum(-1, keepdim=True)
    return out
COMPILER/RUNTIME OUTPUT: TypeError: masked_fill() received an invalid combination of arguments - got (float, Tensor), but expected one of:
 * (Tensor mask, Tensor value)
      didn't match because some of the arguments have invalid types: (!float!, Tensor)
 * (Tensor mask, Number value)
      didn't match because some of the arguments have invalid types: (!float!, !Tensor!)
--- run g34-9 (opt-003 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    # q, k, v: [1, 128, 64]
    # scores: [1, 128, 128]
    # Expand k for broadcasting: [1, 1, 64] * [1, 128, 1] -> [1, 128, 128]
    d_k = q.shape[-1]
    scale = 1.0 / (d_k ** 0.5)
    # q: [1, 128, 64] -> [1, 128, 1, 64]
    # k: [1, 128, 64] -> [1, 1, 128, 64]
    # sum over d_k -> [1, 128, 128]
    scores = (q.unsqueeze(3) * k.unsqueeze(1)).sum(-1) * scale
    # causal mask: set strictly upper triangle to -inf
    # indices: [128]
    idx = torch.arange(128, device=q.device, dtype=torch.int64)
    # mask: [128, 128] — True where j > i
    mask = idx.unsqueeze(0) > idx.unsqueeze(1)
    scores = scores.masked_fill(mask, float('-inf'))
    # softmax: subtract row max for stability
    row_max = scores.amax(-1, keepdim=True)
    w = (scores - row_max).exp()
    w = w / w.sum(-1, keepdim=True)
    # out = w @ v: w [1, 128, 128], v [1, 1, 128, 64]
    return (w.unsqueeze(3) * v.unsqueeze(1)).sum(2)
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (64) must match the size of tensor b (128) at non-singleton dimension 2
--- run g34-10 (opt-003 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    # q, k, v: [B, S, D]
    # Step 1: scores = (q @ k^T) / sqrt(d_k) via broadcasting
    # [B, S, 1] * [B, 1, S] -> [B, S, S]
    scores = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) * (q.shape[-1] ** -0.5)

    # Step 2: mask strictly-upper-triangle with -inf
    # torch.triu is not banned, but torch.tril/triu are not in the ban list
    # Use arange + comparison instead
    S = q.shape[1]
    mask = torch.arange(S, device=q.device, dtype=torch.float32)
    causal = mask.unsqueeze(1) < mask.unsqueeze(0)  # [S, S], True = mask out
    scores = scores.masked_fill(-float('inf'), causal)

    # Step 3: softmax (manual)
    # subtract row max for numerical stability
    row_max = scores.amax(-1, keepdim=True)
    # exp(scores - max), mask entries are -inf so exp gives 0
    exp_scores = torch.exp(scores - row_max)
    out = (exp_scores * v.unsqueeze(1)).sum(3)
    out = out / exp_scores.sum(-1, keepdim=True)
    return out.squeeze(3)
COMPILER/RUNTIME OUTPUT: TypeError: masked_fill() received an invalid combination of arguments - got (float, Tensor), but expected one of:
 * (Tensor mask, Tensor value)
      didn't match because some of the arguments have invalid types: (!float!, Tensor)
 * (Tensor mask, Number value)
      didn't match because some of the arguments have invalid types: (!float!, !Tensor!)
--- run g34-11 (opt-003 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, T, D = q.shape
    scale = D ** -0.5
    # scores: [B, T, T] via broadcasting (no matmul)
    # (q @ k^T) = sum_d q[b,i,d]*k[b,j,d] -> einsum replaced by broadcast+sum
    scores = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) * scale  # [B,T,T]
    # causal mask: fill strictly-upper triangle with -inf
    mask = torch.triu(1, device=q.device, dtype=q.dtype)  # 1 on strictly-upper
    scores = scores.masked_fill(mask == 1, float('-inf'))
    # softmax
    m = scores.amax(-1, keepdim=True).values
    e = (scores - m).exp()
    out = (e.unsqueeze(3) * v.unsqueeze(1).unsqueeze(2)).sum(2)  # [B,T,T]*[B,1,T,D]->sum
    # simpler: (e @ v) = sum_j e[b,i,j]*v[b,j,d]
    # above is wrong dim; redo:
    out = (e.unsqueeze(-1) * v.unsqueeze(1).unsqueeze(1)).sum(2)  # e:[B,T,T]->[B,T,T,1]; v:[B,1,T,D]
    out = out / e.sum(-1, keepdim=True)
    return out
COMPILER/RUNTIME OUTPUT: TypeError: triu(): argument 'input' (position 1) must be Tensor, not int
--- run g34-12 (opt-004 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, T, D = q.shape
    scale = 1.0 / (D ** 0.5)
    # q: [B, T, D] -> [B, T, 1, D]; k: [B, T, D] -> [B, 1, T, D]
    q = q.unsqueeze(2)
    k = k.unsqueeze(1)
    # scores: [B, T, T] via broadcasting + sum (no matmul)
    scores = (q * k).sum(-1) * scale
    # causal mask: strictly upper triangle -> -inf
    idx = torch.arange(T, device=q.device, dtype=q.dtype)
    causal = idx[None, :] > idx[:, None]
    scores = torch.where(causal, torch.tensor(float('-inf'), device=scores.device), scores)
    # softmax: [B, T, T]
    m = scores.amax(-1, keepdim=True).clamp_min(1e-9)
    e = (scores - m).exp()
    out = ((e * v.unsqueeze(1)).sum(-1)) / e.sum(-1, keepdim=True)
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (33) must match the size of tensor b (66) at non-singleton dimension 3
--- run g34-13 (opt-004 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    # q, k, v: [B, T, D]
    B, T, D = q.shape
    scale = 1.0 / math.sqrt(float(D))
    # scores = q @ k^T via sum-reduce over element-wise product
    # [B,T,D,1] * [B,1,T,D] -> [B,T,T,D]
    scores = (q.unsqueeze(3) * k.unsqueeze(2)).sum(-1) * scale
    # causal mask: strictly upper triangle -> -inf
    mask = torch.triu(ones=(T, T), offset=1).to(scores.dtype)
    scores = scores + mask * float("-inf")
    # softmax (self-implemented)
    amax = scores.amax(-1, keepdim=True)
    e = (scores - amax).exp()
    out = (e.unsqueeze(-1) * v.unsqueeze(1)).sum(3) / e.sum(-1, keepdim=True)
    return out
COMPILER/RUNTIME OUTPUT: TypeError: triu() missing 1 required positional arguments: "input"
--- run g34-14 (opt-005 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.view(*s.shape[:-1], q.shape[-1] // s.shape[1], s.shape[1]) * s).view(q.shape)
COMPILER/RUNTIME OUTPUT: RuntimeError: shape '[1, 64, 64, 64]' is invalid for input of size 4096
--- run g34-15 (opt-005 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.view(q.shape[0], -1, 64) * s).view(q.shape)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-16 (opt-005 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.view(q.shape[0], -1, 64) * s).view(q.shape)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-17 (opt-005 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.reshape(1, 64, 64) * s).reshape(1, 4096)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-18 (opt-006 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.reshape(4, 128, 64) * s).reshape(4, 8192)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-19 (opt-004 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    # q, k, v: [B, T, D]
    B, T, D = q.shape
    scale = 1.0 / math.sqrt(float(D))

    # scores[b,i,j] = sum_d q[b,i,d]*k[b,j,d] via broadcasting
    scores = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) * scale

    # causal mask: zero out the strictly-upper-triangle (j > i)
    idx = torch.arange(T, device=q.device)
    causal = (idx.unsqueeze(0) <= idx.unsqueeze(1)).float()  # [T, T]
    scores = scores + (causal - 1.0) * 1e9

    # numerically stable softmax along the key axis (dim=-1), done manually
    row_max = scores.amax(-1, keepdim=True)
    e = torch.exp(scores - row_max)
    out = (e.unsqueeze(-1) * v.unsqueeze(1)).sum(2) / e.sum(-1, keepdim=True)

    return out
COMPILER/RUNTIME OUTPUT: extremes: output mismatch
--- run g34-20 (opt-006 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows, dim = q.shape
    groups = dim // 64
    return (q.reshape(rows, groups, 64) * s).reshape(rows, dim)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-21 (opt-007 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.reshape(q.shape[0], -1, 64) * s).reshape(q.shape)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-22 (opt-006 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    B, N = q.shape
    G = N // 64
    return (q.view(B, G, 64) * s).view(B, N)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-23 (opt-004 | family causal_attn | turn 1)
CODE:
def forward(q, k, v):
    B, T, d = q.shape
    # scores[b,h,i,j] = sum_c q[b,h,i,c]*k[b,h,j,c]
    # (no @, no matmul): use broadcasted multiply + sum
    scores = (q.unsqueeze(3) * k.unsqueeze(2)).sum(-1)  # [B,T,T]
    # causal mask: zero-out (set to -inf) strictly upper triangle
    mask = torch.triu(1, dtype=torch.bool, device=q.device)  # [T,T] True in upper triangle
    scores = scores.masked_fill(torch.finfo.min, mask)
    # numerically stable softmax (manual)
    scores = scores - scores.amax(-1, keepdim=True).values
    w = torch.exp(scores)
    w = w / w.sum(-1, keepdim=True)
    # out[b,h,i,c] = sum_j w[b,h,i,j]*v[b,h,j,c]
    return (w.unsqueeze(-1) * v.unsqueeze(2)).sum(3)  # [B,T,d]
COMPILER/RUNTIME OUTPUT: TypeError: triu(): argument 'input' (position 1) must be Tensor, not int
--- run g34-24 (opt-007 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.reshape(q.shape[0], -1, 64) * s).reshape(q.shape[0], -1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-25 (opt-006 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.view(4, 128, 64) * s).view(4, 8192)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-26 (opt-008 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.view(q.shape[0], -1, 64) * s).view(q.shape)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-27 (opt-007 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.reshape(16, 32, 64) * s).reshape(16, 2048)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-28 (opt-007 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.reshape(16, 32, 64) * s).reshape(16, 2048)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-29 (opt-008 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    return (q.reshape(q.shape[0], -1, 64) * s).reshape(q.shape)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-30 (opt-008 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows = q.shape[0]
    groups = s.shape[1]
    return (q.view(rows, groups, 64) * s).view(rows, groups * 64)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-31 (opt-008 | family dequantize_g64 | turn 1)
CODE:
def forward(q, s):
    rows, cols = q.shape
    g = cols // 64
    return (q.view(rows, g, 64) * s).view(rows, cols)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-32 (opt-009 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return x * 0.5 * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-33 (opt-009 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    inner = x * (1.0 + 0.044715 * x * x)
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * inner))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-34 (opt-009 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-35 (opt-009 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-36 (opt-010 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-37 (opt-010 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-38 (opt-011 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    inner = 0.7978845608 * (x + 0.044715 * x * x * x)
    return 0.5 * x * (1.0 + torch.tanh(inner))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-39 (opt-011 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-40 (opt-010 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-41 (opt-010 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-42 (opt-011 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x.pow(3))))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-43 (opt-012 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-44 (opt-011 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-45 (opt-012 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-46 (opt-013 | family gemm | turn 1)
CODE:
def forward(a, b):
    out = (a[:, :, None] * b[None, :, :]).sum(1)
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-47 (opt-012 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-48 (opt-012 | family gelu_tanh | turn 1)
CODE:
def forward(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-49 (opt-013 | family gemm | turn 1)
CODE:
def forward(a, b):
    out = (a[:, :, None] * b[None, :, :]).sum(1)
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-50 (opt-014 | family gemm | turn 1)
CODE:
def forward(a, b):
    # a: [M, K], b: [K, N]
    # out[i,j] = sum_k a[i,k] * b[k,j]
    # Use broadcasting: a[:, None, :] * b[None, :, :] -> [M, K, N], then sum over K dim
    return (a[:, None, :] * b[None, :, :]).sum(dim=1)
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (512) must match the size of tensor b (256) at non-singleton dimension 2
--- run g34-51 (opt-013 | family gemm | turn 1)
CODE:
def forward(a, b):
    # a: [M, K], b: [K, N] -> out: [M, N]
    # Broadcasting outer-product accumulation:
    # a[:, :, None] gives [M, K, 1]
    # b[None, :, :] gives [1, K, N]
    # Their product broadcasts to [M, K, N], then sum over K (dim=1)
    return (a[:, :, None] * b[None, :, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-52 (opt-013 | family gemm | turn 1)
CODE:
def forward(a, b):
    # a: [64, 128], b: [128, 256]
    # out[i,j] = sum_k a[i,k] * b[k,j]
    # Broadcast: [64,1,128] * [1,256,128] -> [64,256,128] -> sum over last
    return (a[:, :, None] * b[None, :, :]).sum(-1)
COMPILER/RUNTIME OUTPUT: uniform: shape (64, 128) != golden (64, 256)
--- run g34-53 (opt-014 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-54 (opt-014 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-55 (opt-014 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-56 (opt-016 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a[:, :, None] * b[None, :, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-57 (opt-016 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-58 (opt-016 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-59 (opt-016 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-60 (opt-017 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-61 (opt-015 | family gemm | turn 1)
CODE:
def forward(a, b):
    # a: [M, K], b: [K, N] -> out: [M, N]
    # Broadcast a[:, :, None] * b[None, :, :] then reduce over k
    return (a[:, :, None] * b[None, :, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-62 (opt-017 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-63 (opt-015 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-64 (opt-017 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-65 (opt-015 | family gemm | turn 1)
CODE:
def forward(a, b):
    return (a[:, :, None] * b[None, :, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-66 (opt-018 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-67 (opt-015 | family gemm | turn 1)
CODE:
def forward(a, b):
    # a: [M, K], b: [K, N]
    # out[i,j] = sum_k a[i,k] * b[k,j]
    # Use broadcasting: a[i,k,1] * b[1,k,j] then sum over k
    return (a[:, :, None] * b[None, :, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-68 (opt-018 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-69 (opt-017 | family gemv | turn 1)
CODE:
def forward(w, x):
    # w: [4096, 2048], x: [2048]
    # Broadcast w * x[None, :] -> [4096, 2048], then sum along dim 1 -> [4096]
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-70 (opt-019 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-71 (opt-019 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-72 (opt-019 | family gemv | turn 1)
CODE:
def forward(w, x):
    # w: [2048, 1024], x: [1024]
    return (w * x).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-73 (opt-018 | family gemv | turn 1)
CODE:
def forward(w, x):
    # w: [8192, 4096], x: [4096]
    return (w * x).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-74 (opt-018 | family gemv | turn 1)
CODE:
def forward(w, x):
    # w: [8192, 4096], x: [4096]
    return (w * x).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-75 (opt-019 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x.unsqueeze(0)).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-76 (opt-020 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-77 (opt-020 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-78 (opt-020 | family gemv | turn 1)
CODE:
def forward(w, x):
    return (w * x).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-79 (opt-020 | family gemv | turn 1)
CODE:
def forward(w, x):
    # w: [M, N], x: [N]
    # Compute out[i] = sum_j w[i,j] * x[j]
    # Use broadcasting: w * x[None, :] then sum over dim=1
    return (w * x[None, :]).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-80 (opt-021 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    T = k.shape[-2]
    out = k.new_empty((*k.shape[:-2], T + k_new.shape[-2], k.shape[-1]))
    out[..., :T, :] = k
    out[..., T:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-81 (opt-021 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((*k.shape[:-2], k.shape[-2] + k_new.shape[-2], k.shape[-1]))
    out[..., : k.shape[-2], :] = k
    out[..., k.shape[-2] :, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-82 (opt-021 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    n = k.size(-2)
    out = torch.empty((1, 8, n + 1, 64), device=k.device, dtype=k.dtype)
    out[..., :n, :] = k
    out[..., n : n + 1, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-83 (opt-021 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    n = k.shape[-2]
    out = torch.empty((*k.shape[:-2], n + k_new.shape[-2], k.shape[-1]),
                      dtype=k.dtype, device=k.device)
    out[..., :n, :] = k
    out[..., n:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-84 (opt-022 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    out = k.new_empty((*k.shape[:-3], k.shape[-3] + k_new.shape[-3], k.shape[-1]))
    out[..., :k.shape[-3], :] = k
    out[..., k.shape[-3]:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: expand(torch.cuda.FloatTensor{[4, 4, 256, 128]}, size=[4, 4, 128]): the number of sizes provided (3) must be greater or equal to the number of dimensions in the tensor (4)
--- run g34-85 (opt-022 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    T = k.shape[-2]
    out = k.new_empty((*k.shape[:-2], T + 1, k.shape[-1]))
    out[..., :T, :] = k
    out[..., T, :] = k_new[..., 0, :]
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-86 (opt-022 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    n = k.size(-2)
    out = torch.empty((*k.shape[:-2], n + k_new.size(-2), k.size(-1)), dtype=k.dtype, device=k.device)
    out[..., :n, :] = k
    out[..., n:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-87 (opt-022 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    T = k.shape[-2]
    out = k.new_empty(k.shape[:-2] + (T + k_new.shape[-2], k.shape[-1]))
    out[..., :T, :] = k
    out[..., T:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-88 (opt-023 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    T = k.shape[-2]
    T_new = k_new.shape[-2]
    out = k.new_empty((*k.shape[:-2], T + T_new, k.shape[-1]))
    out[..., :T, :] = k
    out[..., T:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-89 (opt-023 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    T = k.size(-2)
    Tn = k_new.size(-2)
    out = k.new_empty((*k.shape[:-2], T + Tn, k.size(-1)))
    out[..., :T, :] = k
    out[..., T:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-90 (opt-023 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    T = k.shape[-2]
    Tn = k_new.shape[-2]
    out = k.new_empty(k.shape[:-2] + (T + Tn,) + k.shape[-1:])
    out[..., :T, :] = k
    out[..., T:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-91 (opt-023 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    S = k.shape[-2]
    n = k_new.shape[-2]
    out = k.new_empty((*k.shape[:-2], S + n, k.shape[-1]))
    out[..., :S, :] = k
    out[..., S:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-92 (opt-024 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    T = k.size(-2)
    out = k.new_empty((*k.shape[:-2], T + 1, k.size(-1)))
    out[..., :T, :] = k
    out[..., T, :] = k_new[..., 0, :]
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-93 (opt-024 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    n = k.shape[-2]
    out = k.new_empty((*k.shape[:-2], n + k_new.shape[-2], k.shape[-1]))
    out[..., :n, :] = k
    out[..., n:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-94 (opt-024 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    s = k.shape[-2]
    out = torch.empty((*k.shape[:-2], s + k_new.shape[-2], k.shape[-1]),
                      dtype=k.dtype, device=k.device)
    out[..., :s, :] = k
    out[..., s:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-95 (opt-024 | family kv_append | turn 1)
CODE:
def forward(k, k_new):
    n = k.shape[-2]
    out = torch.empty((*k.shape[:-2], n + k_new.shape[-2], k.shape[-1]),
                      dtype=k.dtype, device=k.device)
    out[..., :n, :] = k
    out[..., n:, :] = k_new
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-96 (opt-025 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    return (x - mu) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-97 (opt-025 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    return (x - mu) / (var + 1e-5).sqrt() * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-98 (opt-025 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = (x - mu).pow(2).mean(-1, keepdim=True)
    return (x - mu) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-99 (opt-026 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    return (x - mu) / torch.sqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-100 (opt-026 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    x_c = x - mu
    var = (x_c * x_c).mean(-1, keepdim=True)
    return x_c * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-101 (opt-025 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return (x - mu) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-102 (opt-026 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    return (x - mu) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-103 (opt-026 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    return (x - mu) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-104 (opt-027 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    return (x - mu) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-105 (opt-027 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = (x - mu).pow(2).mean(-1, keepdim=True)
    return (x - mu) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-106 (opt-027 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    return (x - mu) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-107 (opt-027 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    return (x - mu) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-108 (opt-028 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    return (x - x.mean(-1, True)) / (x.var(-1, unbiased=False, keepdim=True) + 1e-5).sqrt() * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-109 (opt-028 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    return (x - mu) / (var + 1e-5).sqrt() * w + b
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-110 (opt-028 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = x.sub(mu).pow(2).mean(-1, keepdim=True)
    return x.sub(mu).div((var + 1e-5).sqrt()).mul(w).add(b)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-111 (opt-028 | family layernorm | turn 1)
CODE:
def forward(x, w, b):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, keepdim=True, unbiased=False)
    return (x - mu) * torch.rsqrt(var + 1e-5) * w + b
COMPILER/RUNTIME OUTPUT: extremes: output mismatch
--- run g34-112 (opt-029 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = 64
    B, T = x.shape
    n = T // G
    g = x.reshape(B, n, G)
    s = g.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7.0
    q = torch.round(g / s).clamp(-8, 7)
    return (q * s).reshape(B, T)
COMPILER/RUNTIME OUTPUT: uniform: shape (1, 4096) != golden (1, 64, 64)
--- run g34-113 (opt-029 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = 64
    n = x.shape[-1]
    ng = n // G
    xg = x.reshape(-1, ng, G)
    amax = xg.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    s = amax / 7.0
    q = torch.round(xg / s).clamp(-8, 7)
    return q.reshape(x.shape)
COMPILER/RUNTIME OUTPUT: uniform: shape (1, 4096) != golden (1, 64, 64)
--- run g34-114 (opt-029 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    x = x.reshape(-1, 64)
    amax = x.abs().amax(-1, keepdim=True)
    s = amax / 7.0
    out = torch.where(s > 0, x / s, torch.zeros_like(x)).round().clamp(-8, 7)
    return out.to(torch.int8)
COMPILER/RUNTIME OUTPUT: uniform: shape (64, 64) != golden (1, 64, 64)
--- run g34-115 (opt-030 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[-1] // 64
    g = x.reshape(*x.shape[:-1], G, 64)
    amax = g.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    s = amax / 7.0
    out = torch.round(g / s).clamp(-8, 7).to(torch.int8)
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: Char did not match Float
--- run g34-116 (opt-030 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = 64
    x = x.reshape(*x.shape[:-1], x.shape[-1] // G, G)
    s = x.abs().amax(-1, keepdim=True) / 7.0
    s = torch.where(s > 0, s, torch.ones_like(s))
    q = torch.round(x / s).clamp(-8, 7)
    return q, s
COMPILER/RUNTIME OUTPUT: uniform: non-tensor output
--- run g34-117 (opt-029 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    # x: [1, 4096], group_size=64, groups=4096//64=64
    G, S = 64, 4096 // 64  # S = 64
    g = x.reshape(1, G, S)

    # abs -> amax per group, then scale (guard div-by-zero)
    amax = g.abs().amax(-1, keepdim=True)          # [1, G, 1]
    s = amax / 7.0
    s = torch.where(s > 0, s, torch.ones_like(s))  # avoid 0/0

    # quantize: round(g/s) clamped to [-8, 7]
    q = torch.round(g / s).clamp(-8, 7)
    return q  # [1, G, S]
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-118 (opt-030 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    gs = 64
    *batch, feat = x.shape
    n = feat // gs
    g = x.unflatten(-1, (n, gs))
    amax = g.abs().amax(-1, keepdim=True)
    s = amax / 7.0
    s = torch.where(s > 0, s, torch.ones_like(s))
    q = torch.round(g / s).clamp(-8, 7)
    return (q, s)
COMPILER/RUNTIME OUTPUT: uniform: non-tensor output
--- run g34-119 (opt-030 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = 64
    *lead, D = x.shape
    N = D // G
    g = x.reshape(*lead, N, G)
    s = g.abs().amax(-1, keepdim=True) / 7.0
    out = torch.round(g / s).clamp(-8, 7)
    return out.reshape(x.shape)
COMPILER/RUNTIME OUTPUT: uniform: shape (4, 8192) != golden (4, 128, 64)
--- run g34-120 (opt-031 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = x.shape[-1] // 64
    g = x.reshape(*x.shape[:-1], G, 64)
    s = g.abs().amax(-1, keepdim=True) / 7.0
    s = torch.where(s == 0, torch.ones_like(s), s)
    out = torch.round(g / s).clamp(-8, 7)
    return out
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-121 (opt-031 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    n = x.shape[-1]
    G = 64
    ng = n // G
    xg = x[..., :ng * G].reshape(*x.shape[:-1], ng, G)
    s = xg.abs().amax(-1, keepdim=True) / 7.0
    s = torch.where(s > 0, s, torch.ones_like(s))
    return torch.clamp(torch.round(xg / s), -8, 7).reshape(x.shape[:-1] + (n,))
COMPILER/RUNTIME OUTPUT: uniform: shape (16, 2048) != golden (16, 32, 64)
--- run g34-122 (opt-031 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = 64
    xg = x.reshape(*x.shape[:-1], x.shape[-1] // G, G)
    s = xg.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7.0
    q = torch.round(xg / s).clamp(-8, 7)
    return q, s
COMPILER/RUNTIME OUTPUT: uniform: non-tensor output
--- run g34-123 (opt-031 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = 64
    n = x.shape[-1]
    xg = x.reshape(-1, n // G, G).float()
    amax = xg.abs().amax(-1, keepdim=True)
    s = amax / 7.0
    s = torch.where(s > 0, s, torch.ones_like(s))
    q = torch.round(xg / s).clamp(-8, 7)
    return (q * s).clamp(-amax, amax)
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g34-124 (opt-032 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    n = x.shape[-1]
    pad = (-n) % 64
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    g = x.reshape(*x.shape[:-1], -1, 64)
    s = g.abs().amax(-1, keepdim=True) / 7.0
    s = torch.where(s > 0, s, torch.ones_like(s))
    q = torch.round(g / s).clamp(-8, 7)
    out = (q * s).clamp(-1, 1)
    if pad:
        out = out.reshape(*x.shape[:-1], -1)[..., :n]
    return out
COMPILER/RUNTIME OUTPUT: banned fused-op delegation: torch.nn.functional.pad
--- run g34-125 (opt-032 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = 64
    *batch, d = x.shape
    xg = x.reshape(*batch, d // G, G)
    s = xg.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7.0
    out = torch.round(xg / s).clamp(-8, 7)
    return out.reshape_as(x)
COMPILER/RUNTIME OUTPUT: uniform: shape (3, 4160) != golden (3, 65, 64)
--- run g34-126 (opt-032 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = 64
    s = x.shape[-1]
    assert s % G == 0
    n = s // G
    xg = x.reshape(*x.shape[:-1], n, G)
    amax = xg.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    sc = amax / 7.0
    out = (xg / sc).round().clamp(-8, 7).to(torch.int8)
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: Char did not match Float
--- run g34-127 (opt-032 | family quantize_g64 | turn 1)
CODE:
def forward(x):
    G = 64
    B, N = x.shape
    NG = (N + G - 1) // G
    pad = NG * G - N
    if pad:
        x = torch.nn.functional.pad(x, (0, pad), "constant", 0.0)
    g = x.view(B, NG, G)
    amax = g.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    s = amax / 7.0
    out = torch.clamp(torch.round(g / s), -8, 7)
    out = out.view(B, NG * G)
    if pad:
        out = out[:, :N]
    return out
COMPILER/RUNTIME OUTPUT: banned fused-op delegation: torch.nn.functional.pad
--- run g34-128 (opt-033 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-129 (opt-033 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-130 (opt-033 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-131 (opt-034 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-132 (opt-034 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-133 (opt-034 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-134 (opt-034 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-135 (opt-035 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-136 (opt-035 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-137 (opt-033 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-138 (opt-035 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-139 (opt-036 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-140 (opt-035 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-141 (opt-036 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-142 (opt-036 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-143 (opt-036 | family rmsnorm | turn 1)
CODE:
def forward(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-144 (opt-037 | family rope | turn 1)
CODE:
def forward(q, t):
    # t: [64,64] -> [1,1,64,64] broadcast to q [1,8,128]
    # cos/sin: [1,1,64,64]
    c = torch.cos(t)
    s = torch.sin(t)

    # Split q's last dim (128) into halves (64,64)
    half = q.shape[-1] // 2
    a = q[..., :half]
    b = q[..., half:]

    # out = cat(a*cos - b*sin, a*sin + b*cos, -1)
    # Preallocate output, write via slices (no cat)
    out = torch.empty_like(q)
    out[..., :half] = a * c - b * s
    out[..., half:] = a * s + b * c

    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (8) must match the size of tensor b (64) at non-singleton dimension 1
--- run g34-145 (opt-037 | family rope | turn 1)
CODE:
def forward(q, t):
    # q: [1, 8, 128], t: [64, 64] — use q's seq dim as index into t
    s = q.shape[-2]
    cos_t = torch.cos(t[:s, :s])  # [s, s]
    sin_t = torch.sin(t[:s, :s])  # [s, s]

    # Split last dim: a = q[..., :half], b = q[..., half:]
    h = q.shape[-1] // 2
    a = q[..., :h]
    b = q[..., h:]

    # Broadcast cos/sin over the head dim (dim -3)
    cos_ = cos_t[None, ...]  # [1, s, s]
    sin_ = sin_t[None, ...]  # [1, s, s]

    # Preallocate output and fill via slice assignment (no cat)
    out = torch.empty_like(q)
    out[..., :h] = a * cos_ - b * sin_
    out[..., h:] = b * cos_ + a * sin_

    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (64) must match the size of tensor b (8) at non-singleton dimension 2
--- run g34-146 (opt-038 | family rope | turn 1)
CODE:
def forward(q, t):
    T = t.shape[-2]
    H = q.shape[-2]
    D = q.shape[-1]
    half = D // 2
    t = t[:T, :H]
    cos_t = torch.cos(t)[..., None, :]
    sin_t = torch.sin(t)[..., None, :]
    q = q[..., :half * 2].view(*q.shape[:-1], 2, half)
    a = q[..., 0, :]
    b = q[..., 1, :]
    out = torch.empty(*q.shape[:-1], D, dtype=q.dtype, device=q.device)
    out[..., :half] = a * cos_t - b * sin_t
    out[..., half:] = b * cos_t + a * sin_t
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (128) must match the size of tensor b (16) at non-singleton dimension 2
--- run g34-147 (opt-037 | family rope | turn 1)
CODE:
(no source emitted - generation produced no kernel)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-148 (opt-037 | family rope | turn 1)
CODE:
(no source emitted - generation produced no kernel)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-149 (opt-038 | family rope | turn 1)
CODE:
def forward(q, t):
    # q: [4, 16, 256],  t: [128, 128]
    # Broadcast t to q's leading dims: [1, 128, 128]
    # Split last dim in half, rotate, reassemble via slice assignment.
    half = q.shape[-1] // 2
    c = torch.cos(t)
    s = torch.sin(t)
    a = q[..., :half]
    b = q[..., half:]
    out = torch.empty_like(q)
    out[..., :half] = a * c - b * s
    out[..., half:] = b * c + a * s
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (16) must match the size of tensor b (128) at non-singleton dimension 1
--- run g34-150 (opt-038 | family rope | turn 1)
CODE:
def forward(q, t):
    d = q.shape[-1]
    h = d // 2
    c = torch.cos(t[:q.shape[-2], :])
    s = torch.sin(t[:q.shape[-2], :])
    q = q * torch.stack((c, s), -1).flatten(-2)[(None,) * (q.dim() - 1) + (slice(None), slice(None))]
    out = torch.empty_like(q)
    out[..., :h] = q[..., :h]
    out[..., h:] = q[..., h:]
    return out
COMPILER/RUNTIME OUTPUT: banned call: torch.stack
--- run g34-151 (opt-038 | family rope | turn 1)
CODE:
def forward(q, t):
    # t: [128, 128] -> broadcast to [4, 128, 128] via [1, 128, 128]
    h = q.shape[-1] // 2  # 128
    a = q[..., :h]
    b = q[..., h:]
    cos_t = torch.cos(t)[None]   # [1, 128, 128]
    sin_t = torch.sin(t)[None]   # [1, 128, 128]
    out = torch.empty_like(q)
    out[..., :h] = a * cos_t - b * sin_t
    out[..., h:] = b * cos_t + a * sin_t
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (16) must match the size of tensor b (128) at non-singleton dimension 1
--- run g34-152 (opt-039 | family rope | turn 1)
CODE:
def forward(q, t):
    H = q.shape[-2]
    D = q.shape[-1]
    half = D // 2

    cos_t = torch.cos(t[:q.shape[-3], :q.shape[-3]])
    sin_t = torch.sin(t[:q.shape[-3], :q.shape[-3]])

    a = q[..., :half]
    b = q[..., half:]

    out = torch.empty_like(q)
    out[..., :half] = a * cos_t - b * sin_t
    out[..., half:] = b * cos_t + a * sin_t
    return out
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g34-153 (opt-039 | family rope | turn 1)
CODE:
def forward(q, t):
    # t: [256, 256], q: [1, 4, 512]
    # Rotate: freqs[i] = t[i, i], rotate (q[..., :256], q[..., 256:])
    half = q.shape[-1] // 2  # 256
    idx = torch.arange(half, device=q.device)
    freqs = t[idx, idx]  # [256]
    cos_f = torch.cos(freqs)  # [256]
    sin_f = torch.sin(freqs)  # [256]
    a = q[..., :half]
    b = q[..., half:]
    out = torch.empty_like(q)
    out[..., :half] = a * cos_f - b * sin_f
    out[..., half:] = b * cos_f + a * sin_f
    return out
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g34-154 (opt-039 | family rope | turn 1)
CODE:
def forward(q, t):
    # t is indexed by position: broadcast to [1, 256, 256]
    t = t[None, :, :]
    # split last dim in half
    H = q.shape[-1] // 2
    a = q[..., :H]
    b = q[..., H:]
    cos_t = torch.cos(t)
    sin_t = torch.sin(t)
    # preallocate output and fill via slice assignment (no cat)
    out = torch.empty((*q.shape[:-1], q.shape[-1]), device=q.device, dtype=q.dtype)
    out[..., :H] = a * cos_t - b * sin_t
    out[..., H:] = b * cos_t + a * sin_t
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (4) must match the size of tensor b (256) at non-singleton dimension 1
--- run g34-155 (opt-040 | family rope | turn 1)
CODE:
def forward(q, t):
    # t: [66, 65], q: [3, 6, 130]; align t's first dim with q's dim-1
    T = t[:6]
    H = q.shape[-2]
    Hh = H // 2
    cos = torch.cos(T)[:,:Hh]
    sin = torch.sin(T)[:,:Hh]
    q1 = q[..., :Hh]
    q2 = q[..., Hh:2*Hh]
    out = torch.empty_like(q)
    out[..., :Hh] = q1 * cos - q2 * sin
    out[..., Hh:2*Hh] = q2 * cos + q1 * sin
    if q.shape[-1] > 2 * Hh:
        out[..., 2*Hh:] = q[..., 2*Hh:]
    return out
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g34-156 (opt-039 | family rope | turn 1)
CODE:
(no source emitted - generation produced no kernel)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-157 (opt-040 | family rope | turn 1)
CODE:
def forward(q, t):
    # t: [66, 65], q: [3, 6, 130]
    # Expand t to match q's leading dims: [1, 1, 66, 65] -> [1, 6, 66, 65]
    t = t[: q.shape[-2], :].view(1, 1, *t.shape)
    t = t.expand(1, q.shape[-3], *t.shape[2:])
    # q: [3, 6, 130] -> [3, 6, 65, 2]
    d = q.shape[-1] // 2
    q = q.view(*q.shape[:-1], d, 2)
    cos_t, sin_t = torch.cos(t), torch.sin(t)
    # Split into a, b via index on last dim
    a = q[..., 0]  # [3, 6, 65]
    b = q[..., 1]  # [3, 6, 65]
    # RoPE: out = cat(a*cos - b*sin, a*sin + b*cos, -1)
    out = torch.zeros(*q.shape[:-2], 2 * d, device=q.device, dtype=q.dtype)
    out[..., :d] = a * cos_t - b * sin_t
    out[..., d:] = a * sin_t + b * cos_t
    return out.view(*q.shape[:-3], q.shape[-3] * d * 2) if False else out.reshape(q.shape[:-3] + (d * 2,))
COMPILER/RUNTIME OUTPUT: RuntimeError: shape '[1, 1, 66, 65]' is invalid for input of size 390
--- run g34-158 (opt-040 | family rope | turn 1)
CODE:
def forward(q, t):
    # t: [B, S]; rotate last dim of q by angle table t, broadcasting over head dim
    half = q.shape[-1] // 2
    # broadcast angles to [1, S, half]
    t = t[..., :half].unsqueeze(-3)  # [1, S, half]
    cos_t = torch.cos(t)
    sin_t = torch.sin(t)
    # split in half
    a = q[..., :half]
    b = q[..., half:]
    # build output in-place without torch.cat
    out = torch.empty_like(q)
    out[..., :half] = a * cos_t - b * sin_t
    out[..., half:] = b * cos_t + a * sin_t
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (6) must match the size of tensor b (66) at non-singleton dimension 1
--- run g34-159 (opt-041 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-160 (opt-041 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-161 (opt-041 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return torch.addcmul(y, x, s)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-162 (opt-042 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-163 (opt-041 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-164 (opt-042 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return torch.addcmul(y, x, s)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-165 (opt-040 | family rope | turn 1)
CODE:
def forward(q, t):
    # q: [3, 6, 130], t: [66, 65]
    # Broadcast t to q's shape by taking last 6 columns, then rotate
    # Precompute cos/sin from the last 6 elements of t (banned dim)
    cos_t = torch.cos(t[:, -1])  # [66]
    sin_t = torch.sin(t[:, -1])  # [66]

    # Expand cos/sin to match q's leading dims + head dim (65)
    # q: [3, 6, 130] -> need cos/sin broadcastable to [3, 6, 65]
    cs = cos_t.unsqueeze(0).unsqueeze(0).expand(*q.shape[:-1], -1)  # [3, 6, 65]
    sn = sin_t.unsqueeze(0).unsqueeze(0).expand(*q.shape[:-1], -1)  # [3, 6, 65]

    # Split last dim in halves
    half = q.shape[-1] // 2  # 65
    a = q[..., :half]   # [3, 6, 65]
    b = q[..., half:]   # [3, 6, 65]

    # Apply rotation and write into preallocated output
    out = torch.empty_like(q)
    out[..., :half] = a * cs - b * sn
    out[..., half:] = b * cs + a * sn
    return out
COMPILER/RUNTIME OUTPUT: RuntimeError: The size of tensor a (65) must match the size of tensor b (66) at non-singleton dimension 2
--- run g34-166 (opt-042 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return torch.add(torch.mul(x, s), y)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-167 (opt-042 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
    # Shapes: x[1,16384]*s[1,1] broadcasts -> [1,16384], then +y[1,16384] -> [1,16384]
    # Two elementwise ops total; s broadcasts without an explicit expand call.
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-168 (opt-043 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-169 (opt-045 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return torch.nn.functional.silu(g) * u
COMPILER/RUNTIME OUTPUT: banned fused-op delegation: torch.nn.functional.silu
--- run g34-170 (opt-043 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-171 (opt-043 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-172 (opt-043 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return torch.add(torch.mul(x, s), y)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-173 (opt-044 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return torch.addcmul(y, x, s)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-174 (opt-044 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-175 (opt-044 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return torch.add(torch.mul(x, s), y)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-176 (opt-044 | family scale_add | turn 1)
CODE:
def forward(x, s, y):
    return x * s + y
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-177 (opt-046 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return torch.nn.functional.silu(g) * u
COMPILER/RUNTIME OUTPUT: banned fused-op delegation: torch.nn.functional.silu
--- run g34-178 (opt-047 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return torch.nn.functional.silu(g) * u
COMPILER/RUNTIME OUTPUT: banned fused-op delegation: torch.nn.functional.silu
--- run g34-179 (opt-045 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-180 (opt-045 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-181 (opt-046 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-182 (opt-045 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-183 (opt-046 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-184 (opt-046 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return (g * torch.sigmoid(g)) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-185 (opt-047 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-186 (opt-048 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return torch.nn.functional.silu(g) * u
COMPILER/RUNTIME OUTPUT: banned fused-op delegation: torch.nn.functional.silu
--- run g34-187 (opt-047 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-188 (opt-047 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return (g * torch.sigmoid(g)) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-189 (opt-048 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-190 (opt-048 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-191 (opt-048 | family silu_mul | turn 1)
CODE:
def forward(g, u):
    return g * torch.sigmoid(g) * u
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-192 (opt-049 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-193 (opt-049 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-194 (opt-049 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-195 (opt-049 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-196 (opt-050 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-197 (opt-050 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-198 (opt-051 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    s = e.sum(-1, keepdim=True)
    return e / s
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-199 (opt-050 | family softmax | turn 1)
CODE:
def forward(x):
    x = x - x.amax(-1, keepdim=True)
    e = (x).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-200 (opt-050 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-201 (opt-051 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-202 (opt-051 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-203 (opt-051 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    return (x - m).exp().div((x - m).exp().sum(-1, keepdim=True))
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-204 (opt-052 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-205 (opt-052 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-206 (opt-052 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = torch.exp(x - m)
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-207 (opt-052 | family softmax | turn 1)
CODE:
def forward(x):
    m = x.amax(-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-208 (opt-053 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    return vals[..., :8] / vals[..., :8].sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-209 (opt-053 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    vals = vals[..., :8]
    return vals / vals.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-210 (opt-053 | family topk8 | turn 1)
CODE:
def forward(w):
    # w: [64, 256], need top-8 along last dim normalized by their sum
    s, _ = w.sort(-1, descending=True)
    v = s[..., -8:]
    return v / v.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g34-211 (opt-053 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    vals = vals[..., :8]
    return vals / vals.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-212 (opt-054 | family topk8 | turn 1)
CODE:
def forward(w):
    out, _ = torch.sort(w, dim=-1, descending=True)
    out = out[..., :8]
    return out / out.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-213 (opt-054 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, -1, descending=True)
    vals = vals[..., :8]
    return vals / vals.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-214 (opt-054 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    top = vals[..., :8]
    return top / top.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-215 (opt-054 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    vals = vals[..., :8]
    return vals / vals.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-216 (opt-055 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    t = vals[..., :8]
    return t / t.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-217 (opt-055 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    k = vals[..., :8]
    return k / k.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-218 (opt-055 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    s = vals[..., :8].sum(-1, keepdim=True)
    return vals[..., :8] / s
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-219 (opt-056 | family topk8 | turn 1)
CODE:
def forward(w):
    k = 8
    idx = torch.argsort(w, dim=-1, descending=True)[..., -k:]
    vals = torch.gather(w, -1, idx)
    return vals / vals.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: uniform: output mismatch
--- run g34-220 (opt-056 | family topk8 | turn 1)
CODE:
def forward(w):
    v, _ = torch.sort(w, -1, descending=True)
    s = v[..., :8].sum(-1, keepdim=True)
    return v[..., :8] / s
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-221 (opt-056 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    return vals[..., :8] / vals[..., :8].sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-222 (opt-055 | family topk8 | turn 1)
CODE:
def forward(w):
    k = w.shape[-1]
    i = torch.arange(k, device=w.device)
    mask = (i < (k - 8)).view(*([1] * (w.dim() - 1)), k)
    w = w.masked_fill(float("inf"), mask)
    v, _ = torch.sort(w, dim=-1, descending=True)
    v = v[..., :8]
    return v / v.sum(-1, keepdim=True)
COMPILER/RUNTIME OUTPUT: TypeError: masked_fill() received an invalid combination of arguments - got (float, Tensor), but expected one of:
 * (Tensor mask, Tensor value)
      didn't match because some of the arguments have invalid types: (!float!, Tensor)
 * (Tensor mask, Number value)
      didn't match because some of the arguments have invalid types: (!float!, !Tensor!)
--- run g34-223 (opt-056 | family topk8 | turn 1)
CODE:
def forward(w):
    vals, _ = torch.sort(w, dim=-1, descending=True)
    s = vals[..., :8].sum(-1, keepdim=True)
    return vals[..., :8] / s
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-224 (opt-057 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-225 (opt-057 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-226 (opt-057 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-227 (opt-057 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-228 (opt-058 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-229 (opt-058 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-230 (opt-058 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-231 (opt-058 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-232 (opt-059 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-233 (opt-059 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-234 (opt-059 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-235 (opt-059 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-236 (opt-060 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-237 (opt-060 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(-1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-238 (opt-060 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(dim=1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)
--- run g34-239 (opt-060 | family vec_dot | turn 1)
CODE:
def forward(a, b):
    return (a * b).sum(1)
COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)

TASK: The batch above contains 960 candidate CUDA kernels from four consecutive SelfForge generations (g32, g33, g331, g34; 240 runs each, keys like 'g33-17'). For EVERY run output one line 'TAG-N: PASS' or 'TAG-N: FAIL' where PASS means the kernel is numerically correct. Then one summary line per generation 'TOTAL gXX: <count of PASS>'.
