"""Check that the training env works on this GPU. Each check reports PASS/FAIL and the run continues.

    python scripts/common/check_gpu.py
"""

import sys
import time
import traceback

import torch

results = []


def check(name):
    def wrap(fn):
        t = time.time()
        try:
            msg = fn() or ""
            results.append((name, True))
            print(f"PASS  {name}  ({time.time() - t:.1f}s) {msg}", flush=True)
        except Exception:
            results.append((name, False))
            print(f"FAIL  {name}", flush=True)
            traceback.print_exc()
            sys.stdout.flush()
        return fn

    return wrap


@check("cuda available")
def _():
    import torchao

    assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
    p = torch.cuda.get_device_properties(0)
    return (f"| {p.name} sm_{p.major}{p.minor} {p.total_memory / 1e9:.0f}GB | torch {torch.__version__} "
            f"cuda {torch.version.cuda} | torchao {torchao.__version__} | nccl {torch.cuda.nccl.version()}")


@check("fp16/bf16 matmul throughput")
def _():
    out = []
    for dt in (torch.float16, torch.bfloat16):
        a = torch.randn(8192, 8192, device="cuda", dtype=dt)
        b = torch.randn(8192, 8192, device="cuda", dtype=dt)
        for _ in range(3):
            a @ b
        torch.cuda.synchronize()
        t = time.time()
        n = 20
        for _ in range(n):
            a @ b
        torch.cuda.synchronize()
        out.append(f"{str(dt).split('.')[-1]} {2 * 8192**3 * n / (time.time() - t) / 1e12:.0f} TFLOPS")
    return "| " + ", ".join(out)


@check("triton kernel compile (torch.compile)")
def _():
    f = torch.compile(lambda x: torch.nn.functional.silu(x) * x + 1)
    x = torch.randn(4096, device="cuda")
    torch.testing.assert_close(f(x), torch.nn.functional.silu(x) * x + 1)


@check("compiled flex attention matches SDPA (fp16)")
def _():
    from omol.data.batching import PAD_MOL
    from omol.model import ForceTransformer, ModelConfig

    torch.manual_seed(0)
    cfg = dict(d_model=128, n_layers=2, head_dim=32)
    a = ForceTransformer(ModelConfig(attn_impl="sdpa", **cfg)).cuda().eval()
    b = ForceTransformer(ModelConfig(attn_impl="flex", **cfg)).cuda().eval()
    torch.nn.init.normal_(a.head.weight, std=0.1)
    b.load_state_dict(a.state_dict())
    B, L = 8, 512
    mid = torch.sort(torch.randint(0, 20, (B, L), device="cuda"), dim=1).values
    mid[:, -30:] = PAD_MOL
    z = torch.randint(1, 50, (B, L), device="cuda")
    pos = torch.randn(B, L, 3, device="cuda")
    q = torch.full((B, L), 16, device="cuda")
    s = torch.ones(B, L, dtype=torch.long, device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        ya, yb = a(z, pos, q, s, mid), b(z, pos, q, s, mid)
    torch.testing.assert_close(ya, yb, atol=2e-3, rtol=2e-2)


@check("torchao AdamW8bit step + fp16 GradScaler")
def _():
    try:
        from torchao.optim import AdamW8bit
    except ImportError:
        from torchao.prototype.low_bit_optim import AdamW8bit
    lin = torch.nn.Linear(1024, 1024).cuda()
    opt = AdamW8bit(lin.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda")
    w0 = lin.weight.detach().clone()
    for _ in range(3):
        with torch.autocast("cuda", dtype=torch.float16):
            loss = lin(torch.randn(64, 1024, device="cuda")).pow(2).mean()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad()
    assert not torch.equal(w0, lin.weight), "weights did not change"
    return f"| loss scale {scaler.get_scale():.0f}"


@check("full train step: compiled blocks, flex, fp16, 8-bit Adam, checkpointing")
def _():
    from omol.model import ForceTransformer, ModelConfig, force_loss

    try:
        from torchao.optim import AdamW8bit
    except ImportError:
        from torchao.prototype.low_bit_optim import AdamW8bit
    m = ForceTransformer(ModelConfig(d_model=512, n_layers=4, head_dim=64, attn_impl="flex", checkpoint=True)).cuda()
    for blk in m.blocks:
        blk.compile(dynamic=False)
    opt = AdamW8bit(m.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    B, L = 16, 512
    mid = torch.arange(L, device="cuda").div(40, rounding_mode="floor").expand(B, L).contiguous()
    z = torch.randint(1, 50, (B, L), device="cuda")
    pos = torch.randn(B, L, 3, device="cuda") * 2
    f = torch.randn(B, L, 3, device="cuda")
    q = torch.full((B, L), 16, device="cuda")
    s = torch.ones(B, L, dtype=torch.long, device="cuda")
    times = []
    for i in range(6):
        torch.cuda.synchronize()
        t = time.time()
        with torch.autocast("cuda", dtype=torch.float16):
            pred = m(z, pos, q, s, mid)
        loss = force_loss(pred, f, mid, B * L)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad()
        torch.cuda.synchronize()
        times.append(time.time() - t)
    assert torch.isfinite(loss)
    return f"| first step {times[0]:.1f}s (compile), then {sum(times[2:]) / 4 * 1000:.0f} ms/step, peak mem {torch.cuda.max_memory_allocated() / 1e9:.1f}GB"


print()
n_fail = sum(not ok for _, ok in results)
print(f"{len(results) - n_fail}/{len(results)} checks passed")
sys.exit(1 if n_fail else 0)
