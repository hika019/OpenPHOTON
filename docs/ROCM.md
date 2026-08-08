# Running OpenPHOTON on AMD ROCm (MI300X)

**TL;DR:** OpenPHOTON runs on AMD ROCm **with zero code changes**. The only work
is environment setup — pick a torch wheel that ships **gfx942** kernels, and know
a few ROCm-specific gotchas. Verified 2026-08-08 on a single **AMD Instinct
MI300X** (gfx942): the S3 smoke passes (KD loss falls, checkpoint resume is
bit-identical), warm bf16 matmul ≈ **600 TFLOP/s**, peak training memory **7.4 GB**.

---

## 1. Install the right torch wheel — match the GPU, not `/opt/rocm`

The single biggest trap. On our MI300X pod, `/opt/rocm/.info/version` said **5.7**,
so the "obvious" choice `torch==2.3.1+rocm5.7` installed and even reported
`torch.cuda.is_available() == True` — but **every GPU op failed**:

```
RuntimeError: HIP error: invalid device function
```

That error means the wheel has **no compiled kernels for gfx942** (MI300X). The
rocm5.7 wheels predate MI300X support. The fix is a **rocm6.x** wheel:

```bash
pip install torch --index-url https://download.pytorch.org/whl/rocm6.2
# -> torch 2.5.1+rocm6.2, which ships gfx942 kernels
```

Why this works even though the system says ROCm 5.7: **the PyTorch ROCm wheel
bundles its own ROCm userspace** (rocBLAS/hipBLASLt/etc.). It only needs a
compatible **kernel driver**, not a matching `/opt/rocm`. Check the *driver*, not
the userspace label:

```bash
cat /sys/module/amdgpu/version     # e.g. 6.10.5  <- this is what matters
cat /opt/rocm/.info/version        # e.g. 5.7.0   <- misleading; ignore for wheel choice
```

Our pod's `/opt/rocm` was 5.7 but the **amdgpu kernel driver was 6.10.5**, which is
why a rocm6.2 userspace ran fine. Rule of thumb: for MI300X (gfx942) use a
**rocm6.x** torch wheel; if HIP fails to initialize at all (not "invalid device
function", but a device/HSA error), the *kernel driver* is too old — step the wheel
down toward the driver's ROCm version.

Quick validation (do this first, before anything else):

```python
import torch, time
print(torch.__version__, torch.version.hip, torch.cuda.is_available())
print(torch.cuda.get_device_name(0))          # may show "AMD Radeon Graphics"
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
for _ in range(5): y = x @ x                   # WARMUP (see gotcha #2)
torch.cuda.synchronize(); t = time.time()
for _ in range(50): y = x @ x
torch.cuda.synchronize()
print("%.0f TFLOP/s" % (50*2*4096**3/(time.time()-t)/1e12))   # expect hundreds
```

## 2. Cold-start is huge and misleading — always warm up before benchmarking

The **first** matmul took ~31 s and looked like ~0 TFLOP/s. That is not the GPU
being slow — it's rocBLAS/hipBLASLt **autotuning/JIT** on first use, a one-time
cost. After a few warmup iterations it was **~600 TFLOP/s**. Never benchmark or
judge throughput on a cold call. To avoid re-paying this on every fresh container,
persist the tuning caches on durable storage:

```bash
export HIPBLASLT_TENSILE_LIBPATH=...        # optional
# and keep the default rocBLAS/MIOpen cache dirs on a persistent volume
```

## 3. The three "CUDA-only" dependencies are non-issues here

The A40 (CUDA) build leaned on three things that people expect to block ROCm.
None required action:

| Dependency | On ROCm | What OpenPHOTON does |
|---|---|---|
| **bitsandbytes** 8-bit Adam | not needed | training code **auto-falls back to `torch.optim.AdamW`** (guarded import). Smoke logged `optimizer: torch.optim.AdamW`. Don't install bitsandbytes. |
| **Liger** fused CE/JSD (triton) | not hit | the unfused CE/JSD path runs; only matters at scale for the 151,936-vocab logit tensors. If you want the fused path, triton-on-ROCm is a separate build — optional. |
| **flash-attn** | not needed | bf16 **SDPA** works; the 0.6B model doesn't need FA for the smoke. |

`torch.cuda.is_available()` is `True` and `get_device_capability()` returns
`(9, 4)` (gfx942) — HIP maps onto the CUDA API, so the existing `device="cuda"`
code paths run unchanged.

## 4. Environment / install gotchas

- **Don't let `pip install -e .` replace your ROCm torch.** `requirements.txt` /
  `pyproject.toml` pin `torch>=2.10`; a plain editable install will try to satisfy
  that and **pull a CPU torch wheel from PyPI**, silently clobbering the ROCm
  build. Instead use `PYTHONPATH=/path/to/OpenPHOTON` (or `pip install -e . --no-deps`),
  and after installing `transformers`, assert the ROCm torch survived:
  ```bash
  python -c "import torch; assert 'rocm' in torch.__version__, torch.__version__"
  ```
- **numpy isn't pulled by a torch-only install** → you'll see a "Failed to
  initialize NumPy" warning. `pip install numpy` explicitly.
- **Disk:** on RunPod the container `/` overlay is tiny (~40 GB). Put the venv and
  HF cache on the big volume: `export HF_HOME=/workspace/hf`, venv in `/workspace`.
- **SSH drops on long installs.** A single SSH pipe will drop ("Connection reset by
  peer") during a multi-GB wheel download. Run installs/training **detached** and
  poll a log:
  ```bash
  nohup bash -c 'source venv/bin/activate && pip install ...' > install.log 2>&1 &
  # and add: ssh -o ServerAliveInterval=20 -o ServerAliveCountMax=8 ...
  ```

## 5. Smoke test = the go/no-go gate

The self-contained S3 smoke needs no external data (tiny sample text) — just the
Qwen3-0.6B download:

```bash
export HF_HOME=/workspace/hf PYTHONPATH=$PWD
pip install numpy "transformers>=5.3" accelerate safetensors sentencepiece
python scripts/build_smoke_shard.py
python scripts/smoke_s3.py
```

Expected (what we saw on MI300X):
- **Part 1 PASS** — `kd initial=7.13 final=2.72 … FELL`, `optimizer: torch.optim.AdamW`, `peak CUDA memory: 7.42 GB`.
- **Part 2 PASS** — `weights bit-identical: True`, `next-batch bit-identical: True`.
- `SMOKE_EXIT=0`.

If Part 1 fails → the objective/kernels aren't running (revisit the wheel, §1).
If Part 2 fails → the checkpoint/resume path differs on ROCm (it didn't for us).

## 6. Memory headroom → crank the batch size

The A40 run was memory-bound at `micro_batch=4` (KD materializes two full-vocab
`[B,T,151936]` logit tensors). On the MI300X's **192 GB** HBM, the smoke peaked at
**7.4 GB** — so `micro_batch` can go **much** higher, making the 0.6B distillation
throughput-bound, not memory-bound. Raise `micro_batch_size` in `configs/s3.py`
(it doesn't change the token budget, only `steps_total`) and probe real
throughput before committing a token budget.

---

*Verified on a RunPod MI300X (SR-IOV slice, ~600 TFLOP/s bf16; a full MI300X is
~1300, so a dedicated card should be faster). The same recipe should apply on AMD
Developer Cloud MI300X instances — start with §1's validation, then §5's smoke.*
