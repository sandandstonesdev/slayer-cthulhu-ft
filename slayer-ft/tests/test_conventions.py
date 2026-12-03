"""Offline sanity checks for the fine-tuning conventions (no GPU, no base weights).

Run:  python tests/test_conventions.py
or:   python -m pytest tests/test_conventions.py -q
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from data_io import load_cpt, load_sft              # noqa: E402
from lora import LoRALinear, adapter_state, inject, is_target  # noqa: E402
from train import sft_batch, cpt_batches, cosine_lr  # noqa: E402


def test_sft_labels():
    # prompt=[0,5,6,7], response=[10,11,12,0]
    tokens = np.array([[0, 5, 6, 7, 10, 11, 12, 0]], dtype=np.int64)
    plens = np.array([4], dtype=np.int64)
    x, y = sft_batch(tokens, plens, 1, np.random.default_rng(0), "cpu")
    assert y[0, :3].tolist() == [-100, -100, -100], "prompt tokens must be ignored"
    assert y[0, 3].item() == 10, "first response token must be supervised"
    assert y[0, 6].item() == 0, "final EOS must be supervised"
    assert x.shape == y.shape
    print("OK  sft labels: prompt -100, response+EOS supervised")


def test_sft_padding():
    rows = [[0, 5, 6, 7, 10, 0], [0, 3, 4, 5, 6, 7, 8, 9, 10, 0]]
    tokens = np.array([np.array(r, dtype=np.int64) for r in rows], dtype=object)  # ragged (konwencja v4)
    plens = np.array([4, 3], dtype=np.int64)
    x, y = sft_batch(tokens, plens, 2, np.random.default_rng(0), "cpu")
    assert x.shape[1] == 10, "right-pad to batch max"
    assert (y[0, 7:] == -100).all(), "pad tail ignored"
    print("OK  sft padding: right-pad, pad labels -100")


def test_cpt_windows():
    stream = np.arange(2050, dtype=np.uint32)
    g = cpt_batches(stream, 128, 2, np.random.default_rng(0))
    w = next(g)
    assert w.shape == (2, 129)
    print("OK  cpt windows: context+1 per window")


def test_cosine():
    lr = 1e-4
    assert abs(cosine_lr(0, 100, 5, lr, 0.1) - lr / 5) < 1e-9
    assert abs(cosine_lr(5, 100, 5, lr, 0.1) - lr) < 1e-12
    assert abs(cosine_lr(100, 100, 5, lr, 0.1) - lr * 0.1) < 1e-12
    assert all(cosine_lr(s, 100, 5, lr, 0.1) >= lr * 0.1 - 1e-12 for s in range(101)), "never below min_lr"
    print("OK  lr schedule: warmup, cosine, min_lr_ratio floor")


def test_lora_math():
    """B=0 init => wrapper == base; merge(B@A*scaling) reproduces wrapped output."""
    torch.manual_seed(0)
    base = torch.nn.Linear(8, 8, bias=False)
    with torch.no_grad():
        base.weight.normal_()
    wrapped = LoRALinear(base, rank=4, alpha=8)
    x = torch.randn(2, 8)
    assert torch.allclose(wrapped(x), base(x)), "B=0 init must be identity"

    with torch.no_grad():
        wrapped.A.normal_(); wrapped.B.normal_()
    merged = base.weight + (wrapped.B @ wrapped.A) * wrapped.scaling
    assert torch.allclose(wrapped(x), x @ merged.T, atol=1e-4), "merge math must hold"
    assert wrapped.A.dtype == torch.float32, "adapters stay fp32"
    print("OK  lora: identity at init, merge math, fp32 adapters")


def test_lora_inject_and_state():
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = torch.nn.Linear(4, 4)
            self.proj = torch.nn.Linear(4, 4)
            self.head = torch.nn.Linear(4, 4)   # poza blocks.* / poza targetami

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([Block(), Block()])
            self.head = torch.nn.Linear(4, 4)

    m = Model()
    names = inject(m, rank=32, alpha=32)
    assert len(names) == 4, "2 bloki x (qkv+proj)"
    assert all(is_target(n, ("qkv", "proj")) for n in names)
    st = adapter_state(m)
    assert len(st) == 8, "4 wrappery x (A,B) w fp32 na CPU"
    assert all(p.dtype == torch.float32 for p in st.values())
    print("OK  lora inject: tylko blocks.*/targets, adapter_state 8 tensorow")


def test_data_io_roundtrip():
    """prepare_data zapisuje SFT jako object array — load_sft musi to czytac."""
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "sft_val.npz"
        toks = [np.array([0, 1, 2, 3], dtype=np.int32),
                np.array([0, 4, 5, 6, 7, 8, 0], dtype=np.int32)]
        np.savez_compressed(p, tokens=np.array(toks, dtype=object),
                            prompt_len=np.array([2, 3], dtype=np.int32))
        t, pl = load_sft(p)
        assert len(t) == 2 and t[1].tolist() == [0, 4, 5, 6, 7, 8, 0]
        assert pl.tolist() == [2, 3]
        # REGRESJA v4.0: tokens MA byc object ndarray, nie lista —
        # sft_batch robi `tokens[list(idx)]` (fancy indexing, tylko ndarray).
        assert isinstance(t, np.ndarray) and t.dtype == object, \
            "load_sft ma zwracac object ndarray, nie list"
        seq = t[list(np.array([0, 1]))]           # dokladnie sciezka z sft_batch
        assert seq[1].tolist() == [0, 4, 5, 6, 7, 8, 0]

        pc = Path(d) / "cpt_val.npz"
        np.savez_compressed(pc, tokens=np.arange(100, dtype=np.uint32))
        s = load_cpt(pc)
        assert s.dtype == np.int64 and len(s) == 100
    print("OK  data_io: ragged SFT object array + flat CPT stream")


if __name__ == "__main__":
    test_sft_labels()
    test_sft_padding()
    test_cpt_windows()
    test_cosine()
    test_lora_math()
    test_lora_inject_and_state()
    test_data_io_roundtrip()
    print("\nall conventions tests passed")
