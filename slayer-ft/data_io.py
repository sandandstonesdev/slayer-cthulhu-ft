"""Single place that knows how training/validation .npz files are stored.

Formats (written by prepare_data.py):
- CPT: ``cpt_{train,val}.npz`` with a flat uint32 token stream; documents are
  delimited by EOS=0. Loaded as a 1-D int64 array.
- SFT: ``sft_{train,val}.npz`` with ``tokens`` as an *object* array (ragged,
  one 1-D int32 array per example) and ``prompt_len`` as a plain int32 array.
  Object arrays require ``allow_pickle=True`` — that is why loading lives here,
  tested offline in tests/test_conventions.py.

FIX v3 note: SFT examples have different lengths, so np.stack padding broke.
Ragged object arrays + right-padding at batch time (train.sft_batch) is the
correct convention: pre-padding would teach the model to emit EOS on garbage.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

EOS = 0
PAD = 0


def load_cpt(path: str | Path) -> np.ndarray:
    """CPT npz -> flat int64 token stream."""
    z = np.load(path, allow_pickle=False)
    return z["tokens"].astype(np.int64)


def load_sft(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """SFT npz -> (object array of 1-D int arrays, prompt_len int64 array).

    UWAGA: tokens ZOSTAJE jako object ndarray (ragged), nie lista —
    train.sft_batch robi na nim fancy indexing `tokens[list(idx)]`,
    ktory dziala tylko na ndarray. Konwersja na liste to byl bug v4.0
    (TypeError: list indices must be integers or slices, not list).
    """
    z = np.load(path, allow_pickle=True)          # tokens is an object array
    tokens = z["tokens"]                          # object ndarray, ragged lengths
    if isinstance(tokens, np.ndarray) and tokens.ndim == 2:
        # FIX v4.2 (read-side): stare npz z 1 przykladem / rownymi dlugosciami
        # zostaly zapisane jako macierz 2-D object (broadcast w np.array).
        # Normalizujemy wiersze do 1-D tablic int — dziala bez regeneracji danych.
        rows = np.empty(len(tokens), dtype=object)
        for i in range(len(tokens)):
            rows[i] = np.asarray([int(v) for v in tokens[i]], dtype=np.int64)
        tokens = rows
    plens = z["prompt_len"].astype(np.int64)
    assert len(tokens) == len(plens), f"{path}: tokens/plens out of sync"
    return tokens, plens
