"""Feature aggregation for the hallucination probe."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from model import MAX_LENGTH

_DATA_DIR = Path(__file__).resolve().parent / "data"

LAYER_A1, LAYER_A2 = 12, 13
LAYER_B = 14
LAYER_C = 15
KINEMATICS_LAYER_RANGE = (10, 18)

SURFACE_DIM = 18
PPL_DIM = 25
TOPO_DIM = 14
BLOCK_A_DIM = 896 + 896 + 5 + 6 + SURFACE_DIM + PPL_DIM + TOPO_DIM
BLOCK_B_DIM = 896 + 5
BLOCK_C_DIM = 896 + 5
TOTAL_DIM = BLOCK_A_DIM + BLOCK_B_DIM + BLOCK_C_DIM

_PROMPT_LENS: list[int] = []
_SURFACE_FEATS: np.ndarray | None = None
_PPL_FEATS: np.ndarray | None = None
_COUNTER = 0


def _ppl_summary(nll: np.ndarray) -> np.ndarray:
    if nll.size == 0:
        return np.zeros(PPL_DIM, dtype=np.float32)
    nll64 = nll.astype(np.float64)
    n = nll64.size

    def topk_mean(k: int, largest: bool) -> float:
        kk = min(k, n)
        if largest:
            idx = np.argpartition(nll64, -kk)[-kk:]
        else:
            idx = np.argpartition(nll64, kk - 1)[:kk]
        return float(nll64[idx].mean())

    out = np.array([
        nll64.sum(),
        nll64.mean(),
        nll64.std(ddof=0) if n > 1 else 0.0,
        nll64.max(),
        nll64.min(),
        np.median(nll64),
        np.quantile(nll64, 0.10),
        np.quantile(nll64, 0.25),
        np.quantile(nll64, 0.75),
        np.quantile(nll64, 0.90),
        topk_mean(1, True),
        topk_mean(3, True),
        topk_mean(5, True),
        topk_mean(10, True),
        topk_mean(1, False),
        topk_mean(3, False),
        topk_mean(5, False),
        (nll64 > 3.0).mean(),
        (nll64 > 5.0).mean(),
        (nll64 > 7.0).mean(),
        nll64[0],
        nll64[-1],
        np.exp(min(nll64.mean(), 50.0)),
        n,
        np.log(n + 1e-8),
    ], dtype=np.float32)
    return out


def _compute_perplexity_features(
    df_tr: pd.DataFrame,
    df_te: pd.DataFrame,
) -> tuple[np.ndarray, list[int]]:
    from model import get_model_and_tokenizer

    rows = pd.concat([df_tr, df_te], ignore_index=True)
    model, tok = get_model_and_tokenizer()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    prompt_lens: list[int] = []
    feats: list[np.ndarray] = []
    for prompt, response in zip(rows["prompt"], rows["response"]):
        prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        prompt_len = min(len(prompt_ids), MAX_LENGTH)
        prompt_lens.append(prompt_len)

        enc = tok(
            prompt + response,
            return_tensors="pt",
            max_length=MAX_LENGTH,
            truncation=True,
            padding="max_length",
        )
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)
        n_resp = int(attn_mask[0].sum().item()) - prompt_len
        if n_resp <= 0:
            feats.append(np.zeros(PPL_DIM, dtype=np.float32))
            continue

        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attn_mask)

        start, end = prompt_len, prompt_len + n_resp
        pred_logits = out.logits[0, start - 1: end - 1, :].float()
        targets = input_ids[0, start:end]
        log_probs = F.log_softmax(pred_logits, dim=-1)
        nll = -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        feats.append(_ppl_summary(nll.cpu().numpy().astype(np.float32)))

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return np.stack(feats).astype(np.float32), prompt_lens


def _ensure_init() -> None:
    global _SURFACE_FEATS, _PPL_FEATS
    if _SURFACE_FEATS is not None:
        return

    df_tr = pd.read_csv(_DATA_DIR / "dataset.csv")
    df_te = pd.read_csv(_DATA_DIR / "test.csv")

    print("[aggregation] computing perplexity features (train+test)...")
    _PPL_FEATS, prompt_lens = _compute_perplexity_features(df_tr, df_te)
    _PROMPT_LENS.extend(prompt_lens)

    from surface_features import extract_surface
    feats: list[np.ndarray] = []
    for df_x in (df_tr, df_te):
        for _, row in df_x.iterrows():
            feats.append(extract_surface(str(row["prompt"]), str(row["response"])))
    _SURFACE_FEATS = np.stack(feats).astype(np.float32)


def _real_indices(mask: torch.Tensor) -> np.ndarray:
    return np.flatnonzero(mask.cpu().numpy())


def _resp_indices(mask: torch.Tensor, prompt_len: int) -> np.ndarray:
    real = _real_indices(mask)
    n = len(real)
    start = min(prompt_len, n)
    end = n - 1 if (n - 1 > start) else n
    if end <= start:
        return real[max(0, n - 8):n]
    return real[start:end]


def _length_feats(mask: torch.Tensor, prompt_len: int) -> np.ndarray:
    real = _real_indices(mask)
    n_real = len(real)
    resp_n = max(0, n_real - prompt_len)
    return np.array(
        [n_real, resp_n, prompt_len, np.log1p(resp_n), np.log1p(prompt_len)],
        dtype=np.float32,
    )


def _norm_cv_min_cos(hidden: np.ndarray, mask: torch.Tensor) -> np.ndarray:
    real = _real_indices(mask)
    last_pos = real[-1]
    last_norms = np.linalg.norm(hidden[-1, real], axis=1)
    norm_cv = float(last_norms.std() / (last_norms.mean() + 1e-9))
    h = hidden[:, last_pos]
    nrm = np.linalg.norm(h, axis=1) + 1e-9
    norm_ratio = float(nrm[-1] / nrm[0])
    cos = (h[:-1] * h[1:]).sum(axis=1) / (nrm[:-1] * nrm[1:])
    return np.array([
        norm_cv,
        norm_ratio,
        float(cos.min()),
        float(cos.mean()),
        float(real.size),
        float(np.log1p(real.size)),
    ], dtype=np.float32)


def _topology_block(
    hidden: np.ndarray, mask: torch.Tensor, prompt_len: int,
) -> np.ndarray:
    idx = _resp_indices(mask, prompt_len)
    if idx.size < 4:
        return np.zeros(TOPO_DIM, dtype=np.float32)
    lo, hi = KINEMATICS_LAYER_RANGE
    traj = hidden[lo:hi, idx, :].astype(np.float32)
    if traj.shape[0] < 4:
        return np.zeros(TOPO_DIM, dtype=np.float32)

    v = 0.5 * (traj[2:] - traj[:-2])
    a = traj[2:] - 2.0 * traj[1:-1] + traj[:-2]
    v_n2 = (v * v).sum(-1) + 1e-12
    a_n2 = (a * a).sum(-1) + 1e-12
    av_dot = (a * v).sum(-1)

    kappa = np.sqrt(np.maximum(a_n2 * v_n2 - av_dot**2, 0.0)) / v_n2**1.5
    v_n = np.sqrt(v_n2)
    arc = np.linalg.norm(traj[1:] - traj[:-1], axis=-1).sum(0)
    n_int = float(max(traj.shape[0] - 3, 1))

    summaries = (
        kappa.mean(0),
        kappa.max(0),
        kappa.argmax(0).astype(np.float32) / n_int,
        kappa.std(0),
        v_n.mean(0),
        v_n.max(0),
        arc,
    )
    out: list[float] = []
    for arr in summaries:
        out.append(float(arr.mean()))
        out.append(float(arr.std()) if arr.size > 1 else 0.0)
    return np.asarray(out, dtype=np.float32)


def _block_a(
    hidden: np.ndarray, mask: torch.Tensor, prompt_len: int, counter: int,
) -> np.ndarray:
    idx = _resp_indices(mask, prompt_len)
    pool12 = hidden[LAYER_A1, idx].max(axis=0).astype(np.float32)
    pool13 = hidden[LAYER_A2, idx].max(axis=0).astype(np.float32)
    return np.concatenate([
        pool12,
        pool13,
        _length_feats(mask, prompt_len),
        _norm_cv_min_cos(hidden, mask),
        _SURFACE_FEATS[counter],
        _PPL_FEATS[counter],
        _topology_block(hidden, mask, prompt_len),
    ])


def _block_mean(
    hidden: np.ndarray, mask: torch.Tensor, prompt_len: int, layer: int,
) -> np.ndarray:
    pool = hidden[layer, _resp_indices(mask, prompt_len)].mean(axis=0).astype(np.float32)
    return np.concatenate([pool, _length_feats(mask, prompt_len)])


def aggregation_and_feature_extraction(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    use_geometric: bool = False,
) -> torch.Tensor:
    global _COUNTER
    _ensure_init()
    h = hidden_states.float().cpu().numpy()
    pl = _PROMPT_LENS[_COUNTER] if _COUNTER < len(_PROMPT_LENS) else MAX_LENGTH
    out = np.concatenate([
        _block_a(h, attention_mask, pl, _COUNTER),
        _block_mean(h, attention_mask, pl, LAYER_B),
        _block_mean(h, attention_mask, pl, LAYER_C),
    ])
    _COUNTER += 1
    return torch.from_numpy(out).float()
