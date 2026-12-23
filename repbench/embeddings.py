"""DNA language-model embeddings as a representation.

Every unique sequence is embedded once (stage `embed`) and cached in the work folder as
embeddings/<name>.npz, rows in the order of sequences.csv.gz. The representation encoders
then only look rows up, so evaluation and measures stay as cheap as for other encodings.

Embedding = mean of the token vectors of one hidden layer over the sequence's tokens
(the CLS token and padding excluded). The model is frozen: nothing is fine-tuned, so the
embedding never sees task labels.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np

# name -> (Hugging Face model id, hidden layer: 0 = token embeddings, -1 = last)
MODELS = {
    "nt500": ("InstaDeepAI/nucleotide-transformer-500m-human-ref", -1),
    "nt500_l12": ("InstaDeepAI/nucleotide-transformer-500m-human-ref", 12),
}


def _fingerprint(seqs) -> str:
    h = hashlib.sha256()
    for s in seqs:
        h.update(s.encode())
        h.update(b"\n")
    return h.hexdigest()


def masked_mean(hidden, mask):
    """Mean of token vectors where mask is 1. hidden: (B, T, D), mask: (B, T)."""
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1)


def embed_sequences(seqs: list[str], model_id: str, layers: list[int],
                    max_tokens: int = 12000, device: str | None = None,
                    log_every: int = 2000) -> dict[int, np.ndarray]:
    """Embed sequences with a frozen masked-LM; returns {layer: (n, hidden) float32}."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_id)
    # encoder only (the masked-LM output head is never used); 16-bit weights on the GPU
    # halve memory and remove the separate 16-bit copies autocast would otherwise keep
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModel.from_pretrained(model_id, dtype=dtype, add_pooling_layer=False)
    model = model.to(device).eval()
    limit = model.config.max_position_embeddings - 2
    ids = [tok(s, add_special_tokens=True)["input_ids"] for s in seqs]
    too_long = sum(len(i) > limit for i in ids)
    if too_long:
        raise ValueError(f"{too_long} sequences exceed the model's {limit} tokens")
    order = np.argsort([len(i) for i in ids])[::-1]  # longest first: OOM shows up early
    out = {l: np.zeros((len(seqs), model.config.hidden_size), np.float32) for l in layers}
    done, start, i = 0, time.time(), 0
    with torch.inference_mode():
        while i < len(order):
            width = len(ids[order[i]])
            n = max(1, max_tokens // width)
            batch = order[i:i + n]
            x = torch.full((len(batch), width), tok.pad_token_id, dtype=torch.long)
            for r, j in enumerate(batch):
                x[r, :len(ids[j])] = torch.tensor(ids[j])
            att = (x != tok.pad_token_id).long()
            hs = model(input_ids=x.to(device), attention_mask=att.to(device),
                       output_hidden_states=True).hidden_states
            keep = att.clone()
            keep[:, 0] = 0  # drop CLS
            keep = keep.to(device)
            for l in layers:
                out[l][batch] = masked_mean(hs[l].float(), keep).cpu().numpy()
            i += len(batch)
            if i // log_every > done // log_every or i == len(order):
                print(f"  {i}/{len(order)} sequences, {time.time() - start:.0f}s", flush=True)
            done = i
    return out


def build_embeddings(seqs_df, out_dir: Path, names: list[str] | None = None) -> None:
    names = names or list(MODELS)
    seqs = seqs_df.seq.tolist()
    fp = _fingerprint(seqs)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo: dict[str, list[str]] = {}
    for n in names:
        if (out_dir / f"{n}.npz").exists():
            print(f"{n}: already computed")
            continue
        todo.setdefault(MODELS[n][0], []).append(n)
    for model_id, group in todo.items():
        print(f"embedding {len(seqs)} sequences with {model_id} -> {group}", flush=True)
        res = embed_sequences(seqs, model_id, [MODELS[n][1] for n in group])
        for n in group:
            np.savez(out_dir / f"{n}.npz", X=res[MODELS[n][1]], fingerprint=fp)


_CACHE: dict[str, tuple[dict[str, int], np.ndarray]] = {}


def lookup(name: str, seqs: list[str]) -> np.ndarray:
    """Rows of the cached embedding for these sequences."""
    if name not in _CACHE:
        import pandas as pd
        from . import config
        all_seqs = pd.read_csv(config.SEQUENCES).seq.tolist()
        z = np.load(config.WORK / "embeddings" / f"{name}.npz")
        if str(z["fingerprint"]) != _fingerprint(all_seqs):
            raise ValueError(f"{name}: embeddings were built for a different sequences file")
        _CACHE[name] = ({s: i for i, s in enumerate(all_seqs)}, z["X"])
    index, X = _CACHE[name]
    return X[[index[s] for s in seqs]]
