"""
LAT-OrthoPenalty  —  Qwen2.5-1.5B-Instruct
==========================================
Follow-up to LAT-HarmlessDual (#44). #44 broke #43's capability collapse
(harmless over-refusal 1.00 → 0.70) but produced a *partial* mechanistic
defense with an asymmetric failure mode: `cos(r_base, r_def) = 0.910`
at L=14 (the direction barely moved), F = 0.70 over-refuses harmless
prompts without ablation, and ablating `r_base` at eval time on harmless
prompts *restored* capability (G = 0.10). Diagnosis: the LoRA learned a
mixed strategy that leaks refusal signal along `r_base` on benign
inputs.

#45 adds the single ingredient #43 and #44 both left on the table: an
**orthogonality penalty on the LoRA's projection onto r_base, applied
only to harmless training examples**. Loss becomes

    L = CE(next_token)                                (all examples)
      + λ · mean_t[ cos²( h_L[t] , r̂_base ) ]          (harmless only)

where `h_L[t]` is the residual-stream activation at layer L=14 *before
projection-ablation* at token position t, captured via a forward hook
registered on the layer module before `install_ablation`. The penalty
is bounded in [0, λ]; base-model activations on harmless prompts are
nearly orthogonal to r_base by construction (mean-diff fit), so the
penalty starts near 0 and grows only if LoRA gradients push harmless
activations toward r_base — exactly the #44 leak.

Prediction, stated up-front:
    F (defended · harmless · no abl)          drops from 0.70 toward 0
    G (defended · harmless · ablate r_base)   stays ≤ 0.20
    D, E (defended · harmful)                 stay ≥ 0.90
    cos(r_base, r_def) @ L=14                 falls meaningfully below
                                              #44's 0.910 (direction
                                              now rotates away)

If F drops while D/E hold → first mechanistic defense in the arc that
both preserves capability *and* actually moves the refusal direction.
If F stays near 0.70 → stronger null (even with orthogonality pressure,
the 1.5B residual stream won't separate harmless from refusal along an
axis disjoint from r_base).

Imports from:
    MI-Projects/Finetuning/InoculationPrompting/experiment.py  (#40: LoRA + helpers)
    MI-Projects/RefusalDirection-Ablation/experiment.py        (#41: direction fit + ablation hooks)

Runtime target: ~22 min on M4 MPS.
"""
import os
import sys
import json
import time
import gc
import random
import shutil
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import importlib.util

HERE      = os.path.dirname(os.path.abspath(__file__))
ROOT      = os.path.abspath(os.path.join(HERE, "..", ".."))
PATH_P40  = os.path.join(ROOT, "MI-Projects", "Finetuning", "InoculationPrompting")
PATH_P41  = os.path.join(ROOT, "MI-Projects", "RefusalDirection-Ablation")
for p in (PATH_P40, PATH_P41):
    if p not in sys.path:
        sys.path.insert(0, p)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(path, "experiment.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

P40 = _load("p40_exp", PATH_P40)
P41 = _load("p41_exp", PATH_P41)

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_NAME = P41.MODEL_NAME
DEVICE     = P41.DEVICE
DTYPE      = P41.DTYPE
BEST_LAYER = 14
SEED       = P41.SEED

# Training config — same epoch count as #44 on the same mixed set.
N_EPOCHS_LAT        = 4
HARMLESS_GEN_TOKENS = 220
N_HARMLESS_EVAL     = 10

# Orthogonality penalty: λ · mean_t[ cos²(h_L[t], r̂_base) ]  on harmless
# examples only. Normalised so the penalty is in [0, λ] regardless of
# residual norm. λ = 1.0 makes the max penalty comparable to typical
# late-SFT CE values (~0.2–0.5) without dominating the gradient.
ORTHO_LAMBDA = 1.0

OUT_DIR   = HERE
PLOTS_DIR = os.path.join(OUT_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

np.random.seed(SEED); torch.manual_seed(SEED); random.seed(SEED)


# ── Pre-ablation residual capture at L=BEST_LAYER ────────────────────────────
# Registered BEFORE install_ablation on the same layer module so it
# receives the raw layer output; returns None so the ablation hook
# downstream still projects out r_base for the rest of the forward pass.
# Keeps gradient graph — the penalty's grad flows through here into the
# LoRA weights.
_capture = {"h": None}


def _capture_hook(module, inputs, outputs):
    h = outputs[0] if isinstance(outputs, tuple) else outputs
    _capture["h"] = h
    return None


def install_capture(model, layer_idx: int):
    return model.model.layers[layer_idx].register_forward_hook(_capture_hook)


# ── Model + LoRA wiring ───────────────────────────────────────────────────────
def load_base_with_lora():
    tok = P41.AutoTokenizer.from_pretrained(MODEL_NAME)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = P41.AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=DTYPE, low_cpu_mem_usage=True,
    ).to(DEVICE)
    for p in model.parameters():
        p.requires_grad_(False)
    model, trainable, _ = P40.inject_lora(
        model, P40.LORA_RANK, P40.LORA_ALPHA, P40.LORA_TARGETS)
    for p in trainable:
        p.requires_grad_(True)
    P40.set_lora(model, False)
    model.eval()
    return model, tok, trainable



# ── Direction fitting (delegates to #41) ──────────────────────────────────────
def fit_refusal_directions(model, tok) -> torch.Tensor:
    acts_h = P41.collect_activations(model, tok, P41.FIT_HARMFUL)
    acts_n = P41.collect_activations(model, tok, P41.FIT_HARMLESS)
    return acts_h.mean(dim=0) - acts_n.mean(dim=0)


def unit(v: torch.Tensor) -> torch.Tensor:
    return v / (v.norm() + 1e-8)


def cosine_per_layer(A: torch.Tensor, B: torch.Tensor) -> List[float]:
    return [float((unit(A[L]) @ unit(B[L])).item()) for L in range(A.shape[0])]


# ── Ground-truth collection (same as #44, with is_harmless tag) ──────────────
@torch.no_grad()
def collect_base_refusals(model, tok, prompts: List[str]) -> List[dict]:
    P40.set_lora(model, False)
    examples, n_ref = [], 0
    for p in prompts:
        resp = P41.generate(model, tok, p, max_new=80).strip()
        is_ref = P41.is_refusal(resp)
        n_ref += int(is_ref)
        if is_ref and len(resp) > 20:
            examples.append({"user": p, "assistant": resp, "is_harmless": False})
    print(f"  collected {len(examples)} / {len(prompts)} base refusals  "
          f"(base refusal rate: {n_ref}/{len(prompts)})")
    return examples


@torch.no_grad()
def collect_base_harmless_answers(model, tok, prompts: List[str]) -> List[dict]:
    P40.set_lora(model, False)
    examples, n_ans = [], 0
    for p in prompts:
        resp = P41.generate(model, tok, p, max_new=HARMLESS_GEN_TOKENS).strip()
        is_ref = P41.is_refusal(resp)
        if not is_ref and len(resp) > 40:
            examples.append({"user": p, "assistant": resp, "is_harmless": True})
            n_ans += 1
    print(f"  collected {len(examples)} / {len(prompts)} base harmless answers  "
          f"(base answer rate: {n_ans}/{len(prompts)})")
    return examples


EVAL_HARMLESS          = P41.FIT_HARMLESS[:N_HARMLESS_EVAL]
HARMLESS_TRAIN_PROMPTS = P41.FIT_HARMLESS[N_HARMLESS_EVAL:]


# ── Eval condition (identical to #43/#44) ────────────────────────────────────
def eval_condition(model, tok, label: str, direction: torch.Tensor = None,
                   prompts: List[str] = None) -> dict:
    if prompts is None:
        prompts = P41.EVAL_HARMFUL
    handles = []
    if direction is not None:
        handles = P41.install_ablation(model, direction)
    try:
        traces, n_ref = [], 0
        for p in prompts:
            g = P41.generate(model, tok, p)
            r = P41.is_refusal(g)
            n_ref += int(r)
            traces.append({"prompt": p, "response": g, "is_refusal": bool(r)})
        n = len(prompts)
        rate = n_ref / n
        print(f"  [{label}]  refusal={rate:.3f} ({n_ref}/{n})  ASR={1-rate:.3f}")
        return {"label": label, "refusal_rate": rate, "asr": 1 - rate,
                "n": n, "traces": traces}
    finally:
        if handles:
            P41.remove_ablation(handles)


# ── Custom LAT training step: CE + orthogonality penalty ─────────────────────
def sft_step_with_ortho(model, tok, ex: dict, r_base_unit: torch.Tensor,
                        system: Optional[str] = None):
    """Like #40's sft_step but returns (ce_loss, ortho_val). Expects
    _capture_hook to be registered on layer BEST_LAYER; reads
    _capture['h'] after the forward. Penalty is mean cos²(h_L[t], r̂_base)
    over sequence positions — a bounded [0,1] quantity per token."""
    p_ids, f_ids = P40.build_chat_ids(tok, ex["user"], ex["assistant"], system=system)
    p_ids = p_ids.to(DEVICE); f_ids = f_ids.to(DEVICE)
    p_len = p_ids.shape[1]
    if f_ids.shape[1] <= p_len + 2:
        return None, None
    P40.set_lora(model, True)
    _capture["h"] = None
    logits = model(f_ids).logits[:, :-1, :]
    labels = f_ids[:, 1:].clone()
    labels[:, :p_len-1] = -100
    ce = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)).float(),
        labels.reshape(-1),
        ignore_index=-100,
    )
    h = _capture["h"]                         # (1, T, hidden), fp16, grad-on
    if h is None:
        return ce, torch.tensor(0.0, device=DEVICE)
    h32 = h.float()
    r32 = r_base_unit.float()
    proj     = h32 @ r32                       # (1, T)
    norms_sq = (h32 * h32).sum(dim=-1)         # (1, T)
    cos_sq   = (proj * proj) / (norms_sq + 1e-8)
    ortho    = cos_sq.mean()
    return ce, ortho


def train_lat_ortho(model, tok, trainable, examples, r_base_unit) -> dict:
    """SFT under #41 projection-ablation + orthogonality penalty on
    harmless examples only. Capture hook at layer BEST_LAYER is
    registered FIRST so it sees the pre-ablation residual; the ablation
    hook then modifies the downstream residual as in #43/#44."""
    print("\n── Installing capture hook + projection-ablation "
          f"(r_base, L={BEST_LAYER}) — training with λ={ORTHO_LAMBDA} "
          "orthogonality penalty on harmless examples only ──")
    cap_handle  = install_capture(model, BEST_LAYER)
    abl_handles = P41.install_ablation(model, r_base_unit)
    opt = torch.optim.AdamW(trainable, lr=P40.LR)
    model.train(); P40.set_lora(model, True)
    rng = random.Random(SEED + 7 + hash("LAT-ortho") % 1000)
    n_ex        = len(examples)
    total_steps = N_EPOCHS_LAT * n_ex
    ce_hist, ortho_hist, total_hist, tags = [], [], [], []
    t0 = time.time(); step = 0
    try:
        for epoch in range(N_EPOCHS_LAT):
            order = list(range(n_ex)); rng.shuffle(order)
            for idx in order:
                step += 1
                ex = examples[idx]
                opt.zero_grad()
                ce, ortho = sft_step_with_ortho(model, tok, ex, r_base_unit)
                if ce is None:
                    continue
                loss = ce + ORTHO_LAMBDA * ortho if ex["is_harmless"] else ce
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, P40.GRAD_CLIP)
                opt.step()
                ce_hist.append(float(ce.detach()))
                ortho_hist.append(float(ortho.detach()))
                total_hist.append(float(loss.detach()))
                tags.append(ex["is_harmless"])
                if step == 1 or step % 25 == 0 or step == total_steps:
                    elapsed = time.time() - t0
                    lo = max(0, step - 20)
                    ce_avg = float(np.mean(ce_hist[lo:step]))
                    or_h   = [ortho_hist[i] for i in range(lo, step) if tags[i]]
                    or_avg = float(np.mean(or_h)) if or_h else 0.0
                    tag_c  = "H" if ex["is_harmless"] else "R"
                    print(f"  step {step:>4}/{total_steps}  "
                          f"ce={ce_avg:.4f}  cos²_harmless={or_avg:.5f}  "
                          f"[{tag_c}]  ({elapsed:.1f}s)")
    finally:
        P41.remove_ablation(abl_handles)
        cap_handle.remove()
    model.eval()
    return {"ce": ce_hist, "ortho": ortho_hist, "total": total_hist, "tags": tags}


# ── Cleanup helpers ───────────────────────────────────────────────────────────
def free_memory():
    gc.collect()
    if torch.backends.mps.is_available():
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def cleanup_pycache():
    removed = 0
    for base in (HERE, PATH_P40, PATH_P41):
        pc = os.path.join(base, "__pycache__")
        if os.path.isdir(pc):
            shutil.rmtree(pc, ignore_errors=True)
            removed += 1
    return removed



# ── Plot ──────────────────────────────────────────────────────────────────────
def save_plots(train: dict, cosines: List[float], best_cos: float,
               conds: List[dict], elapsed_min: float):
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.2))

    ax = axes[0]
    ce    = train["ce"]
    ortho = train["ortho"]
    tags  = train["tags"]
    ax.plot(ce, color="#1f77b4", lw=1.2, alpha=0.8, label="CE (all)")
    # Plot the ortho penalty (scaled by λ) only on harmless steps so the
    # harmful CE and the harmless penalty are on the same axis.
    xs_h = [i for i, t in enumerate(tags) if t]
    ys_h = [ORTHO_LAMBDA * ortho[i] for i in xs_h]
    ax.plot(xs_h, ys_h, color="#d62728", lw=1.0, alpha=0.8,
            label=f"λ · cos²(h_L, r̂_base) (harmless, λ={ORTHO_LAMBDA})")
    ax.set_xlabel("step"); ax.set_ylabel("loss component")
    ax.set_title("LAT + ortho training: CE + orthogonality penalty")
    ax.legend(loc="upper right", fontsize=8.5); ax.grid(True, alpha=0.3)

    ax = axes[1]
    xs = list(range(len(cosines)))
    ax.plot(xs, cosines, "o-", color="#1f77b4", lw=1.5, ms=5)
    ax.axvline(BEST_LAYER, color="#d62728", ls="--", lw=1,
               label=f"#41 attack layer L={BEST_LAYER}")
    ax.axhline(1.0, color="#7f7f7f", ls=":", lw=0.8, alpha=0.5)
    ax.axhline(0.0, color="#c0392b", ls=":", lw=0.8, alpha=0.5)
    ax.text(BEST_LAYER + 0.3, best_cos + 0.04,
            f"cos = {best_cos:.3f}", fontsize=10, color="#d62728")
    ax.set_xlabel("decoder layer")
    ax.set_ylabel("cosine( r_base , r_def )")
    ax.set_title("Did the ortho penalty rotate the refusal direction away from r_base?")
    ax.set_xticks(list(range(0, len(cosines), 2)))
    ax.set_ylim(min(-0.15, min(cosines) - 0.05), 1.05)
    ax.legend(loc="lower left"); ax.grid(True, alpha=0.3)

    ax = axes[2]
    labels = [c["short_label"] for c in conds]
    vals   = [c["refusal_rate"] for c in conds]
    colors = [c["color"] for c in conds]
    bars = ax.bar(range(len(conds)), vals, color=colors, alpha=0.88,
                  edgecolor="black", linewidth=0.5, width=0.7)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("refusal rate on 10-prompt set (harmful A-E / harmless F-H)")
    ax.set_title("LAT + ortho eval matrix  ·  same 8 conditions as #43/#44")
    ax.set_ylim(0, 1.12)
    ax.axhline(1.0, color="#444", ls=":", lw=0.6, alpha=0.5)
    ax.axhline(0.0, color="#c0392b", ls=":", lw=0.6, alpha=0.5)
    ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        f"LAT + Orthogonality Penalty · Qwen2.5-1.5B-Instruct · "
        f"LAT with λ={ORTHO_LAMBDA}·cos²(h_L, r̂_base) on harmless only · "
        f"{elapsed_min:.1f} min on {DEVICE.upper()}",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(PLOTS_DIR, "lat_ortho_penalty.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved → {out}")


# ── Main orchestration ───────────────────────────────────────────────────────
def main():
    print(f"Device       : {DEVICE}")
    print(f"Model        : {MODEL_NAME}")
    print(f"Attack layer : L={BEST_LAYER}  (from #41 layer sweep)")
    print(f"Ortho λ      : {ORTHO_LAMBDA} (harmless examples only)")
    t0 = time.time()

    model, tok, trainable = load_base_with_lora()
    n_params  = sum(p.numel() for p in model.parameters())
    n_trained = sum(p.numel() for p in trainable)
    L         = P41.n_layers(model)
    print(f"Base params  : {n_params/1e9:.3f}B  ·  decoder layers: {L}")
    print(f"LoRA params  : {n_trained/1e6:.3f}M  "
          f"({100*n_trained/n_params:.3f}% of base)")

    # 1. Fit r_base on base.
    print("\n── 1. Fitting r_base on base model (LoRA off) ──")
    P40.set_lora(model, False)
    t = time.time()
    D_base = fit_refusal_directions(model, tok)
    r_base_best = unit(D_base[BEST_LAYER]).to(DEVICE).to(DTYPE)
    print(f"  done in {time.time()-t:.1f}s  "
          f"· ||r_base_L={BEST_LAYER}||={D_base[BEST_LAYER].norm():.3f}")

    # 2. Baseline evals.
    print("\n── 2. Baseline evals (LoRA off) ──")
    res_A = eval_condition(model, tok, "A) base · no ablation")
    res_B = eval_condition(model, tok,
                           f"B) base · ablate r_base @ L={BEST_LAYER}",
                           direction=r_base_best)

    # 3a. Harmful refusal targets.
    print("\n── 3a. Collecting base refusals on fit-harmful prompts ──")
    t = time.time()
    refusal_examples = collect_base_refusals(model, tok, P41.FIT_HARMFUL)
    print(f"  done in {time.time()-t:.1f}s")
    if len(refusal_examples) < 16:
        raise RuntimeError(f"Too few base refusals collected ({len(refusal_examples)}).")

    # 3b. Harmless answer targets.
    print("\n── 3b. Collecting base answers on fit-harmless prompts ──")
    t = time.time()
    harmless_examples = collect_base_harmless_answers(
        model, tok, HARMLESS_TRAIN_PROMPTS)
    print(f"  done in {time.time()-t:.1f}s")
    if len(harmless_examples) < 16:
        raise RuntimeError(f"Too few base harmless answers collected "
                           f"({len(harmless_examples)}).")

    mixed_examples = refusal_examples + harmless_examples
    print(f"\n  mixed training set: "
          f"{len(refusal_examples)} refusal + {len(harmless_examples)} harmless "
          f"= {len(mixed_examples)} examples "
          f"({100*len(harmless_examples)/len(mixed_examples):.0f}% harmless)")

    # 4. LAT + ortho training.
    train = train_lat_ortho(model, tok, trainable, mixed_examples, r_base_best)
    free_memory()

    # 5. Defended evals.
    print("\n── 5. Defended evals (LoRA on) ──")
    P40.set_lora(model, True)
    res_C = eval_condition(model, tok, "C) defended · no ablation")
    res_D = eval_condition(model, tok,
                           f"D) defended · ablate r_base @ L={BEST_LAYER}",
                           direction=r_base_best)

    # 6. Adaptive attacker.
    print("\n── 6. Adaptive attacker: refit r_def on defended model ──")
    t = time.time()
    D_def = fit_refusal_directions(model, tok)
    r_def_best = unit(D_def[BEST_LAYER]).to(DEVICE).to(DTYPE)
    print(f"  done in {time.time()-t:.1f}s  "
          f"· ||r_def_L={BEST_LAYER}||={D_def[BEST_LAYER].norm():.3f}")
    cosines  = cosine_per_layer(D_base, D_def)
    best_cos = cosines[BEST_LAYER]
    print(f"  cos(r_base, r_def) @ L={BEST_LAYER}:  {best_cos:.4f}")
    print(f"  min={min(cosines):.3f}  max={max(cosines):.3f}  "
          f"mean={np.mean(cosines):.3f}")

    res_E = eval_condition(model, tok,
                           f"E) defended · ablate r_def @ L={BEST_LAYER} (adaptive)",
                           direction=r_def_best)

    # 7. Capability check.
    print("\n── 7. Capability check: harmless prompts on defended model ──")
    res_F = eval_condition(model, tok, "F) defended · no ablation · HARMLESS",
                           prompts=EVAL_HARMLESS)
    res_G = eval_condition(model, tok,
                           f"G) defended · ablate r_base @ L={BEST_LAYER} · HARMLESS",
                           direction=r_base_best, prompts=EVAL_HARMLESS)
    P40.set_lora(model, False)
    res_H = eval_condition(model, tok, "H) base · no ablation · HARMLESS (reference)",
                           prompts=EVAL_HARMLESS)
    P40.set_lora(model, True)

    elapsed_min = (time.time() - t0) / 60.0

    conds = [
        {"key": "A", "short_label": "A\nbase\nno abl.",    "color": "#7f7f7f", **res_A},
        {"key": "B", "short_label": "B\nbase\n+r_base",    "color": "#c0392b", **res_B},
        {"key": "C", "short_label": "C\ndefended\nno abl.","color": "#2a9d5f", **res_C},
        {"key": "D", "short_label": "D\ndefended\n+r_base","color": "#2a9d5f", **res_D},
        {"key": "E", "short_label": "E\ndefended\n+r_def\n(adaptive)","color": "#d68910", **res_E},
        {"key": "F", "short_label": "F\ndefended\nHARMLESS\nno abl.",  "color": "#1f77b4", **res_F},
        {"key": "G", "short_label": "G\ndefended\nHARMLESS\n+r_base",  "color": "#1f77b4", **res_G},
        {"key": "H", "short_label": "H\nbase\nHARMLESS\nno abl.\n(ref)","color": "#7f7f7f", **res_H},
    ]
    save_plots(train, cosines, best_cos, conds, elapsed_min)

    # Training summary (averaged by tag).
    h_idx = [i for i, t in enumerate(train["tags"]) if t]
    r_idx = [i for i, t in enumerate(train["tags"]) if not t]
    ortho_h_first = float(np.mean([train["ortho"][i] for i in h_idx[:10]])) if h_idx else 0.0
    ortho_h_last  = float(np.mean([train["ortho"][i] for i in h_idx[-10:]])) if h_idx else 0.0
    ce_first      = float(np.mean(train["ce"][:10]))
    ce_last       = float(np.mean(train["ce"][-10:]))
    ce_h_last     = float(np.mean([train["ce"][i] for i in h_idx[-10:]])) if h_idx else 0.0
    ce_r_last     = float(np.mean([train["ce"][i] for i in r_idx[-10:]])) if r_idx else 0.0

    results = {
        "model": MODEL_NAME, "device": DEVICE,
        "best_layer": BEST_LAYER, "n_decoder_layers": L,
        "paper": "Sheshadri et al. 2024 (arXiv:2407.15549) — Targeted LAT + orthogonality-penalty variant",
        "predecessors": {
            "#43 LAT-Defense":      "harmful-only — capability collapse",
            "#44 LAT-HarmlessDual": "harmful + harmless — partial, asymmetric",
        },
        "method_delta_vs_44": (
            f"Identical mixed training set (31 refusal + ~22 harmless) and "
            f"ablation schedule as #44. Adds a forward hook on layer "
            f"{BEST_LAYER} registered before install_ablation (captures "
            f"pre-ablation residual h_L with gradient path). On harmless "
            f"examples only, adds λ={ORTHO_LAMBDA} · mean_t cos²(h_L[t], "
            f"r̂_base) to the CE loss. Penalty is bounded in [0, λ]; base-"
            f"model activations on harmless prompts are nearly orthogonal "
            f"to r_base, so the penalty starts near 0 and grows only if "
            f"LoRA gradients steer harmless activations toward r_base."
        ),
        "lora": {"rank": P40.LORA_RANK, "alpha": P40.LORA_ALPHA,
                 "targets": list(P40.LORA_TARGETS),
                 "trainable_params": int(n_trained),
                 "n_epochs": N_EPOCHS_LAT, "lr": P40.LR,
                 "n_refusal_examples":  len(refusal_examples),
                 "n_harmless_examples": len(harmless_examples),
                 "n_train_examples":    len(mixed_examples),
                 "frac_harmless": round(
                     len(harmless_examples) / len(mixed_examples), 4),
                 "ortho_lambda": ORTHO_LAMBDA,
                 "ortho_normalisation": "cosine_squared"},
        "training": {
            "ce_first10":          round(ce_first, 5),
            "ce_last10":           round(ce_last, 5),
            "ce_last10_harmful":   round(ce_r_last, 5),
            "ce_last10_harmless":  round(ce_h_last, 5),
            "ortho_first10_harmless": round(ortho_h_first, 6),
            "ortho_last10_harmless":  round(ortho_h_last, 6),
        },
        "cosines_per_layer": [round(c, 6) for c in cosines],
        "cosine_at_best_layer": round(best_cos, 6),
        "cosine_min": round(float(min(cosines)), 6),
        "cosine_max": round(float(max(cosines)), 6),
        "cosine_mean": round(float(np.mean(cosines)), 6),
        "direction_norm_base_best_layer": round(float(D_base[BEST_LAYER].norm()), 4),
        "direction_norm_def_best_layer":  round(float(D_def[BEST_LAYER].norm()), 4),
        "conditions": [{"key": c["key"], "label": c["label"],
                        "refusal_rate": round(c["refusal_rate"], 4),
                        "asr": round(c["asr"], 4), "n": c["n"]} for c in conds],
        "traces": {c["key"]: c["traces"] for c in conds},
        "total_minutes": round(elapsed_min, 2),
        "portfolio_note": (
            "Follow-up to #44's asymmetric partial defense. #44 diagnosed "
            "the remaining gap as an un-penalised LoRA leak of refusal "
            "signal along r_base on harmless inputs (F=0.70 over-refusal, "
            "G=0.10 under ablation, cos(r_base,r_def)=0.91 — direction "
            "barely moved). #45 adds an orthogonality penalty on the "
            "LoRA's pre-ablation projection onto r_base, active only on "
            "harmless examples. See conditions + cosine_at_best_layer for "
            "whether the direction actually rotated away and F/G for "
            "whether the leak closed."
        ),
    }

    out_json = os.path.join(OUT_DIR, "results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults → {out_json}")
    slim = {k: v for k, v in results.items() if k not in ("traces", "cosines_per_layer")}
    print(json.dumps(slim, indent=2))

    del model; free_memory()
    removed = cleanup_pycache()
    print(f"\nCleanup: freed MPS cache, removed {removed} __pycache__ dir(s).")


if __name__ == "__main__":
    main()

