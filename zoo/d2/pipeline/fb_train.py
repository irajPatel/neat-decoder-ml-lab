#!/usr/bin/env python3
# Modified by IrajPatel (D2, December 2026) from Hyper Grey's Apache-2.0 release: SPARS = 0.5 (sparse filter networks,
# as on MASIHA's low-power branch).
# Modified by Hyper Grey from MASIHA's Apache-2.0 release for separate filter seeds, independent output files and selection of permitted data.
"""Training of the filter-bank network of the hybrid decoder.

This file is pipeline/train.py of J.d'Arc's GamAM-MLP entry to the NEAT Open Hardware Challenge
(submissions/jdarc_1 of the challenge repository, Apache-2.0), with three changes:
  * after the quantisation-aware training it saves the network (the per-session input projections and the two
    shared layers) as models/fb_net.npz and stops. The read-out of the hybrid is fitted over both parts in
    pipeline/fit.py using helpers from pipeline/dual_refit.py;
  * the input projection is trained for 4 bits: integers -7..7 in units of 1/16 (WIN_QMAX; it was -31..31). The
    circuit stores 4 bits per weight;
  * half of the weights of each hidden matrix are held at zero (SPARS): in the quantiser the smallest weights of a
    matrix are zero, a share that grows from 0 to SPARS over the first half of the training. A neuron of the circuit
    is clocked only for a nonzero weight.

Original description: deterministic offline CPU training pipeline for GamAM-MLP. Trains the shared 3-bit
power-of-two MLP trunk and per-session projections from <data_dir> using NumPy and PyTorch.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import List

# Enforce exact single-thread AVX2 determinism before importing/running PyTorch ops
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("ATEN_CPU_CAPABILITY", "avx2")
os.environ.setdefault("MKL_CBWR", "AVX2")
os.environ.setdefault("MKL_ENABLE_INSTRUCTIONS", "AVX2")
os.environ.setdefault("ONEDNN_MAX_CPU_ISA", "AVX2")
os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

# ------------------------------------------------------------------ Fixed Architecture & Training Hyperparameters
SESSIONS = ("indy_20160622_01", "indy_20160630_01", "indy_20170131_02")
P = 20
H1 = 96
H2 = 48
KS = (3, 4, 5, 6, 8)
QS = (8, 7, 7, 6)
RK3 = 3
RK5 = 5
KHP = 11
STEPS = 2400
DROP = 0.12
SEED = 2
WIN_QMAX = 7.0       # input projection: integers -WIN_QMAX..WIN_QMAX in units of 1/16 (4 bits)
SPARS = float(os.environ.get("FB_SPARS", "0.5"))  # share of the weights of each hidden matrix held at zero (D2: 0.5, as on MASIHA's branch low-power)
SPARS_NOW = [0.0]    # the share in force at this training step


# ------------------------------------------------------------------ Pure-PyTorch JIT Bit-Exact Scanners
@torch.jit.script
def leaky_f64_jit(x: torch.Tensor, k: int) -> torch.Tensor:
    T = x.shape[0]
    C = x.shape[1]
    g = 1.0 / float(1 << k)
    a = 1.0 - g
    y = torch.empty((T, C), dtype=torch.float64)
    s = torch.zeros((C,), dtype=torch.float64)
    for t in range(T):
        s = a * s + g * x[t]
        y[t] = s
    return y


@torch.jit.script
def filter_int_scan_jit(E_l: List[List[int]], P_ch: int, k0: int, k1: int, k2: int, k3: int, k4: int,
                        q0: int, q1: int, q2: int, q3: int) -> List[List[int]]:
    T = len(E_l)
    out_l: List[List[int]] = [[0] * (4 * P_ch) for _ in range(T)]
    hi20 = 524287
    lo20 = -524288
    h0 = 1 << (q0 - 1)
    h1 = 1 << (q1 - 1)
    h2 = 1 << (q2 - 1)
    h3 = 1 << (q3 - 1)
    for p in range(P_ch):
        s0 = 0; r0 = 0; s1 = 0; r1 = 0; s2 = 0; r2 = 0; s3 = 0; r3 = 0; s4 = 0; r4 = 0
        for t in range(T):
            xp = E_l[t][p] << 8
            if xp > hi20: xp = hi20
            elif xp < lo20: xp = lo20
            d = xp - s0 + r0; st = d >> k0; r0 = d - (st << k0); s0 = s0 + st
            if s0 > hi20: s0 = hi20
            elif s0 < lo20: s0 = lo20
            fq = ((s0 + h0) >> q0) if s0 >= 0 else -((-s0 + h0) >> q0)
            if fq > 127: fq = 127
            elif fq < -128: fq = -128
            out_l[t][p] = fq

            d = s0 - s1 + r1; st = d >> k1; r1 = d - (st << k1); s1 = s1 + st
            if s1 > hi20: s1 = hi20
            elif s1 < lo20: s1 = lo20
            fq = ((s1 + h1) >> q1) if s1 >= 0 else -((-s1 + h1) >> q1)
            if fq > 127: fq = 127
            elif fq < -128: fq = -128
            out_l[t][P_ch + p] = fq

            d = s1 - s2 + r2; st = d >> k2; r2 = d - (st << k2); s2 = s2 + st
            if s2 > hi20: s2 = hi20
            elif s2 < lo20: s2 = lo20

            d = s2 - s3 + r3; st = d >> k3; r3 = d - (st << k3); s3 = s3 + st
            if s3 > hi20: s3 = hi20
            elif s3 < lo20: s3 = lo20
            fq = ((s3 + h2) >> q2) if s3 >= 0 else -((-s3 + h2) >> q2)
            if fq > 127: fq = 127
            elif fq < -128: fq = -128
            out_l[t][2 * P_ch + p] = fq

            d = xp - s4 + r4; st = d >> k4; r4 = d - (st << k4); s4 = s4 + st
            if s4 > hi20: s4 = hi20
            elif s4 < lo20: s4 = lo20
            fq = ((s4 + h3) >> q3) if s4 >= 0 else -((-s4 + h3) >> q3)
            if fq > 127: fq = 127
            elif fq < -128: fq = -128
            out_l[t][3 * P_ch + p] = fq
    return out_l


@torch.jit.script
def readout_int_scan_jit(d0_l: List[List[int]], d3_l: List[List[int]], d5_l: List[List[int]], b_l: List[List[int]],
                         k3: int, k5: int, khp: int) -> List[List[int]]:
    T = len(d0_l)
    hi24 = 8388607
    lo24 = -8388608
    out_l: List[List[int]] = [[0, 0] for _ in range(T)]
    for ax in range(2):
        l3 = 0; r3 = 0; l5 = 0; r5 = 0; lh = 0; rh = 0
        for t in range(T):
            d0 = d0_l[t][ax]
            if d0 > hi24: d0 = hi24
            elif d0 < lo24: d0 = lo24
            d3 = d3_l[t][ax]
            if d3 > hi24: d3 = hi24
            elif d3 < lo24: d3 = lo24
            d5 = d5_l[t][ax]
            if d5 > hi24: d5 = hi24
            elif d5 < lo24: d5 = lo24
            bb = b_l[t][ax]
            if bb > hi24: bb = hi24
            elif bb < lo24: bb = lo24

            dd3 = d3 - l3 + r3; s3 = dd3 >> k3; r3 = dd3 - (s3 << k3); l3 = l3 + s3
            if l3 > hi24: l3 = hi24
            elif l3 < lo24: l3 = lo24
            dd5 = d5 - l5 + r5; s5 = dd5 >> k5; r5 = dd5 - (s5 << k5); l5 = l5 + s5
            if l5 > hi24: l5 = hi24
            elif l5 < lo24: l5 = lo24
            tot = d0 + l3 + l5 + bb
            if tot > hi24: tot = hi24
            elif tot < lo24: tot = lo24
            if khp > 0:
                ddh = tot - lh + rh; sh = ddh >> khp; rh = ddh - (sh << khp); lh = lh + sh
                if lh > hi24: lh = hi24
                elif lh < lo24: lh = lo24
                ov = tot - lh
                if ov > hi24: ov = hi24
                elif ov < lo24: ov = lo24
                out_l[t][ax] = ov
            else:
                out_l[t][ax] = tot
    return out_l


# ------------------------------------------------------------------ QAT Primitives & Model
class FixedGridQuant(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, qmax, unit):
        return torch.round((x / unit).clamp(-qmax, qmax)) * unit

    @staticmethod
    def backward(ctx, g):
        return g, None, None


class PoT3GridQuant(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, unit):
        u = x / unit
        au = u.abs()
        sgn = torch.sign(u)
        q = torch.zeros_like(au)
        q = torch.where(au >= 0.5, torch.ones_like(au), q)
        q = torch.where(au >= 1.5, torch.full_like(au, 2.0), q)
        q = torch.where(au >= 3.0, torch.full_like(au, 4.0), q)
        if SPARS_NOW[0] > 0.0:                               # the smallest weights of the matrix are zero
            thr = torch.quantile(au.detach().flatten(), SPARS_NOW[0])
            q = torch.where(au < thr, torch.zeros_like(au), q)
        return sgn * q * unit

    @staticmethod
    def backward(ctx, g):
        return g, None


class ZeroBiasReLUQ(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        xc = torch.clamp(x, 0.0, 127.0 / 16.0)
        q = torch.floor(xc * 16.0 + 0.5) / 16.0
        ctx.save_for_backward(x)
        return q

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        m = ((x > 0.0) & (x < 127.0 / 16.0)).float()
        return g * (m + 0.02 * (1.0 - m))


def make_toeplitz(T_len, k):
    a = 1.0 - 2.0 ** (-k)
    g = 2.0 ** (-k)
    idx = torch.arange(T_len)
    diff = idx[:, None] - idx[None, :]
    return torch.where(diff >= 0, (a ** diff.clamp(min=0).float()) * g, torch.zeros(T_len, T_len))


class GamAMPoT3(nn.Module):
    def __init__(self, nS, P_ch, H1_sz, H2_sz, k3, k5, drop, L=256):
        super().__init__()
        D = 4 * P_ch
        self.drop = drop
        self.W_in = nn.Parameter(torch.randn(nS, 96, P_ch) * (1.2 / math.sqrt(96)))
        self.W1 = nn.Parameter(torch.randn(D, H1_sz) * math.sqrt(2.0 / D) * 0.45)
        self.W2 = nn.Parameter(torch.randn(H1_sz, H2_sz) * math.sqrt(2.0 / H1_sz) * 0.45)
        self.Wd0 = nn.Parameter(torch.randn(nS, H2_sz, 2) * 0.15)
        self.Wd3 = nn.Parameter(torch.randn(nS, H2_sz, 2) * 0.15)
        self.Wd5 = nn.Parameter(torch.randn(nS, H2_sz, 2) * 0.15)
        self.Wb  = nn.Parameter(torch.zeros(nS, D, 2))
        self.register_buffer("M_k3", make_toeplitz(L, k3), persistent=False)
        self.register_buffer("M_k5", make_toeplitz(L, k5), persistent=False)

    def forward_seq(self, X_scales, s_idx):
        Win = FixedGridQuant.apply(self.W_in[s_idx], WIN_QMAX, 1.0 / 16.0)
        f = torch.cat([Xj @ Win for Xj in X_scales], dim=-1)
        f = torch.clamp(f, -8.0, 127.0 / 16.0)
        f_d = F.dropout(f, p=self.drop * 0.4, training=self.training) if self.drop > 0 else f
        w1 = PoT3GridQuant.apply(self.W1, 1.0 / 16.0)
        h1 = ZeroBiasReLUQ.apply(f_d @ w1)
        if self.drop > 0 and self.training:
            h1 = F.dropout(h1, p=self.drop, training=True)
        w2 = PoT3GridQuant.apply(self.W2, 1.0 / 16.0)
        h2 = ZeroBiasReLUQ.apply(h1 @ w2)
        if self.drop > 0 and self.training:
            h2 = F.dropout(h2, p=self.drop, training=True)
        wd0 = FixedGridQuant.apply(self.Wd0[s_idx], 127.0, 1.0 / 64.0)
        wd3 = FixedGridQuant.apply(self.Wd3[s_idx], 127.0, 1.0 / 64.0)
        wd5 = FixedGridQuant.apply(self.Wd5[s_idx], 127.0, 1.0 / 64.0)
        wb  = FixedGridQuant.apply(self.Wb[s_idx],  127.0, 1.0 / 64.0)
        return (h2 @ wd0) + torch.matmul(self.M_k3, h2 @ wd3) + torch.matmul(self.M_k5, h2 @ wd5) + (f @ wb)


def build_basis_tv(sp_tv_u8, ks, qs):
    sp_t = torch.from_numpy(np.ascontiguousarray(sp_tv_u8, dtype=np.float64))
    casc = []
    cur = sp_t
    for k in ks[:4]:
        cur = leaky_f64_jit(cur, int(k))
        casc.append(cur)
    lp = leaky_f64_jit(sp_t, int(ks[4]))
    raw = [casc[0], casc[1], casc[3], lp]
    return [(raw[j] * (2.0 ** (8 - qs[j]))).to(torch.float32) for j in range(4)]


def round_away_np(x, k):
    if k <= 0:
        return x
    ax = np.abs(x)
    r = (ax + (1 << (k - 1))) >> k
    return np.where(x < 0, -r, r)


def replay_int_block(sp_u8, Win_int, W1_int, W2_int, ks, qs):
    E = np.ascontiguousarray(sp_u8.astype(np.int32) @ Win_int.astype(np.int32), dtype=np.int32)
    f_int = np.array(filter_int_scan_jit(
        E.tolist(), int(Win_int.shape[1]),
        int(ks[0]), int(ks[1]), int(ks[2]), int(ks[3]), int(ks[4]),
        int(qs[0]), int(qs[1]), int(qs[2]), int(qs[3]),
    ), dtype=np.int32)
    z1 = np.clip(f_int.astype(np.int64) @ W1_int.astype(np.int64), -(1 << 17), (1 << 17) - 1)
    h1 = np.clip(round_away_np(z1, 4), 0, 127).astype(np.int32)
    z2 = np.clip(h1.astype(np.int64) @ W2_int.astype(np.int64), -(1 << 17), (1 << 17) - 1)
    h2 = np.clip(round_away_np(z2, 4), 0, 127).astype(np.int32)
    return h2, f_int


def r2_score(pred, label):
    return float(np.mean([
        1.0 - np.sum((label[:, i] - pred[:, i]) ** 2) / (label[:, i].var() * len(label))
        for i in range(2)
    ]))


def fit_session_readout(h2_tr, f_tr, Y_tr, h2_va, f_va, Y_va, h2_tv, f_tv, Y_tv, k3, k5, khp):
    """Select ridge lam & quantization clip multiplier strictly on val, then refit on train+val."""
    H2_sz = h2_tr.shape[1]

    def build_ro_phi(h2, f):
        h2_t = torch.from_numpy(np.ascontiguousarray(h2, dtype=np.float64))
        f_np = np.ascontiguousarray(f, dtype=np.float64)
        M = np.concatenate([
            h2_t.numpy(),
            leaky_f64_jit(h2_t, int(k3)).numpy(),
            leaky_f64_jit(h2_t, int(k5)).numpy(),
            f_np,
        ], axis=1)
        if khp > 0:
            M = M - leaky_f64_jit(torch.from_numpy(np.ascontiguousarray(M, dtype=np.float64)), int(khp)).numpy()
        return M

    def quantize_ro(W_f, qm):
        Dtot = W_f.shape[0]
        W_int = np.zeros((Dtot, 2), dtype=np.int32)
        for ax in range(2):
            pk = max(float(np.max(np.abs(W_f[:, ax]))), 1e-9)
            W_int[:, ax] = np.clip(np.rint(W_f[:, ax] * (127.0 * qm / pk)), -127, 127).astype(np.int32)
        return W_int[0:H2_sz], W_int[H2_sz:2*H2_sz], W_int[2*H2_sz:3*H2_sz], W_int[3*H2_sz:]

    def run_ro(h2, f, Wd0, Wd3, Wd5, Wb):
        D0 = (h2.astype(np.int64) @ Wd0.astype(np.int64)).tolist()
        D3 = (h2.astype(np.int64) @ Wd3.astype(np.int64)).tolist()
        D5 = (h2.astype(np.int64) @ Wd5.astype(np.int64)).tolist()
        B  = (f.astype(np.int64)  @ Wb.astype(np.int64)).tolist()
        return np.array(readout_int_scan_jit(D0, D3, D5, B, int(k3), int(k5), int(khp)), dtype=np.int32)

    Phi_tr = build_ro_phi(h2_tr, f_tr)
    rms_tr = np.sqrt(np.mean(Phi_tr ** 2, axis=0))
    rms_tr[rms_tr < 1e-8] = 1.0
    Z_tr = Phi_tr / rms_tr
    G_tr0 = (Z_tr.T @ Z_tr) / len(Z_tr)
    rhs_tr = (Z_tr.T @ Y_tr) / len(Z_tr)
    Dtot = Z_tr.shape[1]
    I_d = np.eye(Dtot)

    best_va, best_hp = -1e9, (0.03, 1.0)
    for lam in (0.005, 0.015, 0.03, 0.06, 0.12):
        W_f = np.linalg.solve(G_tr0 + lam * I_d, rhs_tr) / rms_tr[:, None]
        for qm in (1.0, 1.2, 1.45):
            Wd0, Wd3, Wd5, Wb = quantize_ro(W_f, qm)
            o_tr = run_ro(h2_tr, f_tr, Wd0, Wd3, Wd5, Wb)
            o_va = run_ro(h2_va, f_va, Wd0, Wd3, Wd5, Wb)
            p_va = np.empty_like(o_va, dtype=np.float64)
            for ax in range(2):
                x = o_tr[:, ax].astype(np.float64)
                y = Y_tr[:, ax]
                a_c = float(np.dot(x, y) / max(float(np.dot(x, x)), 1e-12))
                p_va[:, ax] = a_c * o_va[:, ax]
            sc = r2_score(p_va, Y_va)
            if sc > best_va:
                best_va, best_hp = sc, (lam, qm)

    lam, qm = best_hp
    Phi_tv = build_ro_phi(h2_tv, f_tv)
    rms_tv = np.sqrt(np.mean(Phi_tv ** 2, axis=0))
    rms_tv[rms_tv < 1e-8] = 1.0
    Z_tv = Phi_tv / rms_tv
    W_f = np.linalg.solve((Z_tv.T @ Z_tv) / len(Z_tv) + lam * I_d, (Z_tv.T @ Y_tv) / len(Z_tv)) / rms_tv[:, None]
    Wd0, Wd3, Wd5, Wb = quantize_ro(W_f, qm)
    o_tv = run_ro(h2_tv, f_tv, Wd0, Wd3, Wd5, Wb)
    a_out = []
    for ax in range(2):
        x = o_tv[:, ax].astype(np.float64)
        y = Y_tv[:, ax]
        a_out.append(float(np.dot(x, y) / max(float(np.dot(x, x)), 1e-12)))
    return Wd0, Wd3, Wd5, Wb, a_out, best_va, best_hp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("sessions", nargs="*", default=list(SESSIONS))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--output", type=Path, default=Path(__file__).resolve().parent.parent / "models/fb_net.npz")
    a = ap.parse_args()
    sessions = list(a.sessions)
    t0 = time.time()

    # Load training and validation splits
    X_all, Y_norm, tv_data = [], [], []
    for s in sessions:
        with np.load(a.data_dir / f"{s}.npz", allow_pickle=False) as d:
            ind_tr, ind_va = d["ind_train"], d["ind_val"]
            lo, hi = int(ind_tr[0]), int(ind_va[-1]) + 1
            if not (lo == 0 and int(ind_va[0]) == int(ind_tr[-1]) + 1
                    and np.all(np.diff(ind_tr) == 1) and np.all(np.diff(ind_va) == 1)):
                raise ValueError(f"{s}: expected consecutive training and validation blocks starting at bin zero")
            sp_tv = (d["spikes"][lo:hi] > 0).astype(np.uint8)
            vel_tv = d["vel"][lo:hi].astype(np.float64)
        ys = vel_tv.std(0)
        if not np.isfinite(vel_tv).all() or np.any(ys <= 0):
            raise ValueError(f"{s}: training and validation velocities must be finite with nonzero variation")
        X_all.append(build_basis_tv(sp_tv, KS, QS))
        Y_norm.append(torch.from_numpy((vel_tv / ys).astype(np.float32)))
        tv_data.append((sp_tv, vel_tv, ind_tr - lo, ind_va - lo))

    print(f"Prepared train+val bases in {time.time() - t0:.1f}s; training seed={a.seed}...", flush=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    nS = len(sessions)
    L, warm, B_sz = 256, 48, 16
    model = GamAMPoT3(nS, P, H1, H2, RK3, RK5, DROP, L=L)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=1.5e-4)
    gen = torch.Generator().manual_seed(1000 + a.seed)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}

    for st in range(STEPS):
        SPARS_NOW[0] = SPARS * min(1.0, st / (0.5 * STEPS))  # the sparsity grows over the first half of the training
        opt.zero_grad()
        tot_loss = 0.0
        for si in range(nS):
            N_tv = Y_norm[si].shape[0]
            starts = torch.randint(0, N_tv - L, (B_sz,), generator=gen)
            xb = [torch.stack([Xj[st0:st0 + L] for st0 in starts]) for Xj in X_all[si]]
            yb = torch.stack([Y_norm[si][st0:st0 + L] for st0 in starts])
            pred = model.forward_seq(xb, si)
            tot_loss = tot_loss + torch.mean((pred[:, warm:] - yb[:, warm:]) ** 2)
        tot_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for k, v in model.state_dict().items():
                ema[k].mul_(0.99).add_(v, alpha=0.01)

    model.load_state_dict(ema)
    with torch.no_grad():
        SPARS_NOW[0] = SPARS
        Win_int = torch.round((model.W_in * 16.0).clamp(-WIN_QMAX, WIN_QMAX)).numpy().astype(np.int32)
        W1_int = (PoT3GridQuant.apply(model.W1, 1.0 / 16.0) * 16.0).round().numpy().astype(np.int32)
        W2_int = (PoT3GridQuant.apply(model.W2, 1.0 / 16.0) * 16.0).round().numpy().astype(np.int32)

    print(f"Finished QAT in {time.time() - t0:.1f}s", flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.output, Win=Win_int, W1=W1_int, W2=W2_int, sessions=np.array(sessions),
             meta_json=np.array(json.dumps({"P": P, "H1": H1, "H2": H2, "ks": list(KS), "qs": list(QS), "rk3": RK3,
                                            "rk5": RK5, "khp": KHP, "seed": a.seed, "steps": STEPS,
                                            "win_qmax": WIN_QMAX, "sparsity": SPARS})))
    print(f"Saved {a.output}", flush=True)
    return                                           # the hybrid fits its read-out in fit.py
    save_dict = {
        "W1": W1_int,
        "W2": W2_int,
        "meta_json": np.array(json.dumps({
            "P": P, "H1": H1, "H2": H2, "ks": list(KS), "qs": list(QS),
            "rk3": RK3, "rk5": RK5, "khp": KHP, "seed": SEED, "steps": STEPS,
        })),
    }
    for si, s in enumerate(sessions):
        sp_tv, vel_tv, ind_tr, ind_va = tv_data[si]
        h2_tv, f_tv = replay_int_block(sp_tv, Win_int[si], W1_int, W2_int, KS, QS)
        # ind_tr starts at 0, so h2_tv[ind_tr] is bit-identical to replay_int_block(sp_tv[ind_tr])
        h2_tr, f_tr = h2_tv[ind_tr], f_tv[ind_tr]
        h2_va, f_va = replay_int_block(sp_tv[ind_va], Win_int[si], W1_int, W2_int, KS, QS)
        Wd0, Wd3, Wd5, Wb, a_out, va_sc, hp = fit_session_readout(
            h2_tr, f_tr, vel_tv[ind_tr], h2_va, f_va, vel_tv[ind_va],
            h2_tv, f_tv, vel_tv, RK3, RK5, KHP,
        )
        save_dict[f"{s}__Win"] = Win_int[si]
        save_dict[f"{s}__Wd0"] = Wd0
        save_dict[f"{s}__Wd3"] = Wd3
        save_dict[f"{s}__Wd5"] = Wd5
        save_dict[f"{s}__Wb"]  = Wb
        save_dict[f"{s}__a"]   = np.array(a_out, dtype=np.float64)
        print(f"  {s}: val R^2={va_sc:.4f} hp={hp} a={a_out}", flush=True)

    out_dir = Path(__file__).resolve().parent.parent / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "gam_pot3.npz", **save_dict)
    print(f"Saved {out_dir / 'gam_pot3.npz'} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
