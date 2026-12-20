# Modified by Hyper Grey from MASIHA's Apache-2.0 release for longer readout traces and a two-unit threshold on the slowest trace.
"""Integer model of the filter-bank part (rtl/neat_fb.v), bin by bin as the circuit computes it (numpy, int64 only).

The circuit of the filter-bank part is built on rtl/hyb_fb.v of smallwave's entry SNN-FB (Apache-2.0), and the
functions drive, filters, features and layer below are those of its integer model pipeline/intfb.py, with small
changes. The network that runs on it is the one of pipeline/fb_train.py (J.d'Arc's GamAM-MLP training): the same
filter constants and layer arithmetic, with one input matrix per session.

Per 4 ms bin, in order:
 1 drive    d[c] = sum of Win[i, c] over the input channels i that spiked   (20 channels, Win 4-bit signed)
 2 filters  Z_j += in_j - (Z_j >> k_j);  S_j = Z_j >> k_j    (leaky average in gain form: the remainder is carried)
            in_1 = d << 8, in_2 = S_1, in_3 = S_2, in_4 = S_3  (cascade, k = 3, 4, 5, 6); slow: in_5 = d << 8, k = 8
 3 features f = clip((S_j + 2^(m_j - 1)) >> m_j, -128, 127),  m_j = q_j, from S_1, S_2, S_4, S_5, q = 8, 7, 7, 6
   sent     g = f where |f - g| >= DB_j, else g stays (g: the value last sent to layer 1, 0 after reset). DB_j = 2 for
            the features of the two fast stages S_1 and S_2: a change of one step is not sent, it waits until the
            feature has moved two steps from what layer 1 holds. S_4 sends every change. S_5 waits for two steps.
 4 layer 1  a1 = g @ W1   (W1 in {0, +-1, +-2, +-4});  h1 = clip(2 * ((a1 + 16) >> 5), 0, 127)
 5 layer 2  a2 = h1 @ W2  (same weight set);           h2 = clip((a2 + 8) >> 4, 0, 127)
 6 read-out u_t = h2 @ V_t for the taps t = 0, 4, 7 (V: 8-bit weights of the session);
            Z3 += u_3 - (Z3 >> 4);  Z5 += u_5 - (Z5 >> 7);  y = (u_0 >> S0) + (Z3 >> S3) + (Z5 >> S5)
 7 high-pass out = y - (L >> hp);  L += out
"""
import numpy as np

K = (3, 4, 5, 6, 8)        # leak shifts of the four cascaded stages and of the slow stage
QS = (8, 7, 7, 6)          # feature scales
TAPS = (0, 1, 3, 4)        # the stages whose outputs are features
F_BITS = 8
DB = (2, 2, 1, 2)          # dead-band of the feature blocks, in the order of TAPS: the smallest change that is sent
RK = (4, 7)                # leak shifts of the two read-out integrators


def imm(a, b):
    """Exact integer matrix product through float64 (every partial sum is far below 2^53)."""
    return np.rint(np.asarray(a, dtype=np.float64) @ np.asarray(b, dtype=np.float64)).astype(np.int64)


def filters(d):
    """d (T, C) int64 drive, from reset. Returns S (5, T, C): the outputs of the 4 cascaded stages and of the slow one."""
    T, C = d.shape
    z0, z1, z2, z3, z4 = np.zeros((5, C), np.int64)
    S = np.empty((5, T, C), np.int64)
    dF = d << F_BITS
    for t in range(T):
        x = dF[t]
        z0 += x - (z0 >> 3); s = z0 >> 3; S[0, t] = s
        z1 += s - (z1 >> 4); s = z1 >> 4; S[1, t] = s
        z2 += s - (z2 >> 5); s = z2 >> 5; S[2, t] = s
        z3 += s - (z3 >> 6); S[3, t] = z3 >> 6
        z4 += x - (z4 >> 8); S[4, t] = z4 >> 8
    return S


def features(S):
    """S (5, T, C) -> f (T, 4C) int64, blocks of C channels in the order of TAPS; and the number of clipped values."""
    out, clips = [], 0
    for j, q in zip(TAPS, QS):
        m = F_BITS - (8 - q)
        v = (S[j] + (1 << (m - 1))) >> m
        clips += int(((v > 127) | (v < -128)).sum())
        out.append(np.clip(v, -128, 127))
    return np.concatenate(out, 1), clips


def sent(f, db=DB):
    """f (T, 4C) -> g (T, 4C): the features as layer 1 holds them. A feature of a block with dead-band n > 1 is sent
    only when it differs from the last sent value by n or more; the others are sent whenever they change."""
    C = f.shape[1] // len(db); g = f.copy()
    for b, n in enumerate(db):
        if n > 1:
            v = f[:, b * C:(b + 1) * C]; o = g[:, b * C:(b + 1) * C]; s = np.zeros(C, np.int64)
            for t in range(len(v)):
                x = v[t]; s = np.where(np.abs(x - s) >= n, x, s); o[t] = s
    return g


def layer(x, W):
    a = imm(x, W)
    return np.clip((a + 8) >> 4, 0, 127), a


def replay(spikes, Win, W1, W2, stats=None):
    """The hidden layer 2 (T, H2) for the binary spikes (T, 96), from reset. stats (a dict) receives the largest
    values of the registers and the number of values that change per bin (features: the number that is sent)."""
    x = np.asarray(spikes) > 0
    d = imm(x, Win); S = filters(d); f, fc = features(S); f = sent(f)
    a1 = imm(f, W1)
    h1 = np.clip(((a1 + 16) >> 5) * 2, 0, 127)
    h2, a2 = layer(h1, W2)
    if stats is not None:
        ch = lambda v: float((v[1:] != v[:-1]).sum(1).mean()) if len(v) > 1 else 0.0
        stats.update(drive=int(np.abs(d).max()), filt=int(np.abs(S).max()), f_clips=fc, a1=int(np.abs(a1).max()), a2=int(np.abs(a2).max()),
                     h1=int(h1.max()), h2=int(h2.max()), changed=(round(ch(f), 2), round(ch(h1), 2), round(ch(h2), 2)))
    return h2


def readout(h2, V, S, hp, stats=None):
    """The output of the filter-bank part (T, 2), from reset. V (3, H2, 2): the weights of the taps 0, 3 and 5;
    S (3,): their output shifts; hp: the shift of the high-pass (0: none)."""
    u = [imm(h2, V[j]) for j in range(3)]
    T = len(h2); Y = np.zeros((T, 2), np.int64)
    z3 = np.zeros(2, np.int64); z5 = np.zeros(2, np.int64); L = np.zeros(2, np.int64)
    s0, s3, s5 = (int(v) for v in S); m3 = m5 = my = 0
    u0, u3, u5 = (v.tolist() for v in u)
    z3x = z3y = z5x = z5y = lx = ly = 0
    for t in range(T):
        z3x += u3[t][0] - (z3x >> RK[0]); z3y += u3[t][1] - (z3y >> RK[0])
        z5x += u5[t][0] - (z5x >> RK[1]); z5y += u5[t][1] - (z5y >> RK[1])
        yx = (u0[t][0] >> s0) + (z3x >> s3) + (z5x >> s5); yy = (u0[t][1] >> s0) + (z3y >> s3) + (z5y >> s5)
        m3 = max(m3, abs(z3x), abs(z3y)); m5 = max(m5, abs(z5x), abs(z5y)); my = max(my, abs(yx), abs(yy))
        if hp > 0:
            ox = yx - (lx >> hp); oy = yy - (ly >> hp); lx += ox; ly += oy
        else:
            ox, oy = yx, yy
        Y[t, 0] = ox; Y[t, 1] = oy
    if stats is not None:
        stats.update(u=int(max(np.abs(v).max() for v in u)), z3=int(m3), z5=int(m5), y=int(my))
    return Y


def check_widths(st, aib=13, sb=16, aw=16, ub=24):
    """The registers of rtl/neat_fb.v hold the values of st (replay and readout statistics) without overflow."""
    lim = {"drive": 1 << (aib - 1), "filt": 1 << (sb - 1), "a1": 1 << (aw - 1), "a2": 1 << (aw - 1)}
    if "u" in st:
        lim.update(u=1 << (ub - 1), z3=1 << (ub + RK[1] - 1), z5=1 << (ub + RK[1] - 1), y=1 << (ub + RK[1] - 1))
    bad = {k: (st[k], v) for k, v in lim.items() if st[k] >= v}
    assert not bad, f"a register of the filter-bank part would overflow: {bad}"
