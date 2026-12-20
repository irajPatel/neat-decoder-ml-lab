"""A ROUGH power estimate from work counts, calibrated on chips we measured. NOT a simulation.

    from neatkit import power
    est = power.estimate({"mac": {"weight_adds": 3300, "cycles": 102, "filters": 100}, "flip_flops": 20000, "hardwired_weights": 9000})
    power.show(est)

Read this before trusting a number:
* Every constant below comes from gate-level power estimates BEFORE layout (OpenSTA on the synthesised sky130
  netlist, first 100 test bins per session) of designs we built (tables at the end). The official score is measured
  AFTER layout, typically 1.3 to 1.9 times higher. The estimate gives that range too.
* It is checked only on two circuit families: the spiking circuit of MASIHA / Hyper Grey (D2) and our GamAM
  filter-bank network. A new kind of circuit can be far off (a factor of 2 is possible). Use it to COMPARE ideas
  and to throw out hopeless ones early, never as the final number. The real number needs synthesis and the
  challenge's power flow (docs/HANDOFF.md).
* The 10 µW limit is after layout. Aim for at most about 5 µW before layout to be safe; today's record (MASIHA 3)
  is 5.20 µW after layout.

Components (give only the ones your design has; counts are averages per 4 ms bin, see neatkit.work):
  "spiking":       {"live_neurons", "membrane_clocks"}            the D2 / MASIHA spiking circuit
  "filter_banks":  {"count", "sparsity"}                          Hyper Grey 3's change-only filter network (D2 has 2)
  "mac":           {"weight_adds", "cycles", "filters"}           a sequential add-only layer circuit (our GamAM chip);
                                                                  filters = leaky integrators updated every bin
  "flip_flops":    bits of state and per-session settings outside the components above (leakage)
  "hardwired_weights": nonzero fixed weights outside the components above (cells, so leakage)
"""
from __future__ import annotations

# ---- calibration (µW before layout, sky130 typical corner, 4 ms bins) -------------------------------------------
SPIKING_PER_NEURON = 2.90e-3      # fixed cost of one live neuron (register, clock gate, adder, its share of control)
SPIKING_PER_CLOCK = 3.15e-4       # one membrane clock per bin (fit: Hyper Grey 3 dense vs our sparse chip)
FB_BANK_DENSE = 0.80              # one change-only filter network, Hyper Grey 3 (3 sessions mean)
FB_BANK_SPARSE50 = 0.76           # the same with 50 % zero hidden weights (D2): mostly fixed work per bin
READOUT = 0.03                    # joint read-out of the spiking + filter design
MAC_PER_ADD = (0.7e-3, 0.9e-3, 1.0e-3)   # per weight addition per bin (low, mid, high): GamAM layer 2 / mean / layer 1
MAC_PER_CYCLE = 1.0e-2            # controller and wiring per clock cycle per bin (GamAM "glue": 2.65 µW at 265 cycles)
MAC_PER_FILTER = 2.0e-3          # one leaky integrator updated every bin (GamAM: 100 filters, 0.20 µW)
LEAK_PER_FF = 8.4e-3 / 1000       # 8.4 nW per flip-flop (sky130 dfxtp_1)
CELLS_PER_WEIGHT = (4, 6, 8)      # logic cells per nonzero hardwired weight (D2 about 4.8, GamAM about 8)
LEAK_PER_CELL = 3.0e-3 / 1000     # 3 nW per logic cell (D2 3.6, GamAM 2.3)
LAYOUT_FACTOR = (1.3, 1.9)        # after layout / before layout: MASIHA's notes 1.3, J.d'Arc's chip 1.89


def estimate(spec: dict) -> dict:
    """Return {"before_layout": (low, mid, high), "after_layout": (low, high), "parts": {...}} in µW."""
    parts = {}
    if "spiking" in spec:
        s = spec["spiking"]
        p = s["live_neurons"] * SPIKING_PER_NEURON + s["membrane_clocks"] * SPIKING_PER_CLOCK
        parts["spiking"] = (0.9 * p, p, 1.1 * p)
    if "filter_banks" in spec:
        f = spec["filter_banks"]
        sp = f.get("sparsity", 0.0)
        per = FB_BANK_DENSE + (FB_BANK_SPARSE50 - FB_BANK_DENSE) * min(sp, 0.5) / 0.5
        p = f["count"] * per
        parts["filter_banks"] = (0.9 * p, p, 1.1 * p)
        parts["readout"] = (READOUT,) * 3
    if "mac" in spec:
        m = spec["mac"]
        base = m.get("cycles", 0) * MAC_PER_CYCLE + m.get("filters", 0) * MAC_PER_FILTER
        parts["mac"] = tuple(base + m["weight_adds"] * e for e in MAC_PER_ADD)
    ff = spec.get("flip_flops", 0) * LEAK_PER_FF
    hw = spec.get("hardwired_weights", 0)
    if ff or hw:
        parts["leakage"] = tuple(ff + hw * c * LEAK_PER_CELL for c in CELLS_PER_WEIGHT)
    lo, mid, hi = (sum(v[i] for v in parts.values()) for i in range(3))
    return {"before_layout": (lo, mid, hi), "after_layout": (lo * LAYOUT_FACTOR[0], hi * LAYOUT_FACTOR[1]),
            "parts": {k: v[1] for k, v in parts.items()}}


def show(est: dict, name: str = "design") -> None:
    lo, mid, hi = est["before_layout"]
    a, b = est["after_layout"]
    parts = ", ".join(f"{k} {v:.2f}" for k, v in est["parts"].items())
    print(f"{name}: ESTIMATE before layout {mid:.2f} µW ({lo:.2f}-{hi:.2f}); after layout about {a:.1f}-{b:.1f} µW "
          f"[{parts}]  (rough, from our measured chips; not a simulation)")


# ---- the measured designs behind the constants, and a check of the formula on them ------------------------------
# before layout = gate-level estimate on the synthesised netlist (mean of the 3 sessions unless noted)
MEASURED = [
    # name, spec, measured µW before layout, note
    ("Hyper Grey 3 (dense)", {"spiking": {"live_neurons": 222, "membrane_clocks": 2674},
                              "filter_banks": {"count": 2}}, 3.151, "used for the fit"),
    ("sparse spiking + dense banks", {"spiking": {"live_neurons": 237, "membrane_clocks": 1337},
                                      "filter_banks": {"count": 2}}, 2.802, "used for the fit"),
    ("D2 (validation models)", {"spiking": {"live_neurons": 232, "membrane_clocks": 1307},
                                "filter_banks": {"count": 2, "sparsity": 0.5}}, 2.713, "not used for the fit: a real check"),
    ("GamAM chip, plain", {"mac": {"weight_adds": 8685, "cycles": 265, "filters": 100}, "flip_flops": 19000,
                           "hardwired_weights": 8700}, 11.05, "session 0622; the mac constants come from this chip"),
    ("GamAM chip, lean (dead-bands 2, 1)", {"mac": {"weight_adds": 3300, "cycles": 102, "filters": 100}, "flip_flops": 19000,
                                            "hardwired_weights": 8700}, 4.48, "same chip, other setting: a real check"),
]
# official results AFTER layout (challenge leaderboard, December 2026), for orientation
OFFICIAL = [("starter template", 0.408, 0.553), ("organisers' baseline SNN 2x128", 0.7259, 5.99),
            ("J.d'Arc GamAM-MLP", 0.7447, 6.37), ("smallwave SNN-FB", 0.7614, 8.69),
            ("Hyper Grey 1", 0.7629, 5.04), ("MASIHA 3 (record)", 0.7625, 5.20)]


def backtest() -> None:
    print("formula vs measured (µW before layout):")
    for name, spec, meas, note in MEASURED:
        mid = estimate(spec)["before_layout"][1]
        print(f"  {name:38s} estimate {mid:6.2f}   measured {meas:6.2f}   {100 * (mid / meas - 1):+5.1f} %   ({note})")
    print("official results after layout (R², µW):")
    for name, r2, uw in OFFICIAL:
        print(f"  {name:38s} {r2:.4f}  {uw:5.2f} µW")


if __name__ == "__main__":
    backtest()
