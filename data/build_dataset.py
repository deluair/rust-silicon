"""Build binary dataset and provenance manifest for Rust (1987) Harold Zurcher bus data.

Primary source:
  John Rust (1987), "Optimal Replacement of GMC Bus Engines: An Empirical Model
  of Harold Zurcher", Econometrica 55(5), 999-1033.
  Groups 1-4 extract (104 buses, 8,260 raw monthly observations -> 8,156 monthly
  transitions, 60 engine replacements, 90 mileage bins of 5,000 miles each) from
  Aguirregabiria & Mira (2010) / Rust NFXP archive mirror:
    https://raw.githubusercontent.com/amrods/zurcher/master/data1234.csv
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import pathlib
import struct

ROOT = pathlib.Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data" / "zurcher_groups1234.csv"
BIN_PATH = ROOT / "data" / "rust_zurcher.bin"
MANIFEST_PATH = ROOT / "data" / "manifest.json"

MAGIC_IN = 0x5255535453494C31  # "RUSTSIL1"
NUM_STATES = 90
BIN_WIDTH_MILES = 5000
BETA = 0.9999
COST_SCALE = 0.001
INIT_RC = 10.0
INIT_TH1 = 2.5
TOL = 1e-14
MAX_CONTR = 20
MAX_NK = 25
MAX_OUTER = 20

# 25 x 20 = 500 profile-likelihood grid points spanning RC in [7.5, 12.5], th1 in [1.5, 4.0]
GRID_RC_N = 25
GRID_TH1_N = 20
K_SWEEP = GRID_RC_N * GRID_TH1_N


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fit_reduced_form_logit(n0: list[float], n1: list[float]) -> list[float]:
    """Fit quadratic logistic regression P(replace|x) = sigmoid(a0 + a1*u + a2*u^2), u = x/90.

    Pure stdlib Newton-Raphson (3x3) so data build needs zero external packages.
    """
    a = [-6.0, 4.0, 0.0]
    S = len(n0)
    for _ in range(40):
        g = [0.0, 0.0, 0.0]
        H = [[0.0, 0.0, 0.0] for _ in range(3)]
        for s in range(S):
            ns = n0[s] + n1[s]
            if ns == 0.0:
                continue
            u = s / float(S)
            phi = [1.0, u, u * u]
            z = a[0] + a[1] * u + a[2] * u * u
            p = 1.0 / (1.0 + math.exp(-z)) if z >= 0.0 else math.exp(z) / (1.0 + math.exp(z))
            r = n1[s] - ns * p
            w = ns * p * (1.0 - p)
            for i in range(3):
                g[i] += r * phi[i]
                for j in range(3):
                    H[i][j] += w * phi[i] * phi[j]
        # Solve 3x3 H * step = g via Gaussian elimination with partial pivoting
        M = [H[i][:] + [g[i]] for i in range(3)]
        for col in range(3):
            piv = max(range(col, 3), key=lambda r_i: abs(M[r_i][col]))
            M[col], M[piv] = M[piv], M[col]
            d = M[col][col]
            for j in range(col, 4):
                M[col][j] /= d
            for r_i in range(3):
                if r_i != col:
                    f = M[r_i][col]
                    for j in range(col, 4):
                        M[r_i][j] -= f * M[col][j]
        step = [M[i][3] for i in range(3)]
        for i in range(3):
            a[i] += step[i]
        if max(abs(v) for v in step) < 1e-13:
            break

    p1_rf = []
    for s in range(S):
        u = s / float(S)
        z = a[0] + a[1] * u + a[2] * u * u
        p = 1.0 / (1.0 + math.exp(-z)) if z >= 0.0 else math.exp(z) / (1.0 + math.exp(z))
        p1_rf.append(p)
    return p1_rf


def build() -> dict:
    with CSV_PATH.open("r", newline="") as f:
        rows = list(csv.DictReader(f))

    by_id: dict[int, list[dict[str, str]]] = {}
    groups: dict[str, set[int]] = {}
    for r in rows:
        bid = int(r["id"])
        by_id.setdefault(bid, []).append(r)
        groups.setdefault(r["group"], set()).add(bid)

    n0 = [0.0] * NUM_STATES
    n1 = [0.0] * NUM_STATES
    dx_counts = [0, 0, 0]
    n_trans = 0
    max_miles = 0

    for bid in sorted(by_id):
        b_rows = by_id[bid]
        for i in range(1, len(b_rows)):
            prev_m = int(b_rows[i - 1]["miles"])
            curr_m = int(b_rows[i]["miles"])
            max_miles = max(max_miles, curr_m)
            prev_s = min(prev_m // BIN_WIDTH_MILES, NUM_STATES - 1)
            curr_s = min(curr_m // BIN_WIDTH_MILES, NUM_STATES - 1)
            prev_d = int(b_rows[i - 1]["replace"])
            curr_d = int(b_rows[i]["replace"])
            dx = curr_s if prev_d == 1 else (curr_s - prev_s)
            dx_c = 0 if dx <= 0 else min(2, dx)
            dx_counts[dx_c] += 1
            if curr_d == 1:
                n1[curr_s] += 1.0
            else:
                n0[curr_s] += 1.0
            n_trans += 1

    assert n_trans == 8156, f"Expected 8156 transitions, got {n_trans}"
    p0 = dx_counts[0] / float(n_trans)
    p1 = dx_counts[1] / float(n_trans)
    p2 = dx_counts[2] / float(n_trans)
    p1_rf = fit_reduced_form_logit(n0, n1)

    sweep_rc = []
    sweep_th1 = []
    for i in range(GRID_RC_N):
        rc_v = 7.5 + (5.0 * i) / (GRID_RC_N - 1)
        for j in range(GRID_TH1_N):
            th_v = 1.5 + (2.5 * j) / (GRID_TH1_N - 1)
            sweep_rc.append(rc_v)
            sweep_th1.append(th_v)
    assert len(sweep_rc) == K_SWEEP

    header = struct.pack(
        "<QQQQddddddddQQQQ",
        MAGIC_IN,
        NUM_STATES,
        K_SWEEP,
        n_trans,
        BETA,
        COST_SCALE,
        p0,
        p1,
        p2,
        INIT_RC,
        INIT_TH1,
        TOL,
        MAX_CONTR,
        MAX_NK,
        MAX_OUTER,
        0,
    )
    assert len(header) == 128

    payload = (
        header
        + struct.pack(f"<{NUM_STATES}d", *n0)
        + struct.pack(f"<{NUM_STATES}d", *n1)
        + struct.pack(f"<{NUM_STATES}d", *p1_rf)
        + struct.pack(f"<{K_SWEEP}d", *sweep_rc)
        + struct.pack(f"<{K_SWEEP}d", *sweep_th1)
    )
    BIN_PATH.write_bytes(payload)

    manifest = {
        "dataset": "Rust (1987) Harold Zurcher Madison Metro Bus Engine Replacement (Groups 1-4)",
        "source_url": "https://raw.githubusercontent.com/amrods/zurcher/master/data1234.csv",
        "upstream_archive": "https://editorialexpress.com/jrust/nfxp.html",
        "citations": [
            "Rust, J. (1987). Optimal Replacement of GMC Bus Engines: An Empirical Model of Harold Zurcher. Econometrica, 55(5), 999-1033.",
            "Hotz, V. J., & Miller, R. A. (1993). Conditional Choice Probabilities and the Estimation of Dynamic Models. Review of Economic Studies, 60(3), 497-529.",
            "Aguirregabiria, V., & Mira, P. (2010). Dynamic Discrete Choice Structural Models: A Survey. Journal of Econometrics, 156(1), 38-67.",
            "Iskhakov, F., Lee, J., Rust, J., Schjerning, B., & Seo, K. (2016). Comment on 'Constrained Optimization Approaches to Estimation of Structural Models'. Econometrica, 84(1), 365-370.",
        ],
        "files": {
            "zurcher_groups1234.csv": {
                "bytes": CSV_PATH.stat().st_size,
                "sha256": sha256_file(CSV_PATH),
            },
            "rust_zurcher.bin": {
                "bytes": BIN_PATH.stat().st_size,
                "sha256": sha256_file(BIN_PATH),
            },
        },
        "summary": {
            "raw_rows": len(rows),
            "unique_buses": len(by_id),
            "monthly_transitions": n_trans,
            "engine_replacements": int(sum(n1)),
            "mileage_bins": NUM_STATES,
            "bin_width_miles": BIN_WIDTH_MILES,
            "max_observed_miles": max_miles,
            "buses_by_group": {k: len(v) for k, v in sorted(groups.items())},
            "transition_counts_0_1_2": dx_counts,
            "transition_probs": [p0, p1, p2],
            "discount_factor_beta": BETA,
            "cost_scale": COST_SCALE,
            "sweep_grid_points": K_SWEEP,
            "sweep_rc_range": [7.5, 12.5],
            "sweep_th1_range": [1.5, 4.0],
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    info = build()
    print(json.dumps(info["summary"], indent=2))
    print("CSV SHA-256:", info["files"]["zurcher_groups1234.csv"]["sha256"])
    print("BIN SHA-256:", info["files"]["rust_zurcher.bin"]["sha256"])
