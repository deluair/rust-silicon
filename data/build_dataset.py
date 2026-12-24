"""Build and verify binary dataset and provenance manifest for Rust (1987) Harold Zurcher bus data.

Primary source:
  John Rust (1987), "Optimal Replacement of GMC Bus Engines: An Empirical Model
  of Harold Zurcher", Econometrica 55(5), 999-1033.
  Groups 1-4 extract (`data1234.csv`, attributed to Aguirregabiria & Mira 2010;
  104 buses, 8,260 raw monthly rows -> 8,156 monthly transitions, 60 engine
  replacements, 90 mileage bins of 5,000 miles each) retrieved 2026-12-23 from:
    https://github.com/amrods/zurcher (data1234.csv)
"""

from __future__ import annotations

import argparse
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

# 25 x 20 = 500 joint likelihood grid points spanning RC in [7.5, 12.5], th1 in [1.5, 4.0]
GRID_RC_N = 25
GRID_TH1_N = 20
K_SWEEP = GRID_RC_N * GRID_TH1_N


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    return sha256_bytes(path.read_bytes())


def fit_reduced_form_logit(n0: list[float], n1: list[float]) -> tuple[list[float], list[float]]:
    """Fit quadratic logistic regression P(replace|x) = sigmoid(a0 + a1*u + a2*u^2), u = x/90.

    Pure stdlib Newton-Raphson (3x3) so data build needs zero external packages.
    Note: fitted CCPs peak near state 63 and decline above it; states 78-89 have zero
    observations in the Groups 1-4 sample.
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
    return p1_rf, a


def build_payload_and_summary() -> tuple[bytes, dict]:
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
    dx_counts_pooled = [0, 0, 0]  # 0, 1, 2+ (clamps dx > 2 into bin 2+)
    dx_counts_exact = [0, 0, 0, 0]  # 0, 1, 2, >2
    gt2_events: list[dict] = []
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
            if dx <= 0:
                dx_counts_exact[0] += 1
            elif dx == 1:
                dx_counts_exact[1] += 1
            elif dx == 2:
                dx_counts_exact[2] += 1
            else:
                dx_counts_exact[3] += 1
                gt2_events.append(
                    {
                        "bus_id": bid,
                        "from_t": b_rows[i - 1]["t"],
                        "to_t": b_rows[i]["t"],
                        "dx_bins": dx,
                    }
                )
            dx_c = 0 if dx <= 0 else min(2, dx)
            dx_counts_pooled[dx_c] += 1
            if curr_d == 1:
                n1[curr_s] += 1.0
            else:
                n0[curr_s] += 1.0
            n_trans += 1

    assert n_trans == 8156, f"Expected 8156 transitions, got {n_trans}"
    p0 = dx_counts_pooled[0] / float(n_trans)
    p1 = dx_counts_pooled[1] / float(n_trans)
    p2 = dx_counts_pooled[2] / float(n_trans)
    p1_rf, logit_coefs = fit_reduced_form_logit(n0, n1)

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

    summary = {
        "raw_rows": len(rows),
        "unique_buses": len(by_id),
        "monthly_transitions": n_trans,
        "engine_replacements": int(sum(n1)),
        "mileage_bins": NUM_STATES,
        "bin_width_miles": BIN_WIDTH_MILES,
        "max_observed_miles": max_miles,
        "buses_by_group": {k: len(v) for k, v in sorted(groups.items())},
        "transition_counts_0_1_2plus": dx_counts_pooled,
        "transition_counts_exact_0_1_2_gt2": dx_counts_exact,
        "transitions_gt2_pooled_into_2plus": gt2_events,
        "transition_probs": [p0, p1, p2],
        "hm_first_stage_logit_coefs": logit_coefs,
        "discount_factor_beta": BETA,
        "cost_scale": COST_SCALE,
        "sweep_grid_points": K_SWEEP,
        "sweep_rc_range": [7.5, 12.5],
        "sweep_th1_range": [1.5, 4.0],
    }
    return payload, summary


def build() -> dict:
    payload, summary = build_payload_and_summary()
    BIN_PATH.write_bytes(payload)

    manifest = {
        "dataset": "Rust (1987) Harold Zurcher Madison Metro Bus Engine Replacement (Groups 1-4, Aguirregabiria-Mira data1234 extract)",
        "source_repo": "https://github.com/amrods/zurcher",
        "source_url": "https://raw.githubusercontent.com/amrods/zurcher/master/data1234.csv",
        "retrieved_date": "2026-12-23",
        "upstream_archive": "https://editorialexpress.com/jrust/nfxp.html",
        "provenance_note": (
            "Matches amrods/zurcher data1234.csv (Aguirregabiria & Mira 2010 extract of Rust 1987 Groups 1-4) "
            "byte-for-byte. Two transitions with dx > 2 (bus 78 Apr-82->May-82 dx=24; bus 101 Nov-84->Dec-84 dx=4) "
            "are pooled into the 2+ mileage-increment bin (95 exact dx=2 + 2 dx>2 = 97)."
        ),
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
        "summary": summary,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def check_pinned_manifest() -> dict:
    """Non-circular verification: verify committed CSV and BIN against pinned manifest.json
    (NEVER modifying manifest.json or BIN_PATH), then verify byte-identical rebuild reproducibility.
    """
    manifest = json.loads(MANIFEST_PATH.read_text())
    for fname, info in manifest["files"].items():
        fpath = ROOT / "data" / fname
        assert fpath.exists(), f"Missing tracked data file: {fpath}"
        raw = fpath.read_bytes()
        got_sha = sha256_bytes(raw)
        assert len(raw) == info["bytes"], f"Byte size mismatch for {fname}: {len(raw)} != {info['bytes']}"
        assert got_sha == info["sha256"], f"SHA-256 mismatch for {fname}: {got_sha} != {info['sha256']}"

    # Rebuild binary payload in memory from verified CSV and assert byte-identical reproducibility
    rebuilt_payload, rebuilt_summary = build_payload_and_summary()
    committed_bin = BIN_PATH.read_bytes()
    assert rebuilt_payload == committed_bin, (
        "Rebuilt rust_zurcher.bin differs from committed data/rust_zurcher.bin"
    )
    assert rebuilt_summary["monthly_transitions"] == 8156
    assert rebuilt_summary["mileage_bins"] == 90
    assert rebuilt_summary["transition_counts_exact_0_1_2_gt2"] == [2875, 5184, 95, 2]
    assert rebuilt_summary["transition_counts_0_1_2plus"] == [2875, 5184, 97]
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build or verify Rust (1987) Zurcher dataset.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify committed CSV and binary against pinned manifest.json without overwriting files.",
    )
    args = parser.parse_args()
    if args.check:
        m = check_pinned_manifest()
        print("PASS: pinned manifest SHA-256 & byte-identical rebuild verified (N=8,156, 90 bins)")
        print("CSV SHA-256:", m["files"]["zurcher_groups1234.csv"]["sha256"])
        print("BIN SHA-256:", m["files"]["rust_zurcher.bin"]["sha256"])
    else:
        info = build()
        print(json.dumps(info["summary"], indent=2))
        print("CSV SHA-256:", info["files"]["zurcher_groups1234.csv"]["sha256"])
        print("BIN SHA-256:", info["files"]["rust_zurcher.bin"]["sha256"])
