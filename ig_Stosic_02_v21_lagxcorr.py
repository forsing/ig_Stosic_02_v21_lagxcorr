from __future__ import annotations

# IG = Information Geometry (informaciona geometrija) 

"""
inspiration / upgrade  <--->  inspiracija / nadogradnja


Dragan Stošić / dva rada LUCES / ESP32 osvetljenje: 

1. Empirijska IG: Fisher metric, Multi-Chart (kad signal padne prelaz chartova), Christoffel / Levi-Civita, Histerezis.
https://zenodo.org/records/20094759
(DOI 10.5281/zenodo.20094759) — Fisher, chartovi, Christoffel, histerezis.

2. Ceo experimentalni sloj (paper + data + PVS) — ovo je „journal-ready“ paket. 
isti Manifold + mikro-ekscitacija + Fisher-preconditioned kontrola (A/B −25% jitter) + PVS dokazi + senzorski CSV.
https://zenodo.org/records/20389804
(novija PDF verzija: https://zenodo.org/records/20393695)
Naslov: Excitation-Dependent Observability Geometry…
Sadrži: paper 15 str, 6 CSV (boot…), serial logovi, PVS dokazi, A/B Boot 291 (GEO −25% jitter).
"""


"""
Fisher metrika na porodici raspodela nad istorijom (npr. frekvencije / uslovne raspodele)
multi-chart kad „observabilnost“ padne (npr. drugačiji režim / era)
natural gradient (Fisher precondition) ako nešto optimizujem 
histerezis putanja kroz vreme
mikro-ekscitacija (loto ne možeš da „probudiš“ kao lampu); PVS dokazi.
"""



"""
χ × presence: skor = r(0) − max|r(ℓ>0)| (lag≈0 kauzalnost).

lag / cross-korelacija → next

item 3/5: kauzalni odziv (paper 2: lag≈0).

Driver: χ_t = log((cold+ε)/(warm+ε))
Za broј n: r_n(ℓ) = corr(χ_{t−ℓ}, presence_n,t)  na istoriji

  peak_lag = argmax_ℓ |r_n(ℓ)|
  skor = r_n(0) − max_{ℓ>0} |r_n(ℓ)|   (+ blagi excess)

Brojevi sa jačim lag-0 odzivom (kauzalno) > odloženi odziv.
Ban last; next. CSV ceo, seed=39.
"""



import csv
from collections import Counter
from math import log
from pathlib import Path

import numpy as np

SEED = 39
FRONT_N = 39
FRONT_SELECT = 7
EPS = 1e-6
MAX_LAG = 5
CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "loto7_4650_k56.csv"

np.random.seed(SEED)


def load_draws(csv_path: Path = CSV_PATH) -> np.ndarray:
    draws = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            if len(row) < FRONT_SELECT:
                continue
            try:
                draw = sorted(int(x.strip()) for x in row[:FRONT_SELECT])
            except ValueError:
                continue
            if len(draw) == FRONT_SELECT and all(1 <= x <= FRONT_N for x in draw):
                if len(set(draw)) == FRONT_SELECT:
                    draws.append(draw)
    if not draws:
        raise ValueError(f"Nema validnih kola u {csv_path}")
    return np.array(draws, dtype=int)


def chi_of(draw) -> float:
    cold = sum(1 for x in draw if int(x) <= 13)
    warm = sum(1 for x in draw if int(x) >= 27)
    return log((cold + EPS) / (warm + EPS))


def presence_matrix(draws: np.ndarray) -> np.ndarray:
    present = np.zeros((len(draws), FRONT_N), dtype=float)
    for i, d in enumerate(draws):
        for x in d.tolist():
            present[i, int(x) - 1] = 1.0
    return present


def global_p(draws: np.ndarray) -> np.ndarray:
    cnt = Counter(draws.reshape(-1).tolist())
    n_slots = len(draws) * FRONT_SELECT
    return np.array([cnt.get(i, 0) / n_slots for i in range(1, FRONT_N + 1)], dtype=float)


def xcorr_at_lag(driver: np.ndarray, y: np.ndarray, lag: int) -> float:
    """
    corr(driver[t−lag], y[t]) za t u [lag .. T−1].
    lag=0 → istovremeni odziv.
    """
    if lag < 0 or lag >= len(driver):
        return 0.0
    x = driver[: len(driver) - lag] if lag > 0 else driver
    yy = y[lag:] if lag > 0 else y
    # poravnaj dužine
    m = min(len(x), len(yy))
    if m < 20:
        return 0.0
    x = x[-m:]
    yy = yy[-m:]
    sx, sy = float(x.std()), float(yy.std())
    if sx < 1e-12 or sy < 1e-12:
        return 0.0
    return float(np.corrcoef(x, yy)[0, 1])


def lag_profiles(
    chi: np.ndarray, present: np.ndarray, max_lag: int = MAX_LAG
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    r0[n], r_peak_pos[n], peak_lag[n]
    """
    r0 = np.zeros(FRONT_N)
    r_max_pos = np.zeros(FRONT_N)
    peak_lag = np.zeros(FRONT_N, dtype=int)
    for i in range(FRONT_N):
        y = present[:, i]
        rs = [xcorr_at_lag(chi, y, ell) for ell in range(max_lag + 1)]
        r0[i] = rs[0]
        abs_rs = [abs(r) for r in rs]
        peak_lag[i] = int(np.argmax(abs_rs))
        r_max_pos[i] = max(abs_rs[1:]) if max_lag >= 1 else 0.0
    return r0, r_max_pos, peak_lag


def number_scores(
    r0: np.ndarray,
    r_max_pos: np.ndarray,
    peak_lag: np.ndarray,
    p_glob: np.ndarray,
    ban: set[int],
) -> dict[int, float]:
    """
    kauzalni surplus: lag-0 minus najjači odloženi |r|;
    bonus ako peak_lag==0; + blagi excess.
    """
    p0 = 1.0 / FRONT_N
    out = {}
    for i in range(FRONT_N):
        n = i + 1
        if n in ban:
            out[n] = -1e18
            continue
        causal = float(r0[i] - r_max_pos[i])
        bonus = 0.15 if int(peak_lag[i]) == 0 else -0.05 * float(peak_lag[i])
        out[n] = causal + bonus + 0.15 * float(p_glob[i] - p0)
    return out


def _combo_fit(combo, score, target_sum, pos_means, target_odd, ban):
    nums = sorted(combo)
    if any(x in ban for x in nums):
        return -1e18
    s = sum(score[x] for x in nums)
    s -= 0.08 * abs(sum(nums) - target_sum)
    s -= 0.04 * sum(abs(nums[i] - pos_means[i]) for i in range(FRONT_SELECT))
    odd = sum(1 for x in nums if x % 2)
    s -= 0.3 * abs(odd - target_odd)
    return s


def predict_next(draws, score, ban):
    ranked = sorted((n for n in score if n not in ban), key=lambda n: (-score[n], n))
    target_sum = float(draws.sum(axis=1).mean())
    pos_means = [float(draws[:, i].mean()) for i in range(FRONT_SELECT)]
    target_odd = float(np.mean([sum(1 for x in d if x % 2) for d in draws]))
    candidates = [sorted(ranked[:FRONT_SELECT])]
    for start in range(0, min(20, len(ranked) - FRONT_SELECT + 1)):
        candidates.append(sorted(ranked[start : start + FRONT_SELECT]))
    best, best_fit = None, -1e18
    for base in candidates:
        fit = _combo_fit(base, score, target_sum, pos_means, target_odd, ban)
        if fit > best_fit:
            best_fit, best = fit, list(base)
        for i in range(FRONT_SELECT):
            for repl in ranked[:30]:
                cand = sorted(set(base[:i] + base[i + 1 :] + [repl]))
                if len(cand) != FRONT_SELECT:
                    continue
                fit = _combo_fit(cand, score, target_sum, pos_means, target_odd, ban)
                if fit > best_fit:
                    best_fit, best = fit, cand
    return best if best is not None else sorted(ranked[:FRONT_SELECT])


def run_ig_02_v21(csv_path: Path = CSV_PATH) -> None:
    draws = load_draws(csv_path)
    last = draws[-1]
    ban = set(int(x) for x in last.tolist())
    chi = np.array([chi_of(d) for d in draws], dtype=float)
    present = presence_matrix(draws)
    r0, r_max_pos, peak_lag = lag_profiles(chi, present)
    p_glob = global_p(draws)
    score = number_scores(r0, r_max_pos, peak_lag, p_glob, ban)
    combo = predict_next(draws, score, ban)

    n_lag0 = int((peak_lag == 0).sum())
    print(f"CSV: {csv_path.name}")
    print(
        f"Kola: {len(draws)} | seed={SEED} | MAX_LAG={MAX_LAG} | ig_02_v21 lag xcorr"
    )
    print(f"last: {last.tolist()}")
    print()
    print("=== lag / xcorr ===")
    print(
        {
            "n_peak_lag0": n_lag0,
            "mean_r0": round(float(r0.mean()), 6),
            "mean_r_delayed": round(float(r_max_pos.mean()), 6),
        }
    )
    print()
    ranked = sorted(
        ((n, float(score[n])) for n in range(1, FRONT_N + 1) if n not in ban),
        key=lambda t: (-t[1], t[0]),
    )
    print("=== top12 skor (causal surplus) ===")
    print([(n, round(sc, 6)) for n, sc in ranked[:12]])
    print()
    print("=== next (ig_02_v21 lag) ===")
    print("next:", combo)


if __name__ == "__main__":
    run_ig_02_v21()



"""
CSV: loto7_4650_k56.csv
Kola: 4650 | seed=39 | MAX_LAG=5 | ig_02_v21 lag xcorr
last: [4, 5, 6, 11, 12, 18, 28]

=== lag / xcorr ===
{'n_peak_lag0': 30, 'mean_r0': -6.7e-05, 'mean_r_delayed': 0.022738}

=== top12 skor (causal surplus) ===
[(2, 0.301583), (8, 0.276421), (7, 0.275158), (10, 0.273554), (3, 0.266611), (9, 0.261999), (13, 0.254201), (1, 0.235431), (15, 0.160668), (26, 0.11786), (17, 0.097234), (14, 0.089721)]

=== next (ig_02_v21 lag) ===
next: [1, 13, 14, 17, 26, 33, 36]
"""
