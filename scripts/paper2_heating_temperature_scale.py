"""Temperature scale of the heating under the damping times fitted to Pinatubo (Paper 2, Sect. 7.6).

T' = (heating rate per Tg) x (effective damping time), for the pair of a measured heating and a
radio-occultation temperature. Inputs are existing records only:
  outputs/paper2/q_profile.json                 heating rate per Tg [K/day], global mean and maxima
  outputs/paper2/pinatubo_temperature_test.json effective damping times and residual variability
Output: outputs/paper2/heating_temperature_scale.json
"""
import json
from pathlib import Path

import numpy as np

OUT = Path("outputs/paper2")
q = json.load(open(OUT / "q_profile.json"))["per_tg"]
p = json.load(open(OUT / "pinatubo_temperature_test.json"))

lev = p["by_level"]["30 hPa"]
tau_best = [float(x) for x in lev["tau_eff_best_d"]]
tau_rng = [float(x) for x in lev["tau_eff_incl_fit_and_method_d"]]
ser = [v for k, v in p["series"].items() if v["level"] == "30 hPa"]
sigma = float(np.mean([s["sigma_K"] for s in ser]))
r1 = float(np.mean([s["lag1_autocorrelation"] for s in ser]))
TAU_TEXT = (3.0, 5.0)   # the rounded range quoted in the text
BURDENS = (1, 3, 10, 28)  # Tg; 28 Tg of silica is the deployment scale of Sect. 2 (offsets 3.7 W m-2)
RO_CLASS_K = 0.1        # class of radio-occultation monthly zonal means (Steiner et al., 2020)

res = dict(note="paper2_heating_temperature_scale.py: T' = Q tau_eff per Tg, damping times of the Pinatubo fit at 30 hPa",
           tau_eff_best_d=tau_best, tau_eff_incl_fit_and_method_d=tau_rng, tau_eff_text_d=TAU_TEXT,
           sigma_residual_30hPa_K=sigma, lag1_autocorrelation=r1, materials={})
for m in ("silica", "alumina"):
    rates = dict(glob=q[m]["dTdt_K_day_glob"], eq=q[m]["dTdt_K_day_eq"], max_le60=q[m]["dTdt_K_day_max_le60"])
    lo, hi = rates["glob"] * TAU_TEXT[0], rates["max_le60"] * TAU_TEXT[1]
    ent = dict(rate_K_day_per_tg=rates, dT_K_per_tg_range=[lo, hi],
               dT_K_per_tg_record_tau=[rates["glob"] * tau_rng[0], rates["max_le60"] * tau_rng[1]],
               dT_K_by_burden={f"{b:g} Tg": [b * lo, b * hi] for b in BURDENS}, burden_Tg_for_RO_class=[RO_CLASS_K / hi, RO_CLASS_K / lo])
    # months of averaging for the mean of the residual to fall to a third of the signal (3 sigma), AR(1) residual
    infl = (1 + r1) / (1 - r1)
    ent["months_for_3sigma"] = {f"{b:g} Tg": [float(infl * (3 * sigma / (b * x)) ** 2) for x in (hi, lo)] for b in BURDENS}
    # referee report 6, comment 6: the exact variance of the mean of N months of a stationary AR(1) series,
    # var = sigma^2 / N * [1 + 2 sum_{k=1}^{N-1} (1 - k/N) r^k]; the smallest N with 3 sqrt(var) <= signal
    def _n_exact(signal):
        for n in range(1, 100000):
            k = np.arange(1, n)
            var = sigma ** 2 / n * (1 + 2 * np.sum((1 - k / n) * r1 ** k))
            if 3 * np.sqrt(var) <= signal:
                return n
        return None
    ent["months_for_3sigma_exact_finite_mean"] = {f"{b:g} Tg": [_n_exact(b * x) for x in (hi, lo)] for b in BURDENS}
    res["materials"][m] = ent
    print(f"{m}: rate {rates['glob']*1e3:.1f} (global) to {rates['max_le60']*1e3:.1f} (max) mK/day per Tg; "
          f"T' {lo:.3f}-{hi:.3f} K per Tg; 10 Tg {10*lo:.2f}-{10*hi:.2f} K; 28 Tg {28*lo:.2f}-{28*hi:.2f} K; "
          f"burden for 0.1 K {RO_CLASS_K/hi:.1f}-{RO_CLASS_K/lo:.1f} Tg")
    for b, v in ent["months_for_3sigma"].items():
        e = ent["months_for_3sigma_exact_finite_mean"][b]
        print(f"   months of averaging for 3 sigma at {b}: {v[0]:.1f} to {v[1]:.1f} (long-record formula), {e[0]} to {e[1]} (exact finite mean)")
print(f"tau_eff 30 hPa: best {tau_best}, with fits and methods {tau_rng}; residual sigma {sigma:.2f} K, lag-1 {r1:.2f}")
json.dump(res, open(OUT / "heating_temperature_scale.json", "w"), indent=1)
