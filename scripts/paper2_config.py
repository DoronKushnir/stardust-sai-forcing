"""paper2_config.py -- the configuration shared by every Paper-2 script (round 41): the anchor channel of
tau_meas, the colour-ratio pair, and the optics conventions, all as in Paper 1's adopted model.
analyze_extinction_to_albedo.py re-exports these names (ea.ANCHOR_NM, ea.RATIO_PAIR, ...); record_meta() is the
'config' entry written into every record.
"""
from __future__ import annotations

import os

# Occultation channels [nm], named and centred as in Paper 1 (SAGE III/ISS:
# 384, 448, 521, 756, 1021, 1544 nm; the Paper-1 instrument carries the
# triplet 448, 756, 1544).  Round 41 (the author: consistency with Paper 1): the
# anchor is 448 nm (was 449) and the colour-ratio pair is one that the
# Paper-1 triplet measures (was 449/1020).
# ANCHOR_NM and RATIO_PAIR are THE single source for every Paper-2 script.
# Environment overrides, for comparison runs only (records and figures are
# then written with the suffix PAIR_TAG so that nothing is overwritten):
#   ANCHOR_NM=449   RATIO_PAIR=448,756
CHANNELS_NM = [384.0, 448.0, 521.0, 756.0, 1021.0, 1544.0]
_DEFAULT_ANCHOR_NM = 448.0
_DEFAULT_RATIO_PAIR = (448.0, 1544.0)
ANCHOR_NM = float(os.environ.get("ANCHOR_NM", _DEFAULT_ANCHOR_NM))   # tau_meas anchor
RATIO_PAIR = (tuple(float(x) for x in os.environ["RATIO_PAIR"].split(","))
              if os.environ.get("RATIO_PAIR") else _DEFAULT_RATIO_PAIR)   # colour-ratio channels
PAIR_TAG = ("" if (ANCHOR_NM == _DEFAULT_ANCHOR_NM and RATIO_PAIR == _DEFAULT_RATIO_PAIR)
            else f"_a{ANCHOR_NM:.0f}_r{RATIO_PAIR[0]:.0f}-{RATIO_PAIR[1]:.0f}")
for _c in (ANCHOR_NM,) + RATIO_PAIR:
    if _c not in CHANNELS_NM:
        CHANNELS_NM = sorted(CHANNELS_NM + [_c])
ANCHOR_LABEL = f"{ANCHOR_NM:.0f}"                                   # for axis labels and printouts
RATIO_LABEL = f"\\alpha_{{{RATIO_PAIR[0]:.0f}}}/\\alpha_{{{RATIO_PAIR[1]:.0f}}}"   # TeX, for axis labels

# Optics conventions (round 41, as Paper 1's adopted model):
#  * uniaxial crystals (calcite, dolomite, alumina): the effective index of the
#    mean polarizability (sage3.materials.PolarizabilityMeanUniaxialRefractiveIndex);
#    UNIAXIAL_CONVENTION=raymean restores the arithmetic ray mean of rounds 1-40;
#  * background sulfate: Paper 1's calibrated-background member (Palmer-Williams
#    corrected to 215 K below 2.05 um, Lund Myhre 65 wt % / 223 K above);
#    SULFATE_OPTICS=pw75 restores Palmer-Williams 75 wt % at 215 K throughout.
#    The Pinatubo test keeps the volcanic Palmer-Williams optics ('sulfate_volcanic').
#    Round 42: the solution density of each sulfate population is the one Paper 1's code computes for its member
#    (65 wt % / 223 K: 1621 kg m-3), and the post-Hunga Tonga composite takes Paper 1's 72 wt % / 213 K member
#    ('sulfate_ht': Lund Myhre above 2.05 um, 1718 kg m-3); see analyze_extinction_to_albedo.MATERIALS.
# The single-column tests against RRTMG and the exact column (VM runs, stored) define their layer by an optical
# depth of 0.01 at 449 nm; the chain is evaluated on that same layer whatever the anchor of the product.
STORED_COLUMN_ANCHOR_NM = 449.0
UNIAXIAL_CONVENTION = os.environ.get("UNIAXIAL_CONVENTION", "polarizability")
SULFATE_OPTICS = os.environ.get("SULFATE_OPTICS", "lm65")



# round 42: the sweep of the paper's model comparison (Sect. 6.3).  validate_srf_model.py writes one record set per sweep
# (env SWEEP_SET, SWEEP_TARGET); the consumers of the paper's sweep numbers (tables, derived numbers, error budget) read
# the set named here.  '_rerun2611_az' = the model group's rerun of 20-21 Nov 2026 (corrected radiation code), the
# matched zero-aerosol control subtracted from the model forcing.  '' = the July 2026 sweep, raw target (the earlier set).
# Round 43: the 28 cases and the one-scenario test run with the model's code use the aerosol fields of this sweep as well, and
# their joins (paper2_model_scenario_compare.py, paper2_model_cases_compare.py) follow this tag.
SWEEP_TAG = os.environ.get("PAPER_SWEEP_TAG", "_rerun2611_az")
SWEEP_ENV = {"": {}, "_az": {"SWEEP_TARGET": "matched_zero"}, "_rerun2611": {"SWEEP_SET": "rerun2611"},
             "_rerun2611_az": {"SWEEP_SET": "rerun2611", "SWEEP_TARGET": "matched_zero"}}[SWEEP_TAG]


def record_meta() -> dict:
    """Configuration entries for the 'config' block of every record.  Key names containing '449' or '1020' in the
    records are historical: they hold the values at anchor_nm and for ratio_pair_nm."""
    return dict(anchor_nm=ANCHOR_NM, ratio_pair_nm=list(RATIO_PAIR), uniaxial_convention=UNIAXIAL_CONVENTION,
                sulfate_optics=SULFATE_OPTICS)
