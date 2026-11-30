"""paper2_adopt_model_records.py <dir with the fixed-stack VM records> <outputs/paper2 dir> -- round 42.
Copies the fixed-stack records into a records directory under the committed names.  In the scenario and case records
the scheme 'bypass_daily' becomes the daily call with the coefficients averaged over the season's dates (the model as
now run, stardust-climate v0.2.2); the annual-date variant is kept as 'bypass_daily_annualdates'."""
import glob, json, os, shutil, sys
src, dst = sys.argv[1], sys.argv[2]
NOTE = (" | round 42, fixed stack (RRTMG fork v0.5.1, extension v0.2.1, climate v0.2.2, inputs v0.2.1): 'bypass_daily' = the daily call "
        "with the coefficients averaged over the season's dates; 'bypass_daily_annualdates' keeps the annual dates")
def swap(fn_in, fn_out):
    d = json.load(open(fn_in)); s = d["schemes"]
    if "bypass_daily_seasdates" in s:
        s["bypass_daily_annualdates"] = s["bypass_daily"]; s["bypass_daily"] = s.pop("bypass_daily_seasdates"); d["note"] = d.get("note", "") + NOTE
    json.dump(d, open(fn_out, "w"), indent=1)
swap(os.path.join(src, "model_scenario_test.json"), os.path.join(dst, "model_scenario_test.json"))
for f in ("model_fig3_test.json", "model_scenario_fixed_mu0.json"):
    if os.path.exists(os.path.join(src, f)): shutil.copy(os.path.join(src, f), os.path.join(dst, f))
cs = sorted(glob.glob(os.path.join(src, "cases", "*.json")))
os.makedirs(os.path.join(dst, "model_cases"), exist_ok=True)
for f in cs: swap(f, os.path.join(dst, "model_cases", os.path.basename(f)))
print(f"adopted scenario, fig3, fixed-mu0 and {len(cs)} case records into {dst}")
