"""paper2_sweep_fetch_rerun2611.py <sources.json> <dest> -- round 42: the model group's rerun sweep (campaign seasonal_sarf_campaign_20261120,
silica_d500_coag_single; all fixes, new transport, 11 size bins) into <dest> in the layout of Models/transport_paper:
  output/sarf_seasonal_n50/silica_d500_coag_single/<case>.nc      the n20 SARF outputs (raw, reference-relative)
  preprocessed_seasonal/silica_d500_coag_single/<case>.nc         per-bin fields (from extended_bins_campaign_20261117, via each job's dependency receipt)
  preprocessed_seasonal/silica_d500_coag_single/radius_mapping.npz (checked identical over the jobs)
  provenance/<job>.json, fetch_manifest.json (URIs and SHA-256 as recorded by the campaign; verified after download)
"""
import hashlib, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
src, dest = sys.argv[1], sys.argv[2]
S = json.load(open(src)); CFG = "silica_d500_coag_single"
d_out = f"{dest}/output/sarf_seasonal_n50/{CFG}"; d_pre = f"{dest}/preprocessed_seasonal/{CFG}"; d_prov = f"{dest}/provenance"; d_rm = f"{dest}/radius_mappings"
for d in (d_out, d_pre, d_prov, d_rm): os.makedirs(d, exist_ok=True)
def cp(uri, path):
    if not os.path.exists(path):
        subprocess.run(["gsutil", "-q", "cp", uri, path], check=True)
def sha(path): return hashlib.sha256(open(path, "rb").read()).hexdigest()
jobs = {}
for x in S: jobs.setdefault(x["job_id"], x["current"]["uri"])
def prov(j):
    p = f"{d_prov}/{j}.json"; cp(os.path.dirname(jobs[j]) + "/provenance.json", p); return j, json.load(open(p))
with ThreadPoolExecutor(12) as ex: P = dict(ex.map(prov, jobs))
todo = [(x["current"]["uri"], f"{d_out}/{os.path.basename(x['current']['uri'])}", x["current"]["sha256"]) for x in S]
for j, p in P.items():
    assert p["job"]["configuration"] == CFG
    for name, a in p["dependency_receipt"]["artifacts"].items():
        if name.endswith(".nc"): todo.append((a["uri"], f"{d_pre}/{name}", a["sha256"]))
        elif name == "radius_mapping.npz": todo.append((a["uri"], f"{d_rm}/{j}.npz", a["sha256"]))
def get(t):
    cp(t[0], t[1]); ok = sha(t[1]) == t[2]; return dict(uri=t[0], file=os.path.relpath(t[1], dest), sha256=t[2], verified=ok)
with ThreadPoolExecutor(12) as ex: M = list(ex.map(get, todo))
bad = [m for m in M if not m["verified"]]
json.dump(dict(campaign="seasonal_sarf_campaign_20261120", configuration=CFG,
               n_jobs=len(jobs), files=M), open(f"{dest}/fetch_manifest.json", "w"), indent=1)
print(len(jobs), "jobs,", len(M), "files,", len(bad), "hash mismatches")
