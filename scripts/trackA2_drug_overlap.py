#!/usr/bin/env python3
"""Expand GDSC2 ∩ PRISM shared-drug overlap for FigS6(d) via strict matching:
(1) broad_id (13-char prefix), (2) InChIKey connectivity layer (first 14 chars) from SMILES.
Merge + dedup, recompute cross-dataset per-drug r. No fabricated matches: a drug enters the
overlap only if it carries a real broad_id or a real RDKit-parsable SMILES on BOTH sides."""
import sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*"); warnings.filterwarnings("ignore")
P=Path(__file__).resolve().parents[1] / "data" / "processed"; A=P/"trackA"

# ---- A2 per-drug r, keyed: GDSC by drug_name(UPPER), PRISM by name(lowercase) ----
R=json.loads((A/"a2_prism_results.json").read_text())
gk=R["GDSC2_samecode"]["pair"]["perdrug_keyed"]   # {DRUG_NAME_UPPER: r}
pk=R["PRISM"]["pair"]["perdrug_keyed"]            # {name: r}
print(f"keyed: GDSC2 {len(gk)} drugs, PRISM {len(pk)} drugs")

look=pd.read_csv(P/"drug_smiles_lookup.csv")
prism=pd.read_parquet(P/"breast_prism_response_long.parquet")

def first_smiles(s):
    if not isinstance(s,str) or not s.strip(): return None
    return s.split(",")[0].strip()  # PRISM packs replicate SMILES comma-separated

def inchikey14(smi):
    smi=first_smiles(smi)
    if not smi: return None
    m=Chem.MolFromSmiles(smi)
    if m is None: return None
    try: return Chem.MolToInchiKey(m)[:14]
    except Exception: return None

def bidp(b):  # 13-char broad prefix
    return b[:13] if isinstance(b,str) and b.startswith("BRD") else None

# ---- GDSC side: map UPPER drug_name -> broad_id13, ik14 ----
g_look=look[look.source.str.startswith("gdsc")].copy()
g_look["name_u"]=g_look.drug_name.astype(str).str.upper()
g_bid={}; g_ik={}
for _,r in g_look.iterrows():
    nu=r["name_u"]
    if nu in gk:
        b=bidp(r["broad_id"]);  g_bid.setdefault(nu,b) if b else None
        ik=inchikey14(r["smiles_canonical"]); g_ik.setdefault(nu,ik) if ik else None
print(f"GDSC2 keyed with broad_id13: {sum(v is not None for v in g_bid.values())}; with InChIKey14: {sum(v is not None for v in g_ik.values())}")

# ---- PRISM side: map name -> broad_id13, ik14 (from response table + lookup) ----
p_meta=prism.dropna(subset=["name"]).drop_duplicates("name").set_index("name")
p_look=look[look.source=="prism"].copy()
p_look_by_name={str(r.drug_name): r for _,r in p_look.iterrows() if isinstance(r.drug_name,str)}
p_bid={}; p_ik={}
for nm in pk:
    b=None; ik=None
    if nm in p_meta.index:
        b=bidp(p_meta.loc[nm,"broad_id"]); ik=inchikey14(p_meta.loc[nm,"smiles"])
    if (b is None or ik is None) and nm in p_look_by_name:
        rr=p_look_by_name[nm]
        b=b or bidp(rr.broad_id); ik=ik or inchikey14(rr.smiles_canonical)
    if b: p_bid[nm]=b
    if ik: p_ik[nm]=ik
print(f"PRISM keyed with broad_id13: {len(p_bid)}; with InChIKey14: {len(p_ik)}")

# ---- match: build reverse indexes on PRISM side ----
p_by_bid={}; p_by_ik={}
for nm in pk:
    if nm in p_bid: p_by_bid.setdefault(p_bid[nm],[]).append(nm)
    if nm in p_ik:  p_by_ik.setdefault(p_ik[nm],[]).append(nm)

matches={}  # gdsc_name_u -> (prism_name, method)
n_bid=0; n_ik=0
for gnu in gk:
    # broad_id first
    if gnu in g_bid and g_bid[gnu] in p_by_bid:
        matches[gnu]=(p_by_bid[g_bid[gnu]][0],"broad_id"); n_bid+=1; continue
for gnu in gk:  # InChIKey fills the rest
    if gnu in matches: continue
    if gnu in g_ik and g_ik[gnu] in p_by_ik:
        matches[gnu]=(p_by_ik[g_ik[gnu]][0],"inchikey"); n_ik+=1

# also count: of broad_id matches, how many ALSO agree on inchikey (sanity)
agree=0; checked=0
for gnu,(pn,meth) in matches.items():
    if gnu in g_ik and pn in p_ik:
        checked+=1; agree+= (g_ik[gnu]==p_ik[pn])
print(f"\nbroad_id matches: {n_bid}; additional InChIKey matches: {n_ik}; merged unique: {len(matches)}")
print(f"sanity: of matches with InChIKey on both sides ({checked}), {agree} agree on InChIKey14")

# also report the old naive name-match count for reference
naive=set(gk)&set(k.upper() for k in pk)
print(f"(reference) naive UPPER-name overlap: {len(naive)}")

# ---- cross-dataset correlation on merged overlap ----
xv=[gk[gnu] for gnu in matches]; yv=[pk[matches[gnu][0]] for gnu in matches]
xv=np.array(xv); yv=np.array(yv)
r,p=pearsonr(xv,yv)
sr,sp=__import__("scipy.stats",fromlist=["spearmanr"]).spearmanr(xv,yv)
print(f"\n=== cross-dataset per-drug r agreement (merged overlap) ===")
print(f"n={len(matches)}  Pearson r={r:.3f} (p={p:.2e})  Spearman={sr:.3f} (p={sp:.2e})")

# save
out=pd.DataFrame([{"gdsc_name":gnu,"prism_name":matches[gnu][0],"match":matches[gnu][1],
                   "gdsc_r":gk[gnu],"prism_r":pk[matches[gnu][0]]} for gnu in matches])
out=out.sort_values("match").reset_index(drop=True)
out.to_csv(A/"a2_shared_drugs.csv",index=False)
print(f"wrote a2_shared_drugs.csv ({len(out)} rows)")
json.dump({"n_broad_id":n_bid,"n_inchikey_extra":n_ik,"n_merged":len(matches),
           "naive_name_overlap":len(naive),"pearson_r":float(r),"pearson_p":float(p),
           "spearman_r":float(sr),"spearman_p":float(sp)},
          open(A/"a2_overlap_stats.json","w"),indent=2)
print("wrote a2_overlap_stats.json")
