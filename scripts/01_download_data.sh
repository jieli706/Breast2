#!/usr/bin/env bash
# ============================================================
# 01_download_data.sh
# Pulls public cell-line pharmacogenomic data for crDRP Stage 1:
#   - GDSC2 drug response (IC50 / AUC) + dose-response long table
#   - DepMap / CCLE expression, mutations, sample annotation
#   - PRISM Repurposing Secondary Screen (dose-response + treatment info)
#
# Strategy: every file is pulled via DepMap's portal manifest
# (https://depmap.org/portal/api/download/files), which returns
# signed Google Cloud Storage URLs. This avoids:
#   - cog.sanger.ac.uk:443 outbound block from this HPC node
#   - figshare WAF JS challenge that breaks plain curl
# Signed URLs are short-lived, so the manifest is re-fetched on every run.
# Idempotent: skips files that already exist with non-zero size.
# ============================================================
set -euo pipefail

# ---- paths ------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_ROOT="${PROJ_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
DATA_ROOT="${PROJ_ROOT}/data/raw"
LOG_DIR="${PROJ_ROOT}/out/logs"
S3_RAW="${CRDRP_S3_URI:-}"
UA="Mozilla/5.0 (X11; Linux x86_64) crDRP-fetch/1.0"

mkdir -p "${DATA_ROOT}"/{gdsc2,depmap,prism} "${LOG_DIR}"

LOG="${LOG_DIR}/01_download_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${LOG}") 2>&1

echo "============================================================"
echo "crDRP Step 1: data download"
echo "started: $(date)"
echo "PROJ_ROOT  = ${PROJ_ROOT}"
echo "DATA_ROOT  = ${DATA_ROOT}"
echo "LOG        = ${LOG}"
echo "============================================================"

have_cmd() { command -v "$1" >/dev/null 2>&1; }

# ---- DepMap manifest --------------------------------------
# CSV columns: release,release_date,filename,url,md5_hash
MANIFEST="${LOG_DIR}/_depmap_manifest.csv"
echo
echo "--- Fetching DepMap portal manifest ----"
curl -fsSL --connect-timeout 30 --retry 3 --retry-delay 5 -A "${UA}" \
     "https://depmap.org/portal/api/download/files" -o "${MANIFEST}"
echo "  manifest rows: $(wc -l < "${MANIFEST}")"

# fetch_from_manifest <release> <filename> <local_path> [<expected_md5_or_empty>]
fetch_from_manifest() {
    local release="$1" fname="$2" dest="$3" want_md5="${4:-}"
    if [[ -s "${dest}" ]]; then
        echo "  [skip] ${dest} ($(du -h "${dest}" | cut -f1))"
        return 0
    fi
    local url
    url=$(python3 - "${MANIFEST}" "${release}" "${fname}" <<'PY'
import csv, sys
path, release, fname = sys.argv[1], sys.argv[2], sys.argv[3]
with open(path) as f:
    r = csv.reader(f); next(r)
    for row in r:
        if len(row) < 5: continue
        if row[0] == release and row[2] == fname:
            print(row[3]); sys.exit(0)
sys.exit(1)
PY
)
    if [[ -z "${url}" ]]; then
        echo "  [err ] manifest lookup failed: release='${release}' file='${fname}'"
        return 1
    fi
    echo "  [get ] ${release} :: ${fname}"
    echo "         -> ${dest}"
    curl -fSL --connect-timeout 30 --retry 3 --retry-delay 5 -A "${UA}" \
         -o "${dest}.part" "${url}"
    mv "${dest}.part" "${dest}"
    echo "         ok ($(du -h "${dest}" | cut -f1))"
    if [[ -n "${want_md5}" ]]; then
        echo "${want_md5}  ${dest}" | md5sum -c -
    fi
}

s3_mirror() {
    local local_path="$1" s3_subpath="$2"
    if [[ -z "${S3_RAW}" ]]; then echo "  [s3 ] CRDRP_S3_URI not set, skipping"; return 0; fi
    if ! have_cmd aws; then echo "  [s3 ] aws CLI not found, skipping"; return 0; fi
    aws s3 cp "${local_path}" "${S3_RAW}/${s3_subpath}" --only-show-errors \
        && echo "  [s3 ] -> ${S3_RAW}/${s3_subpath}" \
        || echo "  [s3 ] upload failed (continuing)"
}

# ============================================================
# 1) GDSC2 -- drug sensitivity matrices + long-format dose-response
# ============================================================
# We pull from DepMap's "Harmonized GDSC 25Q2" + "Sanger GDSC1 and GDSC2"
# bundles. The original cog.sanger.ac.uk CDN is firewall-blocked from this
# HPC node (port 443 timeout on every Sanger IP), so we use Broad's mirror.
echo
echo "--- GDSC2 (via DepMap mirror) -------------------------"
GDSC_DIR="${DATA_ROOT}/gdsc2"

fetch_from_manifest "Harmonized GDSC 25Q2" "GDSC2Log2IC50Matrix.csv" \
    "${GDSC_DIR}/GDSC2Log2IC50Matrix.csv" "6894fa298404d40a6f262c280964684b"
fetch_from_manifest "Harmonized GDSC 25Q2" "GDSC2AUCMatrix.csv" \
    "${GDSC_DIR}/GDSC2AUCMatrix.csv"      "dad54f0b49513722e1eb49fce9a91146"
fetch_from_manifest "Harmonized GDSC 25Q2" "GDSC2ResponseCurves.csv" \
    "${GDSC_DIR}/GDSC2ResponseCurves.csv" "b294ef10b2de993b68df0ed27d74280f"
# Long-format with DRUG_NAME, DRUG_ID, COSMIC_ID, ARXSPAN_ID, BROAD_ID — needed for ID joins.
fetch_from_manifest "Sanger GDSC1 and GDSC2" "sanger-dose-response.csv" \
    "${GDSC_DIR}/sanger-dose-response.csv"

s3_mirror "${GDSC_DIR}/GDSC2Log2IC50Matrix.csv"  "gdsc2/GDSC2Log2IC50Matrix.csv"
s3_mirror "${GDSC_DIR}/GDSC2AUCMatrix.csv"       "gdsc2/GDSC2AUCMatrix.csv"
s3_mirror "${GDSC_DIR}/GDSC2ResponseCurves.csv"  "gdsc2/GDSC2ResponseCurves.csv"
s3_mirror "${GDSC_DIR}/sanger-dose-response.csv" "gdsc2/sanger-dose-response.csv"

# ============================================================
# 2) DepMap / CCLE -- expression + mutations + sample info (26Q1)
# ============================================================
echo
echo "--- DepMap / CCLE (26Q1) -------------------------------"
DEPMAP_DIR="${DATA_ROOT}/depmap"
DEPMAP_REL="DepMap Public 26Q1"

# Sample annotation (lineage, primary disease) — required for breast filter
fetch_from_manifest "${DEPMAP_REL}" "Model.csv" \
    "${DEPMAP_DIR}/Model.csv" "a15d75dffcc5219111ca39598948df9a"

# Expression — log2(TPM+1), cell line × protein-coding gene.
# (Renamed in 26Q1 from OmicsExpressionProteinCodingGenesTPMLogp1.csv;
#  we keep the legacy local name so downstream scripts don't need edits.)
fetch_from_manifest "${DEPMAP_REL}" "OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv" \
    "${DEPMAP_DIR}/OmicsExpressionProteinCodingGenesTPMLogp1.csv"

# Mutations — long-format somatic variants
fetch_from_manifest "${DEPMAP_REL}" "OmicsSomaticMutations.csv" \
    "${DEPMAP_DIR}/OmicsSomaticMutations.csv" "d5b0b87ba8852c50da54ba1442b7518f"

s3_mirror "${DEPMAP_DIR}/Model.csv"                                     "depmap/Model.csv"
s3_mirror "${DEPMAP_DIR}/OmicsExpressionProteinCodingGenesTPMLogp1.csv" "depmap/OmicsExpressionProteinCodingGenesTPMLogp1.csv"
s3_mirror "${DEPMAP_DIR}/OmicsSomaticMutations.csv"                     "depmap/OmicsSomaticMutations.csv"

# ============================================================
# 3) PRISM Repurposing Secondary Screen (19Q4)
# ============================================================
echo
echo "--- PRISM Repurposing Secondary Screen (19Q4) ----------"
PRISM_DIR="${DATA_ROOT}/prism"
PRISM_REL="PRISM Repurposing 19Q4"

fetch_from_manifest "${PRISM_REL}" "secondary-screen-dose-response-curve-parameters.csv" \
    "${PRISM_DIR}/secondary-screen-dose-response-curve-parameters.csv"
fetch_from_manifest "${PRISM_REL}" "secondary-screen-replicate-treatment-info.csv" \
    "${PRISM_DIR}/secondary-screen-replicate-treatment-info.csv"
fetch_from_manifest "${PRISM_REL}" "secondary-screen-cell-line-info.csv" \
    "${PRISM_DIR}/secondary-screen-cell-line-info.csv"

s3_mirror "${PRISM_DIR}/secondary-screen-dose-response-curve-parameters.csv" \
          "prism/secondary-screen-dose-response-curve-parameters.csv"
s3_mirror "${PRISM_DIR}/secondary-screen-replicate-treatment-info.csv" \
          "prism/secondary-screen-replicate-treatment-info.csv"
s3_mirror "${PRISM_DIR}/secondary-screen-cell-line-info.csv" \
          "prism/secondary-screen-cell-line-info.csv"

# ============================================================
# 4) Summary
# ============================================================
echo
echo "============================================================"
echo "Download summary:"
echo "============================================================"
du -sh "${DATA_ROOT}"/*/ 2>/dev/null || true
echo
echo "Files:"
find "${DATA_ROOT}" -type f -printf "  %p (%s bytes)\n" | sort

echo
echo "finished: $(date)"
echo "Log saved at: ${LOG}"
echo "============================================================"
