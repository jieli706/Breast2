#!/usr/bin/env bash
# ============================================================
# 04a_download_bulk.sh
# Pulls TCGA-BRCA (via Xena GDC-Hub) + METABRIC (via cBioPortal GitHub datahub)
# bulk RNA + clinical + survival + PAM50 for Step 4 deconvolution.
# Idempotent. md5 ledger. S3 mirror.
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_ROOT="${PROJ_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
DATA="${PROJ_ROOT}/data/raw/bulk"
TCGA="${DATA}/tcga"
MET="${DATA}/metabric"
LOG_DIR="${PROJ_ROOT}/out/logs"
S3_RAW="${CRDRP_S3_URI:-}"
UA="Mozilla/5.0 (X11; Linux x86_64) crDRP-fetch/1.0"

mkdir -p "${TCGA}" "${MET}" "${LOG_DIR}"
LOG="${LOG_DIR}/04a_download_bulk_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${LOG}") 2>&1

echo "============================================================"
echo "Step 4a: download TCGA + METABRIC bulk"
echo "started: $(date)"
echo "============================================================"

have_cmd() { command -v "$1" >/dev/null 2>&1; }

fetch() {
    local url="$1" dest="$2"
    if [[ -s "${dest}" ]]; then
        echo "  [skip] ${dest##*/}  ($(du -h "${dest}" | cut -f1))"
        return 0
    fi
    echo "  [get ] ${url}"
    curl -fSL --connect-timeout 30 --retry 3 --retry-delay 5 -A "${UA}" \
         -o "${dest}.part" "${url}"
    mv "${dest}.part" "${dest}"
    echo "         ok ($(du -h "${dest}" | cut -f1))"
}

s3_mirror() {
    local local_path="$1" s3_subpath="$2"
    if [[ -z "${S3_RAW}" ]]; then echo "  [s3] CRDRP_S3_URI not set, skipping"; return 0; fi
    if ! have_cmd aws; then echo "  [s3] aws CLI missing, skipping"; return 0; fi
    aws s3 cp "${local_path}" "${S3_RAW}/${s3_subpath}" --only-show-errors \
        && echo "  [s3 ] -> ${S3_RAW}/${s3_subpath}" \
        || echo "  [s3 ] upload failed (continuing)"
}

# ---- TCGA-BRCA via Xena GDC-Hub --------------------------
echo
echo "--- TCGA-BRCA (Xena GDC-Hub + Pan-Cancer Atlas Hub) -----"
GDCHUB="https://gdc-hub.s3.us-east-1.amazonaws.com/download"
PANHUB="https://tcga-pancan-atlas-hub.s3.us-east-1.amazonaws.com/download"

fetch "${GDCHUB}/TCGA-BRCA.star_counts.tsv.gz"          "${TCGA}/TCGA-BRCA.star_counts.tsv.gz"
fetch "${GDCHUB}/TCGA-BRCA.clinical.tsv.gz"             "${TCGA}/TCGA-BRCA.clinical.tsv.gz"
fetch "${GDCHUB}/TCGA-BRCA.survival.tsv.gz"             "${TCGA}/TCGA-BRCA.survival.tsv.gz"
fetch "${PANHUB}/TCGASubtype.20170308.tsv.gz"           "${TCGA}/TCGASubtype.20170308.tsv.gz"

s3_mirror "${TCGA}/TCGA-BRCA.star_counts.tsv.gz"        "tcga/TCGA-BRCA.star_counts.tsv.gz"
s3_mirror "${TCGA}/TCGA-BRCA.clinical.tsv.gz"           "tcga/TCGA-BRCA.clinical.tsv.gz"
s3_mirror "${TCGA}/TCGA-BRCA.survival.tsv.gz"           "tcga/TCGA-BRCA.survival.tsv.gz"
s3_mirror "${TCGA}/TCGASubtype.20170308.tsv.gz"         "tcga/TCGASubtype.20170308.tsv.gz"

# ---- METABRIC via cBioPortal datahub (GitHub raw) -------
echo
echo "--- METABRIC (cBioPortal datahub via GitHub raw) --------"
# cBioPortal datahub stores expression+clinical via Git LFS, so we must use
# the media.githubusercontent.com endpoint, not raw.githubusercontent.com
# (the latter returns a 130-byte LFS pointer stub).
GH="https://media.githubusercontent.com/media/cBioPortal/datahub/master/public/brca_metabric"

fetch "${GH}/data_mrna_illumina_microarray.txt"         "${MET}/data_mrna_illumina_microarray.txt"
fetch "${GH}/data_clinical_patient.txt"                 "${MET}/data_clinical_patient.txt"
fetch "${GH}/data_clinical_sample.txt"                  "${MET}/data_clinical_sample.txt"

s3_mirror "${MET}/data_mrna_illumina_microarray.txt"    "metabric/data_mrna_illumina_microarray.txt"
s3_mirror "${MET}/data_clinical_patient.txt"            "metabric/data_clinical_patient.txt"
s3_mirror "${MET}/data_clinical_sample.txt"             "metabric/data_clinical_sample.txt"

# ---- md5 ledger ------------------------------------------
MD5_LEDGER="${LOG_DIR}/04a_md5.txt"
echo
echo "--- writing md5 ledger to ${MD5_LEDGER} ----------------"
(cd "${PROJ_ROOT}" && md5sum data/raw/bulk/tcga/* data/raw/bulk/metabric/* > "${MD5_LEDGER}")
cat "${MD5_LEDGER}"

echo
echo "--- summary --------------------------------------------"
du -sh "${TCGA}" "${MET}"
find "${TCGA}" "${MET}" -type f -printf "  %p (%s bytes)\n" | sort

echo
echo "finished: $(date)"
echo "Log: ${LOG}"
