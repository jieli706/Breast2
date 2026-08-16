#!/usr/bin/env Rscript
# ============================================================
# 04e_metabric_music.R
#   Task B: deconvolve METABRIC microarray (Illumina HT-12) using MuSiC,
#   replacing the degenerate NNLS baseline from 04d.
#
#   MuSiC handles cross-platform (sc → microarray) by using cell-type-specific
#   gene expression with weighted regression on consistent-expression genes.
#
#   Inputs:
#     data/processed/bayesprism_input/sc_counts.mtx.gz (cells × genes)
#     data/processed/bayesprism_input/sc_features.tsv
#     data/processed/bayesprism_input/sc_barcodes.tsv
#     data/processed/bayesprism_input/sc_labels.csv (cell_id, cell.type, cell.state, sample_id)
#     data/raw/bulk/metabric/data_mrna_illumina_microarray.txt
#   Outputs:
#     data/processed/proportions/metabric_proportions.parquet (7-type + clinical)
#     data/processed/proportions/metabric_proportions_nnls_deprecated.parquet (rename existing)
#     data/processed/proportions/metabric_proportions_music_type.csv (raw 7-type from MuSiC)
#     out/figures/fig_s3d_metabric_music.{pdf,png}
# ============================================================
suppressPackageStartupMessages({
  library(Matrix)
  library(data.table)
  library(MuSiC)
  library(SingleCellExperiment)
  library(Biobase)
})

set.seed(7)
PROJ_ROOT <- normalizePath(Sys.getenv("CRDRP_PROJECT_ROOT", unset=file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(trailingOnly=FALSE), value=TRUE)[1])), "..")), mustWork=FALSE)
INP   <- file.path(PROJ_ROOT, "data", "processed", "bayesprism_input")
RAW_M <- file.path(PROJ_ROOT, "data", "raw", "bulk", "metabric",
                   "data_mrna_illumina_microarray.txt")
OUT   <- file.path(PROJ_ROOT, "data", "processed", "proportions")
LOGS  <- file.path(PROJ_ROOT, "out", "logs")
dir.create(LOGS, recursive=TRUE, showWarnings=FALSE)

log_path <- file.path(LOGS,
  paste0("04e_metabric_music_", format(Sys.time(), "%Y%m%d_%H%M%S"), ".log"))
log_con <- file(log_path, open="wt")
sink(log_con, append=TRUE, split=TRUE)
sink(log_con, type="message", append=TRUE)
cat(sprintf("crDRP Step 4e (MuSiC on METABRIC); seed=7\n"))
cat(sprintf("started: %s\n", Sys.time()))

# ---- helper: mirror to S3 ------------------------------------
mirror_s3 <- function(p) {
  base <- Sys.getenv("CRDRP_S3_URI", unset="")
  if (!nzchar(base) || Sys.which("aws") == "") return(invisible(FALSE))
  rel <- sub(paste0(PROJ_ROOT, "/"), "", p, fixed=TRUE)
  s3 <- paste0(sub("/$", "", base), "/", gsub("\\\\", "/", rel))
  status <- system2("aws", c("s3", "cp", p, s3, "--only-show-errors"))
  if (status == 0) cat(sprintf("  ↑ %s\n", s3))
}

# ---- load sc reference (same as 04c) -------------------------
cat("\n--- loading sc reference -------------------\n")
sc_counts_path <- file.path(INP, "sc_counts.mtx.gz")
con <- gzfile(sc_counts_path, "rb"); on.exit(close(con), add=TRUE)
sc.dat <- Matrix::readMM(con); close(con); on.exit()
sc.genes    <- readLines(file.path(INP, "sc_features.tsv"))
sc.barcodes <- readLines(file.path(INP, "sc_barcodes.tsv"))
colnames(sc.dat) <- sc.genes; rownames(sc.dat) <- sc.barcodes

labels <- fread(file.path(INP, "sc_labels.csv"))
setkey(labels, cell_id); labels <- labels[rownames(sc.dat)]
cat(sprintf("  sc.dat: %d cells × %d genes\n", nrow(sc.dat), ncol(sc.dat)))
cat(sprintf("  cell.type levels: %s\n",
            paste(sort(unique(labels$`cell.type`)), collapse=", ")))

# Build SingleCellExperiment with counts in 'counts' assay (gene × cell)
sc.dat.t <- t(sc.dat)  # gene × cell
sce <- SingleCellExperiment(
  assays = list(counts = as(sc.dat.t, "CsparseMatrix")),
  colData = DataFrame(
    cell_id   = labels$cell_id,
    cell_type = labels$`cell.type`,
    cell_state = labels$`cell.state`,
    sample_id = labels$sample_id
  )
)
cat(sprintf("  built SCE: %d × %d\n", nrow(sce), ncol(sce)))

# ---- load METABRIC microarray --------------------------------
cat("\n--- loading METABRIC microarray ------------\n")
met <- fread(RAW_M, sep="\t", header=TRUE)
met_genes <- met$Hugo_Symbol
met[, c("Hugo_Symbol", "Entrez_Gene_Id") := NULL]
met.mat <- as.matrix(met)
rownames(met.mat) <- met_genes
# Dedup gene rows by mean
if (anyDuplicated(rownames(met.mat))) {
  met.mat <- as.matrix(aggregate(met.mat,
                       by=list(g = rownames(met.mat)),
                       FUN = function(x) mean(x, na.rm=TRUE))[ , -1, drop=FALSE])
  # rownames lost from aggregate — re-set
  rn <- aggregate(met[[1]], by=list(g=met_genes), FUN=length)$g
  rownames(met.mat) <- rn
}
# Median-impute residual NaN
nan_pre <- sum(is.na(met.mat))
if (nan_pre > 0) {
  cat(sprintf("  imputing %d NA values (per-gene median) ...\n", nan_pre))
  for (i in seq_len(nrow(met.mat))) {
    v <- met.mat[i, ]
    if (any(is.na(v))) {
      med <- median(v, na.rm=TRUE)
      if (is.na(med)) med <- 0
      v[is.na(v)] <- med
      met.mat[i, ] <- v
    }
  }
}
cat(sprintf("  METABRIC: %d genes × %d samples\n", nrow(met.mat), ncol(met.mat)))
cat(sprintf("  raw value range: [%.2f, %.2f] (log2 microarray intensity)\n",
            min(met.mat, na.rm=TRUE), max(met.mat, na.rm=TRUE)))

# UN-LOG: METABRIC is log2-quantile-normalized Illumina intensity. MuSiC expects
# count-like (linear) values and applies per-sample TPM internally; feeding it
# log values causes massive distortion (MuSiC v1 run produced endothelial=0.76,
# T_NK=0). Un-log with 2^x.
met.mat <- 2^met.mat
cat(sprintf("  un-logged range: [%.1f, %.1f]\n",
            min(met.mat, na.rm=TRUE), max(met.mat, na.rm=TRUE)))

# Intersect with sc genes
common <- intersect(rownames(met.mat), rownames(sce))
cat(sprintf("  shared genes (METABRIC ∩ sc): %d\n", length(common)))
met.mat <- met.mat[common, , drop=FALSE]
sce <- sce[common, ]

# MuSiC operates on raw counts via the SCE 'counts' assay; the bulk should be
# a numeric matrix (any scale — MuSiC normalizes per-sample to TPM-equivalent
# internally). Microarray quantile-normalized log2 values are acceptable inputs;
# MuSiC re-normalizes per sample.
cat("\n--- running music_prop ---------------------\n")
t0 <- Sys.time()
res <- music_prop(
  bulk.mtx     = met.mat,                       # gene × sample
  sc.sce       = sce,
  clusters     = "cell_type",                   # use 7 broad types
  samples      = "sample_id",                   # per-donor weighting
  select.ct    = NULL,
  verbose      = TRUE
)
cat(sprintf("  music_prop done in %.1f min\n",
            as.numeric(Sys.time() - t0, units="mins")))

# Take the weighted estimate (MuSiC's recommended)
theta.type <- res$Est.prop.weighted
cat(sprintf("  theta (weighted): %d samples × %d types\n",
            nrow(theta.type), ncol(theta.type)))
cat("  per-type mean proportion:\n")
print(round(colMeans(theta.type, na.rm=TRUE), 4))

# ---- retain supported seven-type output -----------------------
# METABRIC is retained at the seven broad cell-type resolution returned by
# MuSiC. Its microarray data do not support a sample-specific malignant versus
# normal epithelial split; applying a fixed single-cell ratio would create a
# pseudo-eight-state result that is not identified by the METABRIC data.
final_props <- theta.type
cat("final 7-type per-compartment mean:\n")
print(round(colMeans(final_props, na.rm=TRUE), 4))

# ---- join clinical (PAM50 etc.) ------------------------------
cat("\n--- joining METABRIC clinical -------------\n")
pat <- fread(file.path(PROJ_ROOT, "data", "raw", "bulk", "metabric",
                       "data_clinical_patient.txt"), skip=4)
samp <- fread(file.path(PROJ_ROOT, "data", "raw", "bulk", "metabric",
                        "data_clinical_sample.txt"), skip=4)
clin <- merge(samp, pat, by="PATIENT_ID", all.x=TRUE)
keep <- intersect(c("SAMPLE_ID","PATIENT_ID","ER_STATUS","HER2_STATUS","PR_STATUS",
                    "GRADE","TUMOR_SIZE","TUMOR_STAGE","OS_MONTHS","OS_STATUS",
                    "AGE_AT_DIAGNOSIS","CLAUDIN_SUBTYPE","INTCLUST",
                    "CANCER_TYPE_DETAILED"), colnames(clin))
clin <- clin[, ..keep]
setnames(clin, "SAMPLE_ID", "sample_id")
if ("CLAUDIN_SUBTYPE" %in% colnames(clin))
  setnames(clin, "CLAUDIN_SUBTYPE", "pam50")

out <- data.table(sample_id = rownames(final_props), final_props, check.names = FALSE)
out <- merge(out, clin, by="sample_id", all.x=TRUE)
out[, deconv_method := "MuSiC"]

# PAM50 sanity table (merged epithelial fraction)
cat("\n--- epithelial fraction median by PAM50 (MuSiC) ---\n")
if ("pam50" %in% colnames(out)) {
  by_pam <- out[!is.na(pam50),
                .(median_epithelial = median(epithelial),
                  mean_epithelial   = mean(epithelial),
                  n          = .N), by = pam50]
  setorder(by_pam, -median_epithelial)
  print(by_pam)
}

# ---- save -----------------------------------------------------
existing <- file.path(OUT, "metabric_proportions.parquet")
if (file.exists(existing)) {
  legacy <- file.path(OUT, "metabric_proportions_nnls_deprecated.parquet")
  cat(sprintf("\narchiving prior NNLS output: %s\n", legacy))
  file.rename(existing, legacy); mirror_s3(legacy)
}
# Write via arrow (likely missing) → fallback to feather → CSV
new_parquet <- file.path(OUT, "metabric_proportions.parquet")
if (requireNamespace("arrow", quietly=TRUE)) {
  arrow::write_parquet(out, new_parquet)
} else {
  cat("  arrow not installed; writing CSV alongside\n")
  fwrite(out, sub("\\.parquet$", ".csv", new_parquet))
  saveRDS(out, sub("\\.parquet$", ".rds", new_parquet))
  new_parquet <- sub("\\.parquet$", ".csv", new_parquet)
}
cat(sprintf("  wrote %s\n", new_parquet))
mirror_s3(new_parquet)

raw_csv <- file.path(OUT, "metabric_proportions_music_type.csv")
write.csv(data.frame(sample = rownames(theta.type), theta.type, check.names = FALSE),
          raw_csv, row.names = FALSE)
mirror_s3(raw_csv)

cat(sprintf("\nfinished: %s\n", Sys.time()))
sink(type="message"); sink(); close(log_con)
