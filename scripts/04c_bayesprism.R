#!/usr/bin/env Rscript
# ============================================================
# 04c_bayesprism.R
#   Step 4c of crDRP: run BayesPrism (Danko-Lab) on TCGA-BRCA bulk using
#   the Wu 2021 single-cell reference prepared by 04b.
#
#   Two-layer design:
#     cell.type   (7) : epithelial (merged) + CAF + PVL + endothelial
#                       + T_NK + B_plasma + myeloid
#     cell.state  (8) : malignant_epithelial + normal_epithelial
#                       + CAF + PVL + endothelial + T_NK + B_plasma + myeloid
#   `key = "epithelial"` flags the malignant cell type for tumor-specific
#   outlier handling (BayesPrism convention).
#
#   Inputs  (from 04b): data/processed/bayesprism_input/
#     sc_counts.mtx.gz, sc_features.tsv, sc_barcodes.tsv, sc_labels.csv,
#     tcga_counts.tsv.gz, tcga_samples.tsv, tcga_genes.tsv
#   Outputs (this script): data/processed/proportions/
#     tcga_proportions_bayesprism.csv         (sample × 8 cell.state proportions)
#     tcga_proportions_bayesprism_type.csv    (sample × 7 cell.type proportions)
#     tcga_proportions_bayesprism.rds         (full BayesPrism result object)
#
#   Idempotent: skips if .rds already present, unless argument --force given.
#   Logs to out/logs/04c_bayesprism_<ts>.log.
# ============================================================
suppressPackageStartupMessages({
  library(Matrix)
  library(data.table)
})

# ---- CLI ----------------------------------------------------------------
args <- commandArgs(trailingOnly=TRUE)
force_run <- ("--force" %in% args)
n_cores   <- 24
for (i in seq_along(args)) {
  if (args[i] == "--n-cores" && i + 1 <= length(args)) {
    n_cores <- as.integer(args[i + 1])
  }
}

set.seed(7)

PROJ_ROOT <- normalizePath(Sys.getenv("CRDRP_PROJECT_ROOT", unset=file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(trailingOnly=FALSE), value=TRUE)[1])), "..")), mustWork=FALSE)
INP   <- file.path(PROJ_ROOT, "data", "processed", "bayesprism_input")
OUT   <- file.path(PROJ_ROOT, "data", "processed", "proportions")
LOGS  <- file.path(PROJ_ROOT, "out", "logs")
dir.create(OUT,  recursive=TRUE, showWarnings=FALSE)
dir.create(LOGS, recursive=TRUE, showWarnings=FALSE)

ts <- format(Sys.time(), "%Y%m%d_%H%M%S")
log_path <- file.path(LOGS, paste0("04c_bayesprism_", ts, ".log"))
log_con <- file(log_path, open="wt")
sink(log_con, append=TRUE, split=TRUE)
sink(log_con, type="message", append=TRUE)

cat(sprintf("crDRP Step 4c (BayesPrism on TCGA-BRCA); seed=7; n.cores=%d\n", n_cores))
cat(sprintf("started: %s\n", Sys.time()))
cat(sprintf("R env: %s; R ver: %s\n",
            R.home(), R.version.string))

# ---- helper: install missing packages -----------------------------------
# Bioconductor 3.22 (BiocManager default for R 4.5.2) redirects to an archived
# storage bucket that this HPC node cannot reach. Pin to release 3.21 via the
# Tsinghua mirror which works and contains the same scran/SingleCellExperiment.
BIOC_REPOS <- c(
  BioCsoft       = "https://mirrors.tuna.tsinghua.edu.cn/bioconductor/packages/release/bioc",
  BioCann        = "https://mirrors.tuna.tsinghua.edu.cn/bioconductor/packages/release/data/annotation",
  BioCexp        = "https://mirrors.tuna.tsinghua.edu.cn/bioconductor/packages/release/data/experiment",
  BioCworkflows  = "https://mirrors.tuna.tsinghua.edu.cn/bioconductor/packages/release/workflows",
  CRAN           = "https://cloud.r-project.org/"
)

ensure_pkg <- function(pkg, src=c("cran","bioc","github"), repo=NULL) {
  src <- match.arg(src)
  if (requireNamespace(pkg, quietly=TRUE)) return(invisible(TRUE))
  cat(sprintf("  installing %s from %s ...\n", pkg, src))
  if (src == "cran") {
    install.packages(pkg, repos="https://cloud.r-project.org/")
  } else if (src == "bioc") {
    # Use Tsinghua mirror via direct install.packages — bypasses BiocManager's
    # version resolution (which routes through the firewalled archive URL).
    install.packages(pkg, repos=BIOC_REPOS, type="source")
  } else if (src == "github") {
    if (!requireNamespace("remotes", quietly=TRUE))
      install.packages("remotes", repos="https://cloud.r-project.org/")
    remotes::install_github(repo, upgrade="never")
  }
  if (!requireNamespace(pkg, quietly=TRUE))
    stop(sprintf("failed to install %s", pkg))
}

cat("\n--- ensuring packages -----------------------\n")
ensure_pkg("snowfall",     "cran")
ensure_pkg("NMF",          "cran")
ensure_pkg("scran",        "bioc")     # BayesPrism dep
ensure_pkg("BayesPrism",   "github", repo="Danko-Lab/BayesPrism/BayesPrism")

suppressPackageStartupMessages({
  library(BayesPrism)
})
cat(sprintf("  BayesPrism: %s\n",   as.character(packageVersion("BayesPrism"))))
cat(sprintf("  snowfall:   %s\n",   as.character(packageVersion("snowfall"))))
cat(sprintf("  NMF:        %s\n",   as.character(packageVersion("NMF"))))

# ---- idempotency check --------------------------------------------------
state_csv <- file.path(OUT, "tcga_proportions_bayesprism.csv")
type_csv  <- file.path(OUT, "tcga_proportions_bayesprism_type.csv")
rds_path  <- file.path(OUT, "tcga_proportions_bayesprism.rds")
if (!force_run && file.exists(state_csv) && file.exists(type_csv) && file.exists(rds_path)) {
  cat("  outputs already exist; --force to rebuild. Exiting.\n")
  sink(type="message"); sink(); close(log_con); quit(save="no")
}

# ---- load sc reference --------------------------------------------------
cat("\n--- loading sc reference --------------------\n")
t0 <- Sys.time()
sc_counts_path <- file.path(INP, "sc_counts.mtx.gz")
cat(sprintf("  decompressing + reading %s ...\n", sc_counts_path))
# Matrix::readMM does not accept gzip directly; pipe through gzcat-equivalent
con <- gzfile(sc_counts_path, "rb")
on.exit(close(con), add=TRUE)
sc.dat <- Matrix::readMM(con)
close(con); on.exit()
cat(sprintf("  sc.dat shape: %d cells × %d genes (sparse %s)\n",
            nrow(sc.dat), ncol(sc.dat), class(sc.dat)[1]))

sc.genes    <- readLines(file.path(INP, "sc_features.tsv"))
sc.barcodes <- readLines(file.path(INP, "sc_barcodes.tsv"))
stopifnot(length(sc.genes) == ncol(sc.dat),
          length(sc.barcodes) == nrow(sc.dat))
colnames(sc.dat) <- sc.genes
rownames(sc.dat) <- sc.barcodes

labels <- fread(file.path(INP, "sc_labels.csv"))
setkey(labels, cell_id)
labels <- labels[rownames(sc.dat)]
stopifnot(all(labels$cell_id == rownames(sc.dat)))
cell.type.labels  <- as.character(labels$`cell.type`)
cell.state.labels <- as.character(labels$`cell.state`)
cat(sprintf("  cell.type levels: %s\n",
            paste(sort(unique(cell.type.labels)), collapse=", ")))
cat(sprintf("  cell.state levels: %s\n",
            paste(sort(unique(cell.state.labels)), collapse=", ")))

# ---- load TCGA bulk -----------------------------------------------------
cat("\n--- loading TCGA bulk -----------------------\n")
bulk_path <- file.path(INP, "tcga_counts.tsv.gz")
bulk_dt <- fread(bulk_path, sep="\t", header=TRUE)
bulk_genes <- bulk_dt[[1]]
bulk_dt[[1]] <- NULL
bk.dat <- as.matrix(bulk_dt)            # gene × sample
rownames(bk.dat) <- bulk_genes
# BayesPrism wants sample × gene
bk.dat <- t(bk.dat)
cat(sprintf("  bk.dat shape: %d samples × %d genes\n",
            nrow(bk.dat), ncol(bk.dat)))
cat(sprintf("  loaded in %.1fs\n", as.numeric(Sys.time() - t0, units="secs")))

# ---- align genes (intersection enforced in 04b, double-check) ----------
common <- intersect(colnames(sc.dat), colnames(bk.dat))
cat(sprintf("\nshared genes (sc ∩ bulk): %d\n", length(common)))
sc.dat <- sc.dat[, common, drop=FALSE]
bk.dat <- bk.dat[, common, drop=FALSE]

# BayesPrism's cleanup.genes operates on a DENSE matrix and takes minutes
# for 16k cells × 20k genes. We use moderate filtering.
cat("\n--- BayesPrism: cleanup.genes ---------------\n")
cat("  (drops chrM / ribosomal / chrX / chrY / MALAT1; species='hs')\n")
sc.dat.dense <- as.matrix(sc.dat)  # cleanup.genes wants dense
sc.dat.filt <- cleanup.genes(
  input        = sc.dat.dense,
  input.type   = "count.matrix",
  species      = "hs",
  gene.group   = c("Rb", "Mrp", "other_Rb", "chrM", "MALAT1", "chrX", "chrY"),
  exp.cells    = 5
)
cat(sprintf("  after cleanup.genes: %d cells × %d genes\n",
            nrow(sc.dat.filt), ncol(sc.dat.filt)))
# Align bulk to the same gene set
bk.dat.filt <- bk.dat[, intersect(colnames(sc.dat.filt), colnames(bk.dat)), drop=FALSE]
sc.dat.filt <- sc.dat.filt[, colnames(bk.dat.filt), drop=FALSE]
cat(sprintf("  final shared genes: %d\n", ncol(bk.dat.filt)))

# ---- new.prism ---------------------------------------------------------
cat("\n--- new.prism (build object) ----------------\n")
t1 <- Sys.time()
myPrism <- new.prism(
  reference         = sc.dat.filt,
  mixture           = bk.dat.filt,
  input.type        = "count.matrix",
  cell.type.labels  = cell.type.labels,
  cell.state.labels = cell.state.labels,
  key               = "epithelial",
  outlier.cut       = 0.01,
  outlier.fraction  = 0.1
)
cat(sprintf("  new.prism done in %.1fs\n", as.numeric(Sys.time() - t1, units="secs")))

# ---- run.prism ---------------------------------------------------------
cat(sprintf("\n--- run.prism (n.cores=%d) ----------------\n", n_cores))
t2 <- Sys.time()
bp.res <- run.prism(prism = myPrism, n.cores = n_cores)
cat(sprintf("  run.prism done in %.1f min\n",
            as.numeric(Sys.time() - t2, units="mins")))

# ---- extract proportions ----------------------------------------------
cat("\n--- extracting proportions -----------------\n")
theta.state <- get.fraction(bp = bp.res, which.theta = "final",
                            state.or.type = "state")
theta.type  <- get.fraction(bp = bp.res, which.theta = "final",
                            state.or.type = "type")
cat(sprintf("  theta.state (state-level): %d samples × %d states\n",
            nrow(theta.state), ncol(theta.state)))
cat(sprintf("  theta.type  (type-level) : %d samples × %d types\n",
            nrow(theta.type), ncol(theta.type)))
cat("  theta.state per-state mean proportion:\n")
print(round(colMeans(theta.state), 4))
cat("  theta.type  per-type mean proportion:\n")
print(round(colMeans(theta.type), 4))

# ---- save --------------------------------------------------------------
write.csv(data.frame(sample = rownames(theta.state), theta.state, check.names = FALSE),
          state_csv, row.names = FALSE)
write.csv(data.frame(sample = rownames(theta.type),  theta.type,  check.names = FALSE),
          type_csv, row.names = FALSE)
saveRDS(bp.res, rds_path)
cat(sprintf("  wrote %s\n", state_csv))
cat(sprintf("  wrote %s\n", type_csv))
cat(sprintf("  wrote %s\n", rds_path))

# ---- S3 mirror ---------------------------------------------------------
mirror_s3 <- function(p) {
  base <- Sys.getenv("CRDRP_S3_URI", unset="")
  if (!nzchar(base) || Sys.which("aws") == "") return(invisible(FALSE))
  rel <- sub(paste0(PROJ_ROOT, "/"), "", p, fixed=TRUE)
  s3 <- paste0(sub("/$", "", base), "/", gsub("\\\\", "/", rel))
  status <- system2("aws", c("s3", "cp", p, s3, "--only-show-errors"))
  if (status == 0) cat(sprintf("  ↑ %s\n", s3))
  else cat(sprintf("  [s3] upload failed for %s\n", p))
}
mirror_s3(state_csv); mirror_s3(type_csv); mirror_s3(rds_path)

cat(sprintf("\nfinished: %s\n", Sys.time()))
sink(type="message")
sink()
close(log_con)
