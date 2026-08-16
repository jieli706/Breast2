#!/usr/bin/env Rscript
# ============================================================
# 06b_deconvolve_celllines.R
#   Step 6.5a: BayesPrism deconvolution of cell-line bulk expression,
#   using the same Wu sc reference as TCGA (04c). Cell lines are pure tumor,
#   so this is a sanity-anchored run (expect malignant_epithelial dominant).
#
#   Mixture input: un-logged TPM (2^x - 1) from breast/pancancer_expression.
#   BayesPrism renormalizes the mixture to fractional abundance internally, so
#   TPM is acceptable for proportion estimation (reference must be counts; it is).
#
#   Usage: Rscript 06b_deconvolve_celllines.R --cohort breast   [--n-cores 24] [--with-Z]
#          Rscript 06b_deconvolve_celllines.R --cohort pancancer [--n-cores 48]
#
#   Outputs (data/processed/proportions/):
#     cellline_<cohort>_proportions_8state.csv   (sample × 8 state composite)
#     cellline_<cohort>_proportions_7type.csv    (sample × 7 type)
#     cellline_<cohort>_bayesprism.rds           (full result)
#   With --with-Z (breast only; per-sample per-compartment expression Z.tilde):
#     cellline_<cohort>_Z_<compartment>.tsv.gz   (sample × gene, 8 files)
# ============================================================
suppressPackageStartupMessages({ library(Matrix); library(data.table); library(BayesPrism) })

args <- commandArgs(trailingOnly=TRUE)
getarg <- function(flag, default=NULL) {
  i <- match(flag, args); if (!is.na(i) && i < length(args)) return(args[i+1]); default
}
cohort  <- getarg("--cohort", "breast")
n_cores <- as.integer(getarg("--n-cores", "24"))
with_Z  <- "--with-Z" %in% args
set.seed(7)

PROJ <- normalizePath(Sys.getenv("CRDRP_PROJECT_ROOT", unset=file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(trailingOnly=FALSE), value=TRUE)[1])), "..")), mustWork=FALSE)
INP  <- file.path(PROJ, "data/processed/bayesprism_input")
OUT  <- file.path(PROJ, "data/processed/proportions")
LOGS <- file.path(PROJ, "out/logs")
dir.create(OUT, recursive=TRUE, showWarnings=FALSE)

logp <- file.path(LOGS, sprintf("06b_deconv_cellline_%s_%s.log", cohort,
                                format(Sys.time(), "%Y%m%d_%H%M%S")))
con <- file(logp, open="wt"); sink(con, split=TRUE); sink(con, type="message")
cat(sprintf("Step 6.5a cell-line deconv; cohort=%s; n.cores=%d; with_Z=%s\n",
            cohort, n_cores, with_Z)); cat(sprintf("started: %s\n", Sys.time()))

mirror_s3 <- function(p) {
  base <- Sys.getenv("CRDRP_S3_URI", unset="")
  if (!nzchar(base) || Sys.which("aws") == "") return(invisible(FALSE))
  rel <- sub(paste0(PROJ,"/"),"",p,fixed=TRUE)
  target <- paste0(sub("/$", "", base), "/", gsub("\\\\", "/", rel))
  if (system2("aws",c("s3","cp",p,target,
              "--only-show-errors"))==0) cat(sprintf("  ↑ %s\n", rel))
}

# ---- sc reference (same as 04c) -----------------------------
cat("\n--- sc reference ---\n")
cn <- gzfile(file.path(INP,"sc_counts.mtx.gz"),"rb"); sc <- Matrix::readMM(cn); close(cn)
colnames(sc) <- readLines(file.path(INP,"sc_features.tsv"))
rownames(sc) <- readLines(file.path(INP,"sc_barcodes.tsv"))
lab <- fread(file.path(INP,"sc_labels.csv")); setkey(lab,cell_id); lab <- lab[rownames(sc)]
ct <- as.character(lab$`cell.type`); cs <- as.character(lab$`cell.state`)
cat(sprintf("  sc: %d cells × %d genes\n", nrow(sc), ncol(sc)))

# ---- mixture ------------------------------------------------
cat(sprintf("\n--- mixture: %s cell lines ---\n", cohort))
bt <- fread(file.path(INP, sprintf("cellline_%s_bulk.tsv.gz", cohort)))
genes <- bt[[1]]; bt[[1]] <- NULL
bk <- t(as.matrix(bt)); colnames(bk) <- genes   # sample × gene
cat(sprintf("  mixture: %d samples × %d genes\n", nrow(bk), ncol(bk)))

# ---- cleanup + prism ----------------------------------------
sc.f <- cleanup.genes(input=as.matrix(sc), input.type="count.matrix", species="hs",
                      gene.group=c("Rb","Mrp","other_Rb","chrM","MALAT1","chrX","chrY"),
                      exp.cells=5)
common <- intersect(colnames(sc.f), colnames(bk))
cat(sprintf("  shared genes: %d\n", length(common)))
sc.f <- sc.f[, common]; bk <- bk[, common, drop=FALSE]

myPrism <- new.prism(reference=sc.f, mixture=bk, input.type="count.matrix",
                     cell.type.labels=ct, cell.state.labels=cs,
                     key="epithelial", outlier.cut=0.01, outlier.fraction=0.1)
cat(sprintf("\n--- run.prism (n.cores=%d) ---\n", n_cores))
t0 <- Sys.time()
bp <- run.prism(prism=myPrism, n.cores=n_cores)
cat(sprintf("  run.prism done in %.1f min\n", as.numeric(Sys.time()-t0, units="mins")))

# ---- proportions: 8-state composite (same logic as 04c_post_extract) ----
th.s <- get.fraction(bp=bp, which.theta="first", state.or.type="state")
th.t <- get.fraction(bp=bp, which.theta="final", state.or.type="type")
epi <- th.t[,"epithelial"]
mr  <- th.s[,"malignant_epithelial"]; nr <- th.s[,"normal_epithelial"]
den <- mr+nr; mal_ratio <- ifelse(den>0, mr/den, 0.5)
comp <- th.t[, c("endothelial","CAF","PVL","B_plasma","T_NK","myeloid"), drop=FALSE]
comp <- cbind(malignant_epithelial=epi*mal_ratio, normal_epithelial=epi*(1-mal_ratio), comp)
cat("\n8-state per-compartment mean:\n"); print(round(colMeans(comp),4))
cat(sprintf("\nmalignant_epithelial distribution (n=%d):\n", nrow(comp)))
print(round(quantile(comp[,"malignant_epithelial"], c(0,.1,.25,.5,.75,.9,1)),3))
cat(sprintf("  fraction with malignant_epithelial > 0.7: %.1f%%\n",
            100*mean(comp[,"malignant_epithelial"] > 0.7)))

s8 <- file.path(OUT, sprintf("cellline_%s_proportions_8state.csv", cohort))
s7 <- file.path(OUT, sprintf("cellline_%s_proportions_7type.csv", cohort))
write.csv(data.frame(sample=rownames(comp), comp, check.names=FALSE), s8, row.names=FALSE)
write.csv(data.frame(sample=rownames(th.t), th.t, check.names=FALSE), s7, row.names=FALSE)
saveRDS(bp, file.path(OUT, sprintf("cellline_%s_bayesprism.rds", cohort)))
cat(sprintf("  wrote %s, %s\n", basename(s8), basename(s7)))
mirror_s3(s8); mirror_s3(s7)

# ---- optional per-sample per-compartment expression Z.tilde ----
if (with_Z) {
  cat("\n--- extracting per-sample compartment expression Z (get.exp) ---\n")
  states <- c("malignant_epithelial","normal_epithelial","CAF","PVL",
              "endothelial","T_NK","B_plasma","myeloid")
  for (st in states) {
    Z <- tryCatch(get.exp(bp=bp, state.or.type="state", cell.name=st),
                  error=function(e){cat(sprintf("  [warn] get.exp(%s): %s\n",st,conditionMessage(e)));NULL})
    if (is.null(Z)) next
    zp <- file.path(OUT, sprintf("cellline_%s_Z_%s.tsv.gz", cohort, st))
    fwrite(data.table(sample=rownames(Z), as.data.frame(Z)), zp, sep="\t")
    cat(sprintf("  Z[%s]: %d × %d → %s\n", st, nrow(Z), ncol(Z), basename(zp)))
    mirror_s3(zp)
  }
}

cat(sprintf("\nfinished: %s\n", Sys.time()))
sink(type="message"); sink(); close(con)
