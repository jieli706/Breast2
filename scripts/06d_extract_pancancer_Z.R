#!/usr/bin/env Rscript
# 06d_extract_pancancer_Z.R
#   Extract per-compartment expression Z̃ for the 1719 pan-cancer cell lines
#   from the ALREADY-SAVED BayesPrism rds (no Gibbs re-run; get.exp only).
#   Writes 8 × (1719 × gene) tsv.gz, same format as the breast Z files.
suppressPackageStartupMessages(library(BayesPrism))
suppressPackageStartupMessages(library(data.table))
PROJ <- normalizePath(Sys.getenv("CRDRP_PROJECT_ROOT", unset=file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(trailingOnly=FALSE), value=TRUE)[1])), "..")), mustWork=FALSE)
OUT  <- file.path(PROJ, "data/processed/proportions")
rds  <- file.path(OUT, "cellline_pancancer_bayesprism.rds")
cat(sprintf("loading %s ...\n", basename(rds)))
bp <- readRDS(rds)
states <- c("malignant_epithelial","normal_epithelial","CAF","PVL",
            "endothelial","T_NK","B_plasma","myeloid")
for (st in states) {
  Z <- get.exp(bp=bp, state.or.type="state", cell.name=st)
  zp <- file.path(OUT, sprintf("cellline_pancancer_Z_%s.tsv.gz", st))
  fwrite(data.table(sample=rownames(Z), as.data.frame(Z)), zp, sep="\t")
  cat(sprintf("  Z[%s]: %d × %d → %s\n", st, nrow(Z), ncol(Z), basename(zp)))
}
cat("done.\n")
