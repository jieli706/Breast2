#!/usr/bin/env Rscript
# Track A1 step 2: run BayesPrism (gold standard) on the 300 Step-8 pseudo-bulks.
# Reference downsampled to <=2000 cells/compartment (seed 7), matching the paper's deconvolution protocol.
suppressPackageStartupMessages({library(Matrix); library(BayesPrism); library(data.table)})
set.seed(7)
PROJ <- normalizePath(Sys.getenv("CRDRP_PROJECT_ROOT", unset=file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(trailingOnly=FALSE), value=TRUE)[1])), "..")), mustWork=FALSE)
PROC <- file.path(PROJ, "data", "processed")
BP <- file.path(PROC, "bayesprism_input"); A1 <- file.path(PROC, "trackA")
args <- commandArgs(trailingOnly=TRUE); NCORE <- if(length(args)>=1) as.integer(args[1]) else 16L
log <- function(...) cat(sprintf("[%s] ", format(Sys.time(),"%H:%M:%S")), ..., "\n")

log("loading single-cell reference ...")
sc <- readMM(file.path(BP,"sc_counts.mtx.gz"))
feat <- fread(file.path(BP,"sc_features.tsv"),header=FALSE)$V1
bar  <- fread(file.path(BP,"sc_barcodes.tsv"),header=FALSE)$V1
lab  <- fread(file.path(BP,"sc_labels.csv"))
colnames(sc) <- feat; rownames(sc) <- bar
# align labels to sc row order; use the 8-state cell.state labels (malignant/normal epithelial split)
setkey(lab, cell_id); lab <- lab[rownames(sc)]
stopifnot(all(lab$cell_id == rownames(sc)))
ct <- as.character(lab$`cell.state`)
log("sc:", nrow(sc),"cells x",ncol(sc),"genes; compartments:", paste(sort(unique(ct)),collapse=","))
# reference is already downsampled to ~2000 cells/state (16k total) by the prep step; use as-is

log("loading 300 pseudo-bulk mixtures ...")
m <- fread(file.path(A1,"a1_mixture.tsv.gz")); g <- m[[1]]; m[[1]] <- NULL
mix <- t(as.matrix(m)); colnames(mix) <- g   # samples x genes
log("mixture:", nrow(mix),"samples x",ncol(mix),"genes")

common <- intersect(colnames(sc), colnames(mix)); log("common genes:", length(common))
sc2 <- as.matrix(sc[,common,drop=FALSE]); mix2 <- mix[,common,drop=FALSE]

log("building prism ...")
pr <- new.prism(reference=sc2, mixture=mix2, input.type="count.matrix",
                cell.type.labels=ct, cell.state.labels=ct,
                key="malignant_epithelial", outlier.cut=0.01, outlier.fraction=0.1)
log("running BayesPrism on", NCORE, "cores ...")
bp <- run.prism(pr, n.cores=NCORE)
theta <- get.fraction(bp=bp, which.theta="final", state.or.type="type")
write.csv(as.data.frame(theta), file.path(A1,"a1_bayesprism_theta.csv"))
log("wrote a1_bayesprism_theta.csv  (", nrow(theta), "x", ncol(theta), ")")
log("BayesPrism A1 done.")
