#!/usr/bin/env Rscript
# Post-extract the 8-state composite proportions from the saved BayesPrism rds.
# Rationale: BayesPrism's `theta.final` only retains cell.type granularity
# after the second Gibbs pass (collapses cell.states within each type). To
# get malignant_epithelial vs normal_epithelial split, we use the first-pass
# theta (state-level) to extract the within-epithelial ratio and multiply by
# the second-pass epithelial proportion.
suppressPackageStartupMessages({
  library(BayesPrism)
})

PROJ_ROOT <- normalizePath(Sys.getenv("CRDRP_PROJECT_ROOT", unset=file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(trailingOnly=FALSE), value=TRUE)[1])), "..")), mustWork=FALSE)
OUT <- file.path(PROJ_ROOT, "data", "processed", "proportions")
rds_path  <- file.path(OUT, "tcga_proportions_bayesprism.rds")
type_csv  <- file.path(OUT, "tcga_proportions_bayesprism_type.csv")
state_csv <- file.path(OUT, "tcga_proportions_bayesprism.csv")

cat("loading", rds_path, "...\n")
bp.res <- readRDS(rds_path)

theta.first.state <- get.fraction(bp = bp.res, which.theta = "first",
                                  state.or.type = "state")
theta.final.type  <- get.fraction(bp = bp.res, which.theta = "final",
                                  state.or.type = "type")

cat(sprintf("theta.first.state: %d × %d ; cols: %s\n",
            nrow(theta.first.state), ncol(theta.first.state),
            paste(colnames(theta.first.state), collapse=", ")))
cat(sprintf("theta.final.type : %d × %d ; cols: %s\n",
            nrow(theta.final.type),  ncol(theta.final.type),
            paste(colnames(theta.final.type),  collapse=", ")))

# Build 8-state composite:
#   non-epithelial states: take from theta.final.type
#   malignant / normal epithelial: rescaled to sum to theta.final.type[,"epithelial"]
#   using their ratio in theta.first.state
stopifnot(identical(rownames(theta.first.state), rownames(theta.final.type)))

epi_final <- theta.final.type[, "epithelial"]
mal_first <- theta.first.state[, "malignant_epithelial"]
nor_first <- theta.first.state[, "normal_epithelial"]
denom <- mal_first + nor_first
# avoid divide-by-zero
mal_ratio <- ifelse(denom > 0, mal_first / denom, 0.5)
nor_ratio <- 1 - mal_ratio

composite <- theta.final.type[, c("endothelial","CAF","PVL","B_plasma","T_NK","myeloid"), drop=FALSE]
composite <- cbind(
  malignant_epithelial = epi_final * mal_ratio,
  normal_epithelial    = epi_final * nor_ratio,
  composite
)

cat("composite 8-state proportion column order:\n  ",
    paste(colnames(composite), collapse=", "), "\n")
cat("composite column means:\n")
print(round(colMeans(composite), 4))
cat(sprintf("composite row sums range: [%.4f, %.4f]\n",
            min(rowSums(composite)), max(rowSums(composite))))

# Save
write.csv(data.frame(sample=rownames(composite), composite, check.names=FALSE),
          state_csv, row.names=FALSE)
cat(sprintf("wrote %s\n", state_csv))
# Keep the original type-level CSV as-is; just confirm
write.csv(data.frame(sample=rownames(theta.final.type), theta.final.type,
                     check.names=FALSE),
          type_csv, row.names=FALSE)
cat(sprintf("wrote %s\n", type_csv))

# S3 mirror
mirror_s3 <- function(p) {
  base <- Sys.getenv("CRDRP_S3_URI", unset="")
  if (!nzchar(base) || Sys.which("aws") == "") return(invisible(FALSE))
  rel <- sub(paste0(PROJ_ROOT, "/"), "", p, fixed=TRUE)
  s3 <- paste0(sub("/$", "", base), "/", gsub("\\\\", "/", rel))
  status <- system2("aws", c("s3", "cp", p, s3, "--only-show-errors"))
  if (status == 0) cat(sprintf("  ↑ %s\n", s3))
}
mirror_s3(state_csv); mirror_s3(type_csv)
