#!/usr/bin/env Rscript
# 09b: extract per-compartment Z̃ for TCGA from saved BayesPrism rds (get.exp, no re-run).
suppressPackageStartupMessages({library(BayesPrism); library(data.table)})
PROJ <- normalizePath(Sys.getenv("CRDRP_PROJECT_ROOT", unset=file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(trailingOnly=FALSE), value=TRUE)[1])), "..")), mustWork=FALSE); OUT<-file.path(PROJ,"data/processed/proportions")
cat(sprintf("loading tcga rds...\n")); bp<-readRDS(file.path(OUT,"tcga_proportions_bayesprism.rds"))
states<-c("malignant_epithelial","normal_epithelial","CAF","PVL","endothelial","T_NK","B_plasma","myeloid")
mirror<-function(p){base<-Sys.getenv("CRDRP_S3_URI",unset=""); if(!nzchar(base)||Sys.which("aws")=="") return(invisible(FALSE)); rel<-sub(paste0(PROJ,"/"),"",p,fixed=TRUE); target<-paste0(sub("/$","",base),"/",gsub("\\\\","/",rel)); system2("aws",c("s3","cp",p,target,"--only-show-errors"))}
for(st in states){
  Z<-get.exp(bp=bp,state.or.type="state",cell.name=st)
  zp<-file.path(OUT,sprintf("tcga_Z_%s.tsv.gz",st))
  fwrite(data.table(sample=rownames(Z),as.data.frame(Z)),zp,sep="\t")
  cat(sprintf("  Z[%s]: %d x %d -> %s\n",st,nrow(Z),ncol(Z),basename(zp))); mirror(zp)
}
cat("done.\n")
