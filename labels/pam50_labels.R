## ============================================================
## PAM50 reference labels (Basal, LumA, LumB) with genefu
##
## Input: expression table with genes in rows and samples in columns.
##        The first column holds gene symbols and the first row holds sample IDs.
##        A DESCRIPTION column, as in GSE152516_TPM.txt, is ignored.
##        Values are FPKM (CPC, TCGA-PRAD) or TPM (NADT-PRAD tumor foci).
## Steps: log2(x + 1), SYMBOL -> Entrez mapping, genefu robust PAM50 model,
##        restriction of the subtype probabilities to Basal, LumA, and LumB,
##        and assignment of the subtype with the highest probability.
##
## Usage:
##   Rscript labels/pam50_labels.R <expression.csv|.txt> <output_dir>
## Examples:
##   Rscript labels/pam50_labels.R TCGA-PRAD_FPKM.csv labels/output/tcga
##   Rscript labels/pam50_labels.R GSE152516_TPM.txt labels/output/nadt
## ============================================================

suppressPackageStartupMessages({
  library(genefu)
  library(org.Hs.eg.db)
  library(AnnotationDbi)
  library(data.table)
})

data(pam50.robust)

read_expression <- function(file) {
  df <- data.table::fread(file, data.table = FALSE, check.names = FALSE)
  df <- df[, setdiff(colnames(df), "DESCRIPTION"), drop = FALSE]
  genes <- as.character(df[[1]])
  df <- df[!is.na(genes) & genes != "", , drop = FALSE]
  genes <- as.character(df[[1]])
  if (anyDuplicated(genes) > 0) {
    message("Duplicated genes found; keeping the first occurrence.")
    df <- df[!duplicated(genes), , drop = FALSE]
    genes <- as.character(df[[1]])
  }
  expr <- as.matrix(df[, -1, drop = FALSE])
  suppressWarnings(mode(expr) <- "numeric")
  rownames(expr) <- genes
  if (anyNA(expr)) {
    message("NA values found: ", sum(is.na(expr)), "; replaced with 0.")
    expr[is.na(expr)] <- 0
  }
  expr
}

pam50_three_class <- function(expr, restrict_subtypes = c("Basal", "LumA", "LumB")) {
  expr_mat <- t(log2(expr + 1))                       # samples x genes
  symbols <- colnames(expr_mat)
  entrez <- AnnotationDbi::mapIds(org.Hs.eg.db, keys = symbols, keytype = "SYMBOL",
                                  column = "ENTREZID", multiVals = "first")
  annot <- data.frame(probe = symbols, Gene.Symbol = symbols,
                      EntrezGene.ID = as.character(entrez),
                      stringsAsFactors = FALSE, row.names = symbols)
  keep <- !is.na(annot$EntrezGene.ID)
  matched <- sum(as.character(pam50.robust$centroids.map$EntrezGene.ID) %in% annot$EntrezGene.ID[keep])
  message("PAM50 genes matched: ", matched, " of ", nrow(pam50.robust$centroids.map))

  set.seed(12345)
  res <- genefu::molecular.subtyping(sbt.model = "pam50", data = expr_mat[, keep, drop = FALSE],
                                     annot = annot[keep, , drop = FALSE], do.mapping = TRUE)
  proba <- res$subtype.proba
  proba3 <- proba[, restrict_subtypes, drop = FALSE]
  top <- max.col(proba3, ties.method = "first")
  data.frame(ID = rownames(proba),
             PAM50_5class = as.character(res$subtype),
             PAM50 = colnames(proba3)[top],
             PAM50_probability = proba3[cbind(seq_len(nrow(proba3)), top)],
             proba, check.names = FALSE, stringsAsFactors = FALSE)
}

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) stop("Usage: Rscript labels/pam50_labels.R <expression> <output_dir>")
dir.create(args[2], recursive = TRUE, showWarnings = FALSE)

labels <- pam50_three_class(read_expression(args[1]))
write.csv(labels, file.path(args[2], "PAM50_samples.csv"), row.names = FALSE)
print(table(labels$PAM50))

