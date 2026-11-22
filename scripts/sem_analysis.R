# From any directory: Rscript path/to/scripts/sem_analysis.R
library(lavaan)
library(semTools)
options(warn = 1)
script <- sub("^--file=", "", grep("^--file=",commandArgs(),value=TRUE)[1])
base <- dirname(dirname(normalizePath(script)))
tab <- file.path(base,"tables")
all <- read.csv(file.path(tab,"responses.csv"))
all$edu <- factor(all$edu,levels=c("Yes","No"))
blocks <- list(LC=paste0("COG",1:5), LR=paste0("REG",1:5),
               LN=paste0("NORM",1:5), LI=paste0("INTENT",1:6))
measurement <- function(b) paste(vapply(names(b),function(k)
    paste(k,"=~",paste(b[[k]],collapse=" + ")),character(1)),collapse="\n")
measure <- measurement(blocks)
ord <- unlist(blocks,use.names=FALSE)
paths <- "LI ~ c(cy,cn)*LC + c(ry,rn)*LR + c(ny,nn)*LN"
diffs <- "dc := cy-cn\ndr := ry-rn\ndn := ny-nn"
constraints <- c(COG="cy == cn",REG="ry == rn",NORM="ny == nn")
models <- c(as.list(constraints),list(joint=paste(constraints,collapse="\n")))
fitkeys <- c("chisq","df","pvalue","cfi","tli","rmsea","rmsea.pvalue",
    "chisq.scaled","df.scaled","pvalue.scaled","cfi.scaled","tli.scaled",
    "rmsea.scaled","rmsea.ci.lower.scaled","rmsea.ci.upper.scaled","rmsea.pvalue.scaled",
    "cfi.robust","tli.robust","rmsea.robust","rmsea.ci.lower.robust","rmsea.ci.upper.robust",
    "rmsea.pvalue.robust","srmr")
fitrow <- function(f) {
    stopifnot(lavInspect(f,"converged"),lavInspect(f,"post.check"))
    v <- fitMeasures(f)
    setNames(as.numeric(v[fitkeys]),fitkeys)
}
for (sample in c("analytic","full")) {
    d <- if (sample=="analytic") subset(all, tolower(as.character(excluded))=="false") else all
    stopifnot(nrow(d)==if(sample=="analytic") 283 else 292)
    dest <- file.path(tab,"lavaan",sample)
    dir.create(dest,showWarnings=FALSE,recursive=TRUE)
    saveTable <- function(x,name,rownames=FALSE)
        write.csv(x,file.path(dest,paste0(name,".csv")),row.names=rownames)
    writeLines(capture.output(sessionInfo()),file.path(dest,"versions.txt"))
    for (nitems in c(21,22)) {
        bl <- blocks
        if(nitems==22) bl$LN <- c(bl$LN,"NORM6")
        m <- measurement(bl)
        ordered <- unlist(bl,use.names=FALSE)
        pooled <- cfa(m,data=d,ordered=ordered,estimator="WLSMV",std.lv=TRUE)
        saveTable(as.data.frame(t(fitrow(pooled))),paste0("pooled_fit_",nitems))
        std <- subset(standardizedSolution(pooled),op=="=~")
        saveTable(std,paste0("loadings_",nitems))
        reliability <- do.call(rbind,lapply(names(bl),function(k) {
            x <- d[bl[[k]]]; lam <- std$est.std[std$lhs==k]
            data.frame(factor=k,alpha=ncol(x)/(ncol(x)-1)*(1-sum(sapply(x,var))/var(rowSums(x))),
                CR_response=sum(lam)^2/(sum(lam)^2+sum(1-lam^2)),AVE=mean(lam^2))
        }))
        saveTable(reliability,paste0("reliability_",nitems))
        fl <- as.matrix(lavInspect(pooled,"cor.lv"))
        diag(fl) <- sqrt(reliability$AVE[match(rownames(fl),reliability$factor)])
        saveTable(fl,paste0("fornell_larcker_",nitems),TRUE)
        saveTable(semTools::htmt(m,data=d,ordered=ordered,htmt2=FALSE),
                  paste0("htmt_arithmetic_",nitems),TRUE)
        s <- sem(paste(m,"LI ~ LC + LR + LN",sep="\n"),data=d,ordered=ordered,
                 estimator="WLSMV",std.lv=TRUE)
        fitrow(s)
        saveTable(subset(standardizedSolution(s),op=="~"),paste0("pooled_paths_",nitems))
    }
    # Wu–Estabrook theta identification. Use the same marker scale for multigroup slopes.
    makeSyntax <- function(eq) as.character(measEq.syntax(configural.model=measure,
        data=d,ordered=ord,parameterization="theta",ID.fac="std.lv",
        ID.cat="Wu.Estabrook.2016",group="edu",group.equal=eq))
    syntax <- lapply(list(configural="",thresholds="thresholds",
                          metric=c("thresholds","loadings")),makeSyntax)
    fitGrouped <- function(model) sem(model,data=d,ordered=ord,group="edu",
        group.label=c("Yes","No"),parameterization="theta",estimator="WLSMV")
    inv <- lapply(syntax,fitGrouped)
    idx <- as.data.frame(t(vapply(inv,fitrow,setNames(numeric(length(fitkeys)),fitkeys))))
    idx$delta_CFI <- c(NA,diff(idx$cfi.scaled))
    idx$delta_RMSEA <- c(NA,diff(idx$rmsea.scaled))
    saveTable(idx,"invariance",TRUE)
    lrt <- function(a,b) as.data.frame(lavTestLRT(a,b,method="satorra.2000"))
    saveTable(lrt(inv$configural,inv$thresholds),"LRT_thresholds",TRUE)
    saveTable(lrt(inv$thresholds,inv$metric),"LRT_loadings",TRUE)
    # Replace unrestricted factor covariances involving LI by three structural slopes.
    lines <- strsplit(syntax$metric,"\n",fixed=TRUE)[[1]]
    is_cov <- grepl("~~",lines,fixed=TRUE)
    involving <- grepl("\\bLI\\b",lines) & grepl("\\b(LC|LR|LN)\\b",lines)
    structural <- paste(c(lines[!(is_cov & involving)],paths,diffs),collapse="\n")
    writeLines(structural,file.path(dest,"estimated_model.txt"))
    free <- fitGrouped(structural)
    fitrow(free)
    pp <- parameterEstimates(free,ci=TRUE)
    stopifnot(!any(pp$op=="~~" & ((pp$lhs=="LI" & pp$rhs %in% c("LC","LR","LN")) |
                (pp$rhs=="LI" & pp$lhs %in% c("LC","LR","LN")))))
    stopifnot(identical(as.character(lavInspect(free,"group.label")),c("Yes","No")))
    saveTable(as.data.frame(t(fitrow(free))),"structural_fit")
    saveTable(subset(pp,op=="~"),"paths_unstandardised")
    saveTable(subset(standardizedSolution(free),op=="~"),"paths_standardised")
    saveTable(subset(pp,op==":="),"differences_yes_minus_no")
    saveTable(data.frame(group=c("Yes","No"),n=lavInspect(free,"nobs"),
              R2=sapply(lavInspect(free,"rsquare"),function(x) as.numeric(x["LI"]))),"group_sizes_R2")
    tests <- do.call(rbind,lapply(names(models),function(k) {
        w <- lavTestWald(free,constraints=models[[k]])
        eq <- fitGrouped(paste(structural,models[[k]],sep="\n"))
        fitrow(eq)
        lr <- lrt(free,eq)
        data.frame(test=k,Wald=w$stat,df=w$df,p=w$p.value,
          LRT=tail(lr[["Chisq diff"]],1),LRT_df=tail(lr[["Df diff"]],1),
          LRT_p=tail(lr[["Pr(>Chisq)"]],1))
    }))
    tests$Holm_p <- c(p.adjust(tests$p[1:3],"holm"),NA)
    tests$Bonferroni_p <- c(p.adjust(tests$p[1:3],"bonferroni"),NA)
    saveTable(tests,"path_tests")
    # Bridge to the original delta/std.lv parameterisation and 446 df.
    legacy <- sem(paste(measure,paths,diffs,sep="\n"),data=d,group="edu",
        group.label=c("Yes","No"),ordered=ord,estimator="WLSMV",std.lv=TRUE,
        group.equal=c("loadings","thresholds"))
    saveTable(as.data.frame(t(fitrow(legacy))),"legacy_spec_fit")
    saveTable(subset(parameterEstimates(legacy,standardized=TRUE),op=="~"),"legacy_spec_paths")
    saveTable(subset(standardizedSolution(legacy),op=="~"),"legacy_standardised_CI")
    saveTable(subset(parameterEstimates(legacy),op==":="),"legacy_contrasts_CI")
    oldtests <- do.call(rbind,lapply(names(models),function(k) {
        w <- lavTestWald(legacy,models[[k]])
        eq <- sem(paste(measure,paths,diffs,models[[k]],sep="\n"),data=d,group="edu",
            group.label=c("Yes","No"),ordered=ord,estimator="WLSMV",std.lv=TRUE,
            group.equal=c("loadings","thresholds"))
        fitrow(eq)
        lr <- lrt(legacy,eq)
        data.frame(test=k,Wald=w$stat,df=w$df,p=w$p.value,
           LRT=tail(lr[["Chisq diff"]],1),LRT_p=tail(lr[["Pr(>Chisq)"]],1))
    }))
    oldtests$Bonferroni_p <- c(p.adjust(oldtests$p[1:3],"bonferroni"),NA)
    saveTable(oldtests,"legacy_tests")
    for (g in levels(d$edu)) {
        single <- cfa(measure,data=subset(d,edu==g),ordered=ord,estimator="WLSMV",std.lv=TRUE)
        saveTable(as.data.frame(t(fitrow(single))),paste0("separate_fit_",g))
    }
}
