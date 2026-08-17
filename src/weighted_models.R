## Design-based analysis of the corrected NHANES sample.
##
## Every estimate here is survey-weighted with Taylor-series linearisation over
## the NHANES stratum/PSU structure. Two choices matter and are deliberate:
##
##   1. The analytic sample is a SUBSET of the design object (subset(des, ...)),
##      never a filtered data frame passed to svydesign. Dropping rows before
##      building the design discards strata and PSUs and biases the variance.
##   2. Urine dilution enters two ways -- creatinine-standardised exposure
##      (metabolite / creatinine) and raw exposure with creatinine as a
##      covariate -- because the two give different answers and reporting only
##      the convenient one is the practice this paper criticises.
##
## Run from the repository root after src/build_design_table.py:
##     Rscript src/weighted_models.R

library(survey)
library(dplyr)

options(survey.lonely.psu = "adjust")

d <- read.csv(gzfile("data/derived/design_table.csv.gz"))

## creatinine-standardised exposure, log scale
d$log_mep <- log(d$URXMEP_CR)
d$log_mbp <- log(d$URXMBP_CR)
d$log_mzp <- log(d$URXMZP_CR)
d$log_mhp <- log(d$URXMHP_CR)
d$log_mnp <- log(d$URXMNP_CR)

## outcome: obesity vs healthy weight; underweight excluded, not recoded to 0
d$obese <- ifelse(d$BMXBMI >= 30, 1, ifelse(d$BMXBMI >= 18.5, 0, NA))
d$agec  <- d$RIDAGEYR - 50          # centred so the intercept is interpretable
d$cycc  <- d$cycle - 2008

des <- svydesign(ids = ~SDMVPSU, strata = ~SDMVSTRA, weights = ~WT_POOLED,
                 nest = TRUE, data = d)
ad <- subset(des, in_main == 1)

mets <- c(log_mep = "MEP", log_mbp = "MBP", log_mzp = "MBzP",
          log_mhp = "MEHP", log_mnp = "MiNP")

## ---- 1. odds ratios under four adjustment sets -----------------------------
## The cycle term is the one that matters: exposure fell steeply over the study
## period while obesity prevalence rose, so any uncontrolled cycle effect
## induces a spurious negative association.
adjust_sets <- c("crude", "demographic", "full_no_cycle", "full_with_cycle")
rows <- list()
for (v in names(mets)) for (adj in adjust_sets) {
  f <- switch(adj,
    crude           = paste("obese ~", v),
    demographic     = paste("obese ~", v, "+ agec + factor(RIAGENDR) + factor(RIDRETH1)"),
    full_no_cycle   = paste("obese ~", v, "+ agec + factor(RIAGENDR) + factor(RIDRETH1)",
                            "+ INDFMPIR + factor(DMDEDUC2)"),
    full_with_cycle = paste("obese ~", v, "+ agec + factor(RIAGENDR) + factor(RIDRETH1)",
                            "+ INDFMPIR + factor(DMDEDUC2) + cycc"))
  fit <- svyglm(as.formula(f), design = ad, family = quasibinomial())
  s <- summary(fit)$coefficients[v, ]
  rows[[length(rows) + 1]] <- data.frame(
    metabolite = mets[[v]], model = adj, OR = exp(s[1]),
    lo = exp(s[1] - 1.96 * s[2]), hi = exp(s[1] + 1.96 * s[2]), p = s[4])
}
or_tab <- do.call(rbind, rows)
write.csv(or_tab, "results/table_weighted_odds_ratios.csv", row.names = FALSE)

## ---- 2. creatinine handling: ratio vs covariate ----------------------------
## Urine dilution can be handled two ways and they do not agree. Reporting only
## the one that gives the larger effect is the practice this paper criticises,
## so both are computed here from the same design.
d$log_mep_r <- log(d$URXMEP); d$log_mbp_r <- log(d$URXMBP); d$log_mzp_r <- log(d$URXMZP)
d$log_mhp_r <- log(d$URXMHP); d$log_mnp_r <- log(d$URXMNP)
d$log_cr <- log(d$URXUCR)

des <- svydesign(ids = ~SDMVPSU, strata = ~SDMVSTRA, weights = ~WT_POOLED,
                 nest = TRUE, data = d)
ad <- subset(des, in_main == 1)

COV <- "agec + factor(RIAGENDR) + factor(RIDRETH1) + INDFMPIR + factor(DMDEDUC2) + cycc"
raws <- c(log_mep_r = "MEP", log_mbp_r = "MBP", log_mzp_r = "MBzP",
          log_mhp_r = "MEHP", log_mnp_r = "MiNP")

crows <- list()
for (v in names(raws)) {                      # raw exposure, creatinine adjusted for
  fit <- svyglm(as.formula(paste("obese ~", v, "+ log_cr +", COV)),
                design = ad, family = quasibinomial())
  s <- summary(fit)$coefficients[v, ]
  crows[[length(crows) + 1]] <- data.frame(
    metabolite = raws[[v]], model = "raw + creatinine covariate", OR = exp(s[1]),
    lo = exp(s[1] - 1.96 * s[2]), hi = exp(s[1] + 1.96 * s[2]), p = s[4])
}
for (v in names(mets)) {                      # creatinine-standardised ratio
  fit <- svyglm(as.formula(paste("obese ~", v, "+", COV)),
                design = ad, family = quasibinomial())
  s <- summary(fit)$coefficients[v, ]
  crows[[length(crows) + 1]] <- data.frame(
    metabolite = mets[[v]], model = "creatinine-standardised ratio", OR = exp(s[1]),
    lo = exp(s[1] - 1.96 * s[2]), hi = exp(s[1] + 1.96 * s[2]), p = s[4])
}
write.csv(do.call(rbind, crows), "results/table_creatinine_model_comparison.csv",
          row.names = FALSE)

## ---- 3. weighted geometric means by cycle ----------------------------------
## Mean of the log then exponentiated: the weighted geometric mean, which is
## what exposure-science convention reports for right-skewed biomarkers.
gm <- function(f, design) {
  m <- svyby(f, ~cycle, design, svymean, na.rm = TRUE)
  data.frame(cycle = m$cycle, gm = exp(m[, 2]),
             lo = exp(m[, 2] - 1.96 * m$se), hi = exp(m[, 2] + 1.96 * m$se))
}
res <- list(MEP = gm(~log_mep, ad), MBP = gm(~log_mbp, ad), MBzP = gm(~log_mzp, ad),
            MEHP = gm(~log_mhp, ad), MiNP = gm(~log_mnp, ad))
write.csv(do.call(rbind, lapply(names(res), function(n) cbind(metabolite = n, res[[n]]))),
          "results/table_weighted_gm_by_cycle.csv", row.names = FALSE)

cat("[weighted_models] wrote 3 tables to results/\n")
