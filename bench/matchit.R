# MatchIt adapter for bench/run.py. Reads one CSV, runs one matchit() call,
# writes the pairs, the fitted distance, MatchIt's own balance table and any
# warnings R raised. Every argument is positional so run.py can call it with a
# plain argument list (no shell).
#
#   Rscript bench/matchit.R IN.csv OUT_PREFIX TREAT CALIPER DISTANCE COVARIATE...
#
# Each COVARIATE is one argument, the column name exactly as in IN.csv. TREAT
# and the covariates are column names, never R code: the formula is built from
# them as symbols, so no name is parsed or split. CALIPER is a number in SDs of
# the distance (std.caliper = TRUE), or "none". DISTANCE is "glm" (MatchIt fits
# the logistic model itself, logit link) or the name of a column in IN.csv that
# already holds the distance to match on.
suppressPackageStartupMessages(library(MatchIt))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 6) {
  stop("usage: matchit.R IN.csv OUT_PREFIX TREAT CALIPER DISTANCE COVARIATE...")
}
infile <- args[1]
prefix <- args[2]
treat <- args[3]
caliper <- if (args[4] == "none") NULL else as.numeric(args[4])
distance_arg <- args[5]
covs <- args[6:length(args)]

# check.names = FALSE: keep every column name as written, so each name passed
# in finds its own column.
d <- read.csv(infile, stringsAsFactors = FALSE, check.names = FALSE)
rownames(d) <- d$id
# treat ~ cov1 + cov2 + ..., built from symbols: a name is looked up as a
# column, never parsed or evaluated as R code (reformulate() parses its input).
rhs <- Reduce(function(a, b) call("+", a, b), lapply(covs, as.name))
f <- eval(call("~", as.name(treat), rhs))
distance <- if (distance_arg == "glm") "glm" else setNames(d[[distance_arg]], d$id)

warnings_seen <- character(0)
started <- proc.time()[["elapsed"]]
m <- withCallingHandlers(
  matchit(f, data = d, method = "nearest", distance = distance,
          link = "linear.logit", caliper = caliper, std.caliper = TRUE,
          m.order = "largest", replace = FALSE),
  warning = function(w) {
    warnings_seen <<- c(warnings_seen, conditionMessage(w))
    invokeRestart("muffleWarning")
  }
)
elapsed <- proc.time()[["elapsed"]] - started

mm <- m$match.matrix
pairs <- data.frame(treated = rownames(mm), control = as.character(mm[, 1]))
write.csv(pairs, paste0(prefix, "_pairs.csv"), row.names = FALSE)
write.csv(data.frame(id = d$id, distance = m$distance), paste0(prefix, "_distance.csv"),
          row.names = FALSE)
s <- summary(m, standardize = TRUE)
bal <- data.frame(term = rownames(s$sum.matched), smd = s$sum.matched[, "Std. Mean Diff."])
write.csv(bal, paste0(prefix, "_balance.csv"), row.names = FALSE)
writeLines(warnings_seen, paste0(prefix, "_warnings.txt"))
# Seconds inside matchit() alone, without R's start-up or the CSV round trip.
writeLines(format(elapsed, digits = 6), paste0(prefix, "_seconds.txt"))
