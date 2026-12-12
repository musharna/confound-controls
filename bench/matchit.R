# MatchIt adapter for bench/run.py. Reads one CSV, runs one matchit() call,
# writes the pairs, the fitted distance, MatchIt's own balance table and any
# warnings R raised. Every argument is positional so run.py can call it with a
# plain argument list (no shell).
#
#   Rscript bench/matchit.R IN.csv OUT_PREFIX TREAT COVARIATES CALIPER DISTANCE
#
# COVARIATES is comma-separated. CALIPER is a number in SDs of the distance
# (std.caliper = TRUE), or "none". DISTANCE is "glm" (MatchIt fits the
# logistic model itself, logit link) or the name of a column in IN.csv that
# already holds the distance to match on.
suppressPackageStartupMessages(library(MatchIt))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 6) stop("usage: matchit.R IN.csv OUT_PREFIX TREAT COVARIATES CALIPER DISTANCE")
infile <- args[1]
prefix <- args[2]
treat <- args[3]
covs <- strsplit(args[4], ",", fixed = TRUE)[[1]]
caliper <- if (args[5] == "none") NULL else as.numeric(args[5])
distance_arg <- args[6]

d <- read.csv(infile, stringsAsFactors = FALSE)
rownames(d) <- d$id
f <- reformulate(covs, response = treat)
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
