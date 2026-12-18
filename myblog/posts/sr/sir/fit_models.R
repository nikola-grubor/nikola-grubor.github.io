# Fits the SIR and SEIR models used in index.qmd and saves their posterior
# draws as .rds (posterior::draws_df). Run from this folder: Rscript fit_models.R
# Data: weekly reported COVID-19 cases in Serbia (WHO via Our World in Data),
# one total per week ending on Sunday. Only these observed weeks are used.
library(cmdstanr)
library(posterior)

d <- read.csv("weekly_cases.csv")
d$date <- as.Date(d$date)
day0 <- as.Date("2020-03-01")                     # day 0 of the model
week_end <- as.integer(d$date - day0)             # 7, 14, ..., 91
n_days <- max(week_end)
N <- d$population[1]

base <- list(n_days = n_days, n_weeks = nrow(d), week_end = week_end,
             cases = d$weekly_cases, N = N)

keep <- c("beta", "gamma", "R0", "recovery_time", "incubation_time",
          "p_reported", "eta", "nu", "pred_cases", "infected", "Reff")

fit_and_save <- function(stan_file, data, rds, seed, ...) {
  model <- cmdstan_model(stan_file)
  fit <- model$sample(data = data, chains = 4, parallel_chains = 4,
                      iter_warmup = 1000, iter_sampling = 1000,
                      seed = seed, refresh = 0, ...)
  print(fit$diagnostic_summary())
  vars <- intersect(keep, fit$metadata()$stan_variables)
  saveRDS(as_draws_df(fit$draws(vars)), rds)
  invisible(fit)
}

# 1. Simple SIR. Starting values near the growing-epidemic mode, so no chain
#    starts in a region where the epidemic dies out immediately.
init_sir <- function() list(beta = runif(1, 1.2, 1.8), gamma = runif(1, 1.0, 1.5),
                            phi_inv = 0.2)
fit_sir <- fit_and_save("sir.stan", c(base, list(i0 = 1)), "sir.rds", seed = 0,
                        init = init_sir, adapt_delta = 0.99)
print(fit_sir$summary(c("beta", "gamma", "R0", "recovery_time")))

# 2. SEIR with control measures and under-reporting.
# State of emergency in Serbia: 2020-03-15.
tswitch <- as.numeric(as.Date("2020-03-15") - day0)
# Incubation ~ 5.1 days (Lauer et al. 2020); infectious period ~ 5 days and
# R0 ~ 2.5 (Liu et al. 2020), both weakly informative.
priors <- list(R0_mu = log(2.5), R0_sigma = 0.5,
               a_mu = log(1 / 5.1), a_sigma = 0.2,
               gamma_mu = log(1 / 5), gamma_sigma = 0.5)
fit_seir <- fit_and_save("sir_extended.stan", c(base, list(tswitch = tswitch), priors),
                         "sir_measures.rds", seed = 4, adapt_delta = 0.95)
print(fit_seir$summary(c("beta", "gamma", "R0", "recovery_time", "incubation_time",
                         "p_reported", "eta", "nu")))
