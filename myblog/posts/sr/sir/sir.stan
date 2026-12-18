// Simple SIR model fitted to weekly case totals.
// The ODE gives daily new infections; these are summed into the same
// Monday-Sunday weeks as the reported data, so only observed weeks enter
// the likelihood (no imputed days).
functions {
  vector sir(real t, vector y, real beta, real gamma, real N) {
    vector[3] dydt;
    dydt[1] = -beta * y[2] * y[1] / N;
    dydt[2] =  beta * y[2] * y[1] / N - gamma * y[2];
    dydt[3] =  gamma * y[2];
    return dydt;
  }
}
data {
  int<lower=1> n_days;                 // days modelled, day 0 = start
  int<lower=1> n_weeks;                // observed weeks
  array[n_weeks] int<lower=7, upper=n_days> week_end; // day index of each reported Sunday
  array[n_weeks] int<lower=0> cases;   // reported cases in the 7 days ending on week_end
  real<lower=1> N;                     // population size
  real<lower=0> i0;                    // infected at day 0
}
transformed data {
  array[n_days] real ts;
  for (d in 1:n_days) ts[d] = d;
  vector[3] y0 = [N - i0, i0, 0]';
}
parameters {
  real<lower=0> beta;
  real<lower=0> gamma;
  real<lower=0> phi_inv;
}
transformed parameters {
  array[n_days] vector[3] y = ode_rk45(sir, y0, 0, ts, beta, gamma, N);
  vector[n_days] incidence;            // new infections per day = -dS
  vector[n_weeks] weekly;
  incidence[1] = y0[1] - y[1][1];
  for (d in 2:n_days) incidence[d] = y[d - 1][1] - y[d][1];
  for (w in 1:n_weeks)
    weekly[w] = fmax(sum(incidence[(week_end[w] - 6):week_end[w]]), 1e-8);
}
model {
  beta ~ normal(2, 1);
  gamma ~ normal(0.4, 0.5);
  phi_inv ~ exponential(5);
  cases ~ neg_binomial_2(weekly, inv(phi_inv));
}
generated quantities {
  real R0 = beta / gamma;
  real recovery_time = 1 / gamma;
  array[n_weeks] int pred_cases = neg_binomial_2_rng(weekly, inv(phi_inv));
  vector[n_days] infected;
  for (d in 1:n_days) infected[d] = y[d][2];
}
