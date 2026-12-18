// SEIR model with control measures and under-reporting, fitted to weekly
// case totals. Daily new infectious cases (a * E) are summed into the same
// Monday-Sunday weeks as the reported data; only observed weeks enter the
// likelihood (no imputed days). Prior hyperparameters are passed as data.
functions {
  real switch_eta(real t, real t1, real eta, real nu, real xi) {
    return eta + (1 - eta) / (1 + exp(xi * (t - t1 - nu)));
  }
  vector seir(real t, vector y, real beta, real gamma, real a, real eta,
              real nu, real xi, real tswitch, real N) {
    real beta_eff = beta * switch_eta(t, tswitch, eta, nu, xi);
    vector[4] dydt;
    dydt[1] = -beta_eff * y[3] * y[1] / N;
    dydt[2] =  beta_eff * y[3] * y[1] / N - a * y[2];
    dydt[3] =  a * y[2] - gamma * y[3];
    dydt[4] =  gamma * y[3];
    return dydt;
  }
}
data {
  int<lower=1> n_days;
  int<lower=1> n_weeks;
  array[n_weeks] int<lower=7, upper=n_days> week_end;
  array[n_weeks] int<lower=0> cases;
  real<lower=1> N;
  real tswitch;                         // day control measures were introduced
  // priors (log-normal): R0, a (1/incubation) and gamma (1/infectious period)
  real R0_mu;
  real<lower=0> R0_sigma;
  real a_mu;
  real<lower=0> a_sigma;
  real gamma_mu;
  real<lower=0> gamma_sigma;
}
transformed data {
  array[n_days] real ts;
  for (d in 1:n_days) ts[d] = d;
}
parameters {
  real<lower=0> R0;                     // basic reproduction number
  real<lower=0> gamma;
  real<lower=0> a;
  real<lower=0> phi_inv;
  real<lower=0, upper=1> eta;           // remaining transmission after measures (share of beta)
  real<lower=0> nu;                     // delay of the measures' effect after tswitch
  real<lower=0, upper=1> xi_raw;        // steepness of the switch
  real<lower=0, upper=1> p_reported;    // share of infections that are reported
  real<lower=0> i0;                     // infectious at day 0
  real<lower=0> e0;                     // exposed at day 0
}
transformed parameters {
  real beta = R0 * gamma;               // transmission rate
  real xi = xi_raw + 0.5;
  vector[4] y0 = [N - i0 - e0, e0, i0, 0]';
  array[n_days] vector[4] y = ode_rk45(seir, y0, 0, ts, beta, gamma, a, eta,
                                       nu, xi, tswitch, N);
  vector[n_days] incidence;             // new infectious cases per day = -(dS + dE)
  vector[n_weeks] weekly;
  incidence[1] = (y0[1] + y0[2]) - (y[1][1] + y[1][2]);
  for (d in 2:n_days)
    incidence[d] = (y[d - 1][1] + y[d - 1][2]) - (y[d][1] + y[d][2]);
  for (w in 1:n_weeks)
    weekly[w] = fmax(p_reported * sum(incidence[(week_end[w] - 6):week_end[w]]), 1e-8);
}
model {
  R0 ~ lognormal(R0_mu, R0_sigma);
  gamma ~ lognormal(gamma_mu, gamma_sigma);
  a ~ lognormal(a_mu, a_sigma);
  phi_inv ~ exponential(5);
  i0 ~ normal(0, 10);
  e0 ~ normal(0, 10);
  p_reported ~ beta(1, 2);
  eta ~ beta(2.5, 4);
  nu ~ exponential(1. / 5);
  xi_raw ~ beta(1, 1);
  cases ~ neg_binomial_2(weekly, inv(phi_inv));
}
generated quantities {
  real recovery_time = 1 / gamma;
  real incubation_time = 1 / a;
  vector[n_days] Reff;
  for (d in 1:n_days) Reff[d] = switch_eta(d, tswitch, eta, nu, xi) * beta / gamma;
  array[n_weeks] int pred_cases = neg_binomial_2_rng(weekly, inv(phi_inv));
  vector[n_days] infected;
  for (d in 1:n_days) infected[d] = y[d][3];
}
