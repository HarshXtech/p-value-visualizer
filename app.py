"""
P-value Explorer: Binomial Distribution
=========================================
An interactive Streamlit app to build intuition for what a p-value
actually means, using the binomial distribution as the working example
(e.g. "I flipped a coin n times and got k heads — is the coin fair?").

Run with:
    pip install streamlit scipy numpy matplotlib
    streamlit run pvalue_binomial_explorer.py
"""

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from scipy.stats import binom

st.set_page_config(page_title="P-value Explorer — Binomial", layout="centered")

st.title("🎲 P-value Explorer — Binomial Distribution")

st.markdown(
    """
This tool lets you build intuition for **p-values** using a simple,
concrete setting: flipping a coin (or running any yes/no trial) `n`
times, where the probability of "success" under your null hypothesis
is `p₀`.

**The big idea:** A p-value answers the question —

> *"If the null hypothesis (H₀) were true, how likely would it be to see
> a result at least as extreme as the one I actually observed, just by
> random chance?"*

A **small p-value** means your observed result would be surprising if
H₀ were true — which is evidence against H₀. It does **not** mean
"the probability H₀ is true."
"""
)

# ---------------------------------------------------------------------
# Sidebar — user inputs
# ---------------------------------------------------------------------
st.sidebar.header("Experiment Setup")

n = st.sidebar.slider("Number of trials (n)", min_value=1, max_value=300, value=20, step=1)

p0 = st.sidebar.slider(
    "Null hypothesis success probability (p₀)",
    min_value=0.01, max_value=0.99, value=0.50, step=0.01,
    help="E.g. 0.5 for 'this coin is fair'",
)

k = st.sidebar.slider("Observed number of successes (k)", min_value=0, max_value=n, value=min(12, n), step=1)

alt = st.sidebar.radio(
    "Alternative hypothesis (H₁)",
    [
        "Two-sided (≠ p₀)",
        "One-sided: greater (> p₀, i.e. k or more)",
        "One-sided: less (< p₀, i.e. k or fewer)",
    ],
)

alpha = st.sidebar.slider("Significance level (α)", min_value=0.01, max_value=0.20, value=0.05, step=0.01)

st.sidebar.markdown("---")
st.sidebar.markdown(
    f"**H₀:** true success probability = {p0:.2f}  \n"
    f"**Observed:** {k} successes out of {n} trials "
    f"(observed proportion = {k/n:.3f})"
)

# ---------------------------------------------------------------------
# Compute the binomial PMF and the p-value
# ---------------------------------------------------------------------
x = np.arange(0, n + 1)
pmf = binom.pmf(x, n, p0)

if alt.startswith("Two-sided"):
    # Sum probabilities of all outcomes at least as "extreme" as k,
    # i.e. with pmf <= pmf(k) (the standard exact-test definition)
    threshold = pmf[k] * (1 + 1e-9)
    highlight_mask = pmf <= threshold
    p_value = pmf[highlight_mask].sum()
    region_label = "outcomes as likely or less likely than k (both tails)"
elif "greater" in alt:
    highlight_mask = x >= k
    p_value = binom.sf(k - 1, n, p0)  # P(X >= k)
    region_label = "outcomes ≥ k (upper tail)"
else:  # less
    highlight_mask = x <= k
    p_value = binom.cdf(k, n, p0)  # P(X <= k)
    region_label = "outcomes ≤ k (lower tail)"

p_value = float(np.clip(p_value, 0, 1))

# ---------------------------------------------------------------------
# Plot the distribution with the p-value region highlighted
# ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 4.5))

colors = ["#d62728" if m else "#4c72b0" for m in highlight_mask]
ax.bar(x, pmf, color=colors, edgecolor="white", linewidth=0.5)
ax.axvline(k, color="black", linestyle="--", linewidth=1.2, label=f"Observed k = {k}")

ax.set_xlabel("Number of successes")
ax.set_ylabel("Probability  P(X = x)")
ax.set_title(f"Binomial(n = {n}, p₀ = {p0:.2f}) — red = {region_label}")
ax.legend()
fig.tight_layout()

st.pyplot(fig)

# ---------------------------------------------------------------------
# Show results
# ---------------------------------------------------------------------
col1, col2 = st.columns(2)
with col1:
    st.metric("P-value", f"{p_value:.4f}")
with col2:
    st.metric("Significance level (α)", f"{alpha:.2f}")

if p_value < alpha:
    st.success(
        f"**p-value ({p_value:.4f}) < α ({alpha:.2f})** → result is "
        f"*statistically significant*. We **reject H₀**: this outcome "
        f"would be quite unlikely if the true probability really were {p0:.2f}."
    )
else:
    st.info(
        f"**p-value ({p_value:.4f}) ≥ α ({alpha:.2f})** → result is "
        f"*not statistically significant*. We **fail to reject H₀**: "
        f"an outcome like this is reasonably plausible if the true "
        f"probability is {p0:.2f}."
    )

st.markdown(
    """
**Reading the chart:** every blue/red bar is the probability of getting
*exactly* that many successes out of `n` trials, **assuming H₀ is true**
(i.e. assuming the true success probability really is `p₀`). The
**red bars** are the outcome you observed plus everything "at least as
extreme" — their total height is the **p-value**.
"""
)

# ---------------------------------------------------------------------
# Optional: simulation to reinforce the frequentist interpretation
# ---------------------------------------------------------------------
st.markdown("---")
st.header("🔁 See it via simulation")

st.markdown(
    """
The p-value can also be understood empirically: if we repeated this
experiment many, many times **assuming H₀ is true** (true probability
= p₀), what fraction of the time would we see a result as extreme as
our actual observation?
"""
)

n_sims = st.slider("Number of simulated experiments", 100, 50000, 5000, step=100)

if st.button("Run simulation"):
    sims = np.random.binomial(n, p0, size=n_sims)

    if alt.startswith("Two-sided"):
        extreme = np.sum(binom.pmf(sims, n, p0) <= threshold)
    elif "greater" in alt:
        extreme = np.sum(sims >= k)
    else:
        extreme = np.sum(sims <= k)

    empirical_p = extreme / n_sims

    fig2, ax2 = plt.subplots(figsize=(9, 4))
    ax2.hist(sims, bins=np.arange(-0.5, n + 1.5, 1), color="#4c72b0", edgecolor="white", alpha=0.8)
    ax2.axvline(k, color="black", linestyle="--", linewidth=1.2, label=f"Observed k = {k}")
    ax2.set_xlabel("Number of successes")
    ax2.set_ylabel("Count of simulated experiments")
    ax2.set_title(f"{n_sims:,} simulated experiments under H₀ (p₀ = {p0:.2f})")
    ax2.legend()
    fig2.tight_layout()
    st.pyplot(fig2)

    st.write(
        f"Out of **{n_sims:,}** simulated experiments under H₀, "
        f"**{extreme:,}** ({empirical_p:.4f}) were as extreme or more "
        f"extreme than the observed result — close to the analytical "
        f"p-value of **{p_value:.4f}**."
    )

# ---------------------------------------------------------------------
# Footer notes
# ---------------------------------------------------------------------
st.markdown("---")
with st.expander("⚠️ Common p-value misconceptions"):
    st.markdown(
        """
- A p-value is **not** the probability that H₀ is true.
- A p-value is **not** the probability that H₁ is true.
- A small p-value does **not** automatically mean the effect is large
  or practically important — with a big enough `n`, even tiny
  deviations from p₀ can produce small p-values.
- `α` (e.g. 0.05) is a threshold **you choose in advance**, not a
  magical property of the data.
- "Fail to reject H₀" is not the same as "H₀ is proven true" — it just
  means the data are not surprising under H₀.
"""
    )
