# %% [markdown]
"""# DVH bands from uncertainty sampling."""
# %% [markdown]
#
# This notebook-style script recomputes a proton plan in randomly sampled setup and range
# error scenarios and summarizes the result as DVH bands, statistics of the quality indicators,
# mean and standard deviation dose cubes and a gamma comparison of the nominal with the mean
# dose. It follows the sampling part of matRad's ``matRad_example8_protonsRobust``
# (``matRad_sampling`` and ``matRad_samplingAnalysis``).

# %%
import logging

import matplotlib.pyplot as plt
import numpy as np

from pyRadPlan import (
    IonPlan,
    calc_dose_influence,
    fluence_optimization,
    generate_stf,
    load_tg119,
    plot_slice,
    settings,
)
from pyRadPlan.analysis import sample_scenarios, sampling_analysis
from pyRadPlan.optimization.objectives import SquaredDeviation, SquaredOverdosing, MeanDose
from pyRadPlan.scenarios import RandomScenarioModel

settings.xp.prefer_gpu = True
settings.xp.preferred_cpu_array_backend = "numpy"
logging.basicConfig(level=logging.INFO)

# %% [markdown]
# ## A nominally optimized proton plan

# %%
ct, cst = load_tg119()
pln = IonPlan(radiation_mode="protons", machine="Generic")
pln.prop_opt = {"solver": "scipy"}
stf = generate_stf(ct, cst, pln)
dij = calc_dose_influence(ct, cst, stf, pln)

cst.vois[0].objectives = [SquaredOverdosing(priority=10.0, d_max=1.0)]  # OAR
cst.vois[1].objectives = [SquaredDeviation(priority=100.0, d_ref=3.0)]  # Target
cst.vois[2].objectives = [
    MeanDose(priority=1.0, d_ref=0.0),
    SquaredOverdosing(priority=10.0, d_max=2.0),
]  # BODY

result = fluence_optimization(ct, cst, stf, dij, pln)

# %% [markdown]
# ## Sampling
#
# The scenarios are drawn from a `RandomScenarioModel`. Its default uncertainties are used
# here; set the setup and range standard deviations on the model to match your clinic. Each
# scenario is one forward dose calculation, and only the dose in the analyzed structures is
# kept. `structures=[...]` restricts the sampling to some structures.

# %%
model = RandomScenarioModel(n_samples=25, seed=42)
sampling = sample_scenarios(ct, cst, stf, pln, weights=result.fluence, scenarios=model)

# %% [markdown]
# ## Analysis
#
# The DVH bands hold the nominal and mean DVH and, per dose point, the minimum, maximum,
# standard deviation and percentiles of the scenario DVHs. Pairs of percentiles form the
# confidence bands (P5 to P95 is the 90 % band). With 25 equally weighted samples, the 1st and
# 99th percentile lie outside the range the samples cover and are NaN, so the 98 % band is
# empty; sample more scenarios for it.

# %%
analysis = sampling_analysis(sampling)
fig = analysis.dvh_bands.plot(ncols=3)
plt.show()

# %% [markdown]
# Statistics of the quality indicators of the target over the scenarios:

# %%
target = cst.vois[1].name
for row in analysis.qi_statistics[target].to_rows():
    print("  ".join(f"{cell:>9}" for cell in row[:8]))

# %% [markdown]
# ## Dose cubes and gamma analysis
#
# The standard deviation of the dose per voxel shows where the plan is sensitive to the
# errors. The gamma analysis compares the nominal dose with the mean dose of the scenarios.

# %%
view_slice = int(np.round(ct.size[2] / 2))
plot_slice(ct, cst, analysis.std_weighted, view_slice)

print(f"Gamma pass rate nominal vs. mean (2 % / 2 mm): {analysis.gamma.pass_rate():.1f} %")
