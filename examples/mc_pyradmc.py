# %% [markdown]
"""# Example for photon dose calculation using the pyRadMC Monte Carlo engine."""
# %% [markdown]
# This example demonstrates photon dose calculation with pyRadMC, a GPU-accelerated
# (NVIDIA warp) photon/electron Monte Carlo engine for beamlet-resolved dose influence
# calculation.
#
# pyRadMC is an optional dependency:
#
# ```bash
# pip install "pyRadPlan[mc]"
# ```
#
# Notes:
# - Dij columns are scaled by a placeholder monitor-unit calibration
#   (`num_particles_per_mu`); a machine-specific output calibration is not modelled yet.
# - The primary photon spectrum and the beam-limiting device geometry (jaws/MLC) come
#   from the machine's Monte Carlo beam model (`PhotonLINAC.mc_beam_model`; the
#   'Generic' machine defaults to a Siemens-PRIMUS-like description with an analytic
#   Ali & Rogers 6 MV spectrum). `spectrum_beam` overrides the spectrum by name.
# - Dij calculation uses the plain divergent beamlet source (no jaw/MLC model).
#   Forward dose can alternatively run through the treatment-head pre-solve
#   (`forward_mode='head_presolve'`), which opens the machine's jaws/MLC conformally
#   to the stf rays and adds collimator transmission and scatter, but ignores
#   per-bixel fluence modulation.
# - The default `cross_section_model` 'tabulated' downloads the EPICS data libraries
#   (~120 MB) into `~/.cache/pyradmc/epics` on first use.

# %%
# Import necessary libraries
import logging
import numpy as np

from pyRadPlan import (
    PhotonPlan,
    generate_stf,
    calc_dose_forward,
    calc_dose_influence,
    load_tg119,
    fluence_optimization,
    plot_slice,
)

from pyRadPlan.gui import launch_viewer, GUI_AVAILABLE
from pyRadPlan.machines import create_bld
from pyRadPlan.result._beam_sequence import BeamSequence
from pyRadPlan.optimization.objectives import SquaredDeviation, SquaredOverdosing, MeanDose

logging.basicConfig(level=logging.INFO)

# %%
# Load TG119 (provided within pyRadPlan)
ct, cst = load_tg119()

# %%
pln = PhotonPlan(radiation_mode="photons", machine="Generic")
num_of_beams = 5
pln.prop_stf = {
    "gantry_angles": np.linspace(0, 360, num_of_beams, endpoint=False),
    "couch_angles": np.zeros((num_of_beams,)),
    "bixel_width": 5.0,
}
pln.prop_dose_calc = {
    "engine": "pyRadMC",
    "backend": "warp",  # 'warp' (GPU if available, else CPU) or 'ref' (slow CPU oracle)
    "num_histories_per_beamlet": 1e6,  # increase for smoother dose
    "n_batches": 10,
    "concurrent_batches": 1,
    "seed": 20260715,
    "correlated": False,
    "dose_grid": {"resolution": {"x": 3.0, "y": 3.0, "z": 3.0}},
    "spectrum_beam": "siemens-6mv",  # named-spectrum override of the machine model
    # "forward_mode": "head_presolve",  # forward dose via the treatment-head pre-solve
    # The default electron scattering model ("msc_preset": "gs") builds a table grid on its
    # first run (~30-45 s, cached on disk)
}

pln.prop_opt = {"solver": "scipy"}

# %% [markdown]
# Generate Steering Geometry ("stf")
# %%
stf = generate_stf(ct, cst, pln)

# %% [markdown]
# Run calc_dose_influence (dose influence matrix)
# %%
dij = calc_dose_influence(ct, cst, stf, pln)

# %% [markdown]
# Define cst objectives and run fluence optimization
# %%
cst.vois[0].objectives = [SquaredOverdosing(priority=100.0, d_max=1.0)]  # OAR
cst.vois[1].objectives = [SquaredDeviation(priority=1000.0, d_ref=3.0)]  # Target
cst.vois[2].objectives = [
    MeanDose(priority=1.0, d_ref=0.0),
    SquaredOverdosing(priority=10.0, d_max=2.0),
]  # BODY

result_opt = fluence_optimization(ct, cst, stf, dij, pln)

# %% [markdown]
# Visualize the results
# %%
if GUI_AVAILABLE:
    launch_viewer(ct, cst, result_opt)
else:
    view_slice = int(np.round(ct.size[2] / 2))
    plot_slice(ct, cst, result_opt.physical_dose, view_slice)

# %% [markdown]
# ## Forward dose of a field shaped by MLC and jaws
#
# With `forward_mode="head_presolve"` the engine reads the jaw and leaf positions of a static
# field from the steering information, places the devices of the machine's Monte Carlo beam
# model accordingly, and transports the beam through them, including transmission and
# collimator scatter. All positions are given in the isocenter plane. A beam with several
# segments or moving leaves is refused: calculate its segments one by one.
# %%
# An L-shaped opening on ten 10 mm leaf pairs, tightened by the Y jaws
leaf_positions = [[-40, 40]] * 4 + [[-40, 0]] * 6
mlc = create_bld(
    {
        "device_type": "MLCX",
        "leaf_position_boundaries": np.arange(-50.0, 50.0, 10.0),
        "leaf_positions": leaf_positions,
        "leaf_width": 10.0,
    }
)
jaw = create_bld({"device_type": "JAWY", "positions": [-40.0, 50.0], "field_width": 400.0})

pln_forward = PhotonPlan(radiation_mode="photons", machine="Generic")
pln_forward.prop_stf = {
    "generator": "photonSingleBixel",
    "gantry_angles": [0.0],
    "couch_angles": [0.0],
    "beam_sequences": [BeamSequence.from_shapes([mlc], [1.0], jaws=[jaw])],
    "resolution": 1.0,
}
pln_forward.prop_dose_calc = {
    "engine": "pyRadMC",
    "forward_mode": "head_presolve",
    "num_histories_direct": 10_000_000,
    "dose_grid": {"resolution": {"x": 3.0, "y": 3.0, "z": 3.0}},
}
stf_forward = generate_stf(ct, cst, pln_forward)
result_forward = calc_dose_forward(ct, cst, stf_forward, pln_forward)

view_slice = int(np.round(ct.size[1] / 2))
plot_slice(ct, cst, result_forward.physical_dose, view_slice, plane="coronal")
