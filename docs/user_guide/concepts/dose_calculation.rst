.. _concept_dose_calculation:

Dose Calculation
================

Dose calculation in pyRadPlan produces a *dose influence matrix* (``dij``) that encodes the
dose deposited in every voxel by every beamlet. The influence matrix is the central data
structure for optimization: the dose for any fluence vector ``w`` is simply the matrix–vector
product ``dij · w``.

Two top-level functions are provided:

- :func:`~pyRadPlan.calc_dose_influence` — compute the full dose influence matrix (batch mode).
- :func:`~pyRadPlan.calc_dose_forward` — compute only the forward dose for a given fluence
  vector (faster, used for dose reconstruction after optimization).

.. code-block:: python

    from pyRadPlan import calc_dose_influence, calc_dose_forward

    # Full influence matrix (used before optimization)
    dij = calc_dose_influence(ct, cst, stf, pln)

    # Forward dose after optimization
    dij_fwd = calc_dose_forward(ct, cst, stf, pln, weights=fluence)

Both functions select the appropriate engine automatically from ``pln.prop_dose_calc["engine"]``.

The Dij object
--------------

:class:`~pyRadPlan.dij.Dij` stores the dose influence matrix together with the grid metadata
needed to relate dose voxels back to CT voxels.

Dose matrices
~~~~~~~~~~~~~

The primary attribute is ``physical_dose``. Influence matrices are stored in object-array
containers so that single- and multi-scenario calculations use the same layout; each contained
matrix has shape ``(num_voxels, num_bixels)`` and is commonly stored in CSC sparse format.
Additional matrices are available for biological dose calculation in particle therapy:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Attribute
     - Description
   * - ``physical_dose``
     - Physical dose contribution per voxel per beamlet (Gy / primary particle).
   * - ``let_dose``
     - LET-weighted dose matrix for LET-based optimization.
   * - ``alpha_dose``
     - Per-beamlet α-dose for the linear-quadratic (LQ) biological model.
   * - ``sqrt_beta_dose``
     - Per-beamlet √β-dose for the LQ model.

The set of available matrices determines which :ref:`quantities <concept_quantities>` can be
resolved during optimization. Every engine, photon engines included, stores the biological model it used as
``dij.bio_model``; for a constant-RBE model no matrices are needed and the constant is
available as ``dij.rbe``. An engine that cannot compute a model's declared outputs (for
example a photon engine with an LQ model) still records the model but logs a warning that
only physical dose is available. The model decides how ``rbe_x_dose`` is derived (LQ inversion of
the effect, or ``rbe * physical_dose``).

Biological models and LET
-------------------------

Which of the additional matrices a particle engine computes follows from ``pln.bio_model``
(see :ref:`concept_bio_model`) and the machine data:

* Supported biological influence matrices are computed when the evaluator declares them. The
  current ``Dij`` schema supports the ``alpha_dose`` / ``sqrt_beta_dose`` declared by the in-tree
  LQ evaluators.
* ``let_dose`` is computed when the machine provides LET kernels (pencil beam) or the model
  requires LET (FRED, which scores LET only on request). Because FRED scores LET itself, an
  LET-based model can be used with a machine that carries no LET kernels; the pencil-beam
  engines interpolate the machine's LET kernels and therefore need them.

Both can be overridden through the engine parameters ``calc_bio_dose`` and ``calc_let``,
which accept ``"auto"`` (default), ``True`` or ``False``:

.. code-block:: python

    pln.bio_model = "MCN"
    # keep only physical dose and LET; evaluate the LET-based model later
    pln.prop_dose_calc = {"engine": "HongPB", "calc_bio_dose": False}

Setting ``calc_bio_dose=True`` without an evaluator providing influence quantities raises an
error. An evaluator declaring a quantity that ``Dij`` cannot currently store also fails during
setup. Switching ``calc_let`` off does not affect LET-based models, which still receive the LET
kernels internally. The FRED engine derives biological matrices from its scored LET and therefore
supports LET-based models only.

During the calculation the model is bound to the machine and the tissue properties of the
voxels (from the structure set, with ``dij.alphax`` / ``dij.betax`` holding their reference
parameters) through a :class:`~pyRadPlan.biology.models.BioModelEvaluator`. Kernel- and
table-based models carry base data for a finite set of tissue classes, and select the class
of each voxel by exact match against them
(:class:`~pyRadPlan.biology.models.ExactClassLookup`). What is compared are the fields
identifying a tissue class of the model, not always the reference parameters: LEM base data
is tabulated per ``(alpha_x, beta_x, d_t, r_nucleus, version)``, while the MKM z\* kernels
only depend on the ``(r_nucleus, r_domain)`` geometry — its ``alpha_0`` / ``beta_0`` are taken
from the tissue per voxel. Only the tissue classes of the kernel set a model resolves to are
considered, and a tissue of another provenance (e.g. MKM parameters for LEM I kernels) is
rejected, so a machine carrying classes for several models cannot serve the base data of
one through the tissue class of another. The engine runs
:meth:`~pyRadPlan.biology.models.BiologicalModel.check_tissues` before the calculation. LEM
kernels identify their rows by the reference ``alpha_x`` / ``beta_x`` stored with them; the
machine's declared tissue classes are matched onto these rows by value, and a machine without
declared classes uses the kernels' own. See :ref:`voi_tissue_properties` for setting the
structures up and :ref:`biological_base_data` for the kernel sets and their metadata.

A model that cannot be applied to a calculation — the machine lacks its kernel quantities, a
voxel's tissue matches no class of the base data, or the reference parameters are outside the
model's domain — only fails the calculation when biological dose is requested explicitly
(``calc_bio_dose=True``). With ``"auto"`` or ``False`` a warning names the reason and the
physical dose influence is computed alone: the dij then records no model
(``dij.bio_model is None``) and carries no biological matrices, so ``rbe_x_dose`` is reported
as unavailable and the legacy objective conversion keeps physical-dose objectives on physical
dose. This keeps physical-dose workflows working with the per-modality default models.
Invalid reference coefficients (negative, infinite or NaN ``alpha_x`` / ``beta_x``) always
raise.

Grid information
~~~~~~~~~~~~~~~~

Dose is typically computed on a coarser *dose grid* (for speed). Plan results keep their
quantities on this dose grid by default and compute the values on the *CT grid* where they
are needed (display, comparison with the structures of the CT, export to matRad):

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Attribute
     - Description
   * - ``dose_grid``
     - :class:`~pyRadPlan.core.Grid` describing the voxel grid on which dose was computed.
   * - ``ct_grid``
     - :class:`~pyRadPlan.core.Grid` of the original CT image.
   * - ``num_of_voxels``
     - Number of voxels in the dose grid (= ``dose_grid.num_voxels``).
   * - ``total_num_of_bixels``
     - Number of beamlets (= columns of the dose matrix).

.. _result_grids:

Result grids
~~~~~~~~~~~~

A plan result (:class:`~pyRadPlan.result.PlanResult`) stores all its quantities on one grid.
Which one is a global setting, ``result_grid`` (``pyRadPlan.settings.result_grid``,
environment variable ``PYRADPLAN_RESULT_GRID``), read when a result is created from a dose
influence matrix, i.e. by the forward dose calculation, the optimization and the sequencing:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - ``result_grid``
     - Stored quantities
   * - ``"dose_grid"`` (default)
     - On the dose grid. A result of 27 scenarios of 7 quantities on a 512 x 512 x 116 CT needs
       23 GB on the CT grid and 1.6 GB on a 3 mm dose grid. CT-grid values are computed on
       demand.
   * - ``"ct_grid"``
     - Resampled onto the CT grid when the result is created, as pyRadPlan did before the
       default changed.
   * - ``"both"``
     - Both: the stored quantities on the dose grid and a copy on the CT grid
       (``result.ct_quantities``, ``ct_beam_quantities``, ``ct_scenario_quantities``).

``result.grid`` is the grid of the stored quantities, ``result.ct_grid`` the grid of the CT the
result belongs to (``None`` for results of unknown origin, whose quantities are then taken to lie
on the CT grid) and ``result.is_on_ct_grid`` tells whether they are the same. Whatever the
setting, :meth:`~pyRadPlan.result.PlanResult.ct_quantity` returns any quantity, per-beam or
per-scenario entry on the CT grid, interpolating linearly from the stored grid (zero outside it)
where necessary; the interpolated cubes are cached on the result, within a memory limit.

.. code-block:: python

    # Dose of the optimized fluence on the dose grid (default) ...
    result = dij.compute_result(fluence)
    dose = result.physical_dose.values          # SimpleITK image on result.grid

    # ... and on the CT grid, for display or comparison with the CT
    dose_ct = result.ct_quantity("physical_dose").values

    # Explicitly for one result, independent of the setting
    result = dij.compute_result(fluence, grid="ct_grid")

    # The same result with every quantity on the CT grid
    result_ct = result.to_grid()

    # Inspect which quantities are available
    print(dij.quantities)   # e.g. ['physical_dose', 'alpha_dose', 'sqrt_beta_dose']

:meth:`~pyRadPlan.dij.Dij.compute_result_dose_grid` and
:meth:`~pyRadPlan.dij.Dij.compute_result_ct_grid` always store on the dose grid and the CT grid,
respectively.

.. _adapt_scripts_to_dose_grid_results:

.. admonition:: Adapting scripts to results on the dose grid

   Up to version 0.10, results held their quantities on the CT grid. A script that combines
   ``result.physical_dose`` with something on the CT grid has to be adapted. Most such scripts
   stop with a shape or index error, but **CT indices that happen to fit into the smaller dose
   grid silently read other voxels**, so check every place that indexes a result.

   .. list-table::
      :header-rows: 1
      :widths: 40 60

      * - The script ...
        - Use
      * - indexes the dose with ``voi.mask`` or CT indices (``ct.size``)
        - ``result.ct_quantity("physical_dose").values``
      * - computes a single quality indicator with ``voi.mask``
        - ``Mean.compute_from(quantity=result.ct_quantity("physical_dose"), mask=voi.mask)``
      * - plots the difference of two doses as an array
        - the difference of the images,
          ``result_a.physical_dose.values - result_b.physical_dose.values``, which keeps its grid
      * - should run unchanged
        - ``PYRADPLAN_RESULT_GRID=ct_grid`` or ``settings.result_grid = "ct_grid"``

   ``DVHCollection.from_structure_set``, ``QICollection.from_structure_set``, ``plot_slice`` and
   the viewers handle both grids themselves.

Plan analysis follows the grid of the quantity. :meth:`pyRadPlan.analysis.DVHCollection.from_structure_set`
and :meth:`pyRadPlan.analysis.QICollection.from_structure_set` resample the *full* structures
(not the overlap-cut ones of the optimization) onto the dose grid with nearest neighbor
(:meth:`~pyRadPlan.cst.StructureSet.on_grid`), so the dose is not interpolated, or, with
``grid="ct"``, interpolate the dose onto the CT grid and use the structures as they are. The
difference between the two is the discretization error of the dose grid.
:func:`~pyRadPlan.visualization.plot_slice` interpolates an overlay on another grid onto the
CT grid, and the matRad export writes the cubes on the CT grid, as matRad expects them.

Exports follow the stored grid as well: the DICOM RTDOSE, NIfTI, NRRD, MetaImage and NumPy
exporters write the doses of a result on the grid they are stored on (``grid="dose"``, the
default; DICOM crops them to the box that holds dose), or with ``grid="ct"`` on the CT grid
(``ct_quantity``), and the Export and Save Result dialogs offer *Export doses on the dose grid*,
ticked by default. A result stored on the CT grid, or whose CT grid is unknown, is written as it
is either way, and the matRad export always writes the CT grid.

.. code-block:: python

    from pyRadPlan import save_data

    save_data(file_name="dose.nii.gz", result=result)                              # dose grid
    save_data(file_name="dose.nii.gz", result=result, exporter_options={"grid": "ct"})
    save_data(file_name="dicom_out", format="dcm", ct=ct, result=result)           # RTDOSE on the dose grid

Imported doses can stay on their own grid as well (``grid="own"`` of the importers, *Keep dose on
its own grid* in the import dialogs) and then are results with ``ct_grid`` set to the CT grid.
The dose grid of the plan can take the grid of an imported dose, so that a recalculation lands on
the same voxels and the two can be compared voxel by voxel; see :doc:`patient_data`
(*Importing doses*). Dose engines accept a full :class:`~pyRadPlan.core.Grid` as
``pln.prop_dose_calc["dose_grid"]`` (instead of ``{"resolution": ...}``) and calculate on exactly
that grid.

The desktop GUI follows the same rule. The viewer interpolates the shown quantity onto the CT grid
(only the one on screen is converted), and *Dose grid* in its visualization options shows
the stored dose-grid values as blocks instead. The plan analysis window computes DVHs and quality
indicators on the CT grid, or on the dose grid with *Dose grid*. *Result grid* in
*Settings > Preferences > General* sets ``result_grid`` for the next start.

Dose engines
------------

The dose engine is selected via ``pln.prop_dose_calc["engine"]``. All engines inherit from a
common abstract base and implement the same interface, so switching between them requires only
one line:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Engine key
     - Description
   * - ``"SVDPB"``
     - SVD-accelerated pencil beam (photons). Improved lateral scatter modelling.
   * - ``"CCC"``
     - Collapsed cone convolution/superposition (photons, Ahnesjo 1989), ported from matRad.
       Transports the TERMA of each bixel with a polyenergetic water kernel scaled by the
       electron density, so it models heterogeneities better than the pencil beam (see
       :ref:`concept_ccc_kernel`). The absolute dose is normalized to the SVD pencil beam depth
       dose of the machine. TERMA and transport use Array API operations only and run on the
       configured array backend (NumPy, CuPy, PyTorch; with JAX they run in NumPy on the
       host); forward calculations transport each beam once (``beam_forward``). Field shape beamlets (e.g. sequenced plans) are
       supported: the mask convolved with the penumbra gives the lateral TERMA fluence.
   * - ``"HongPB"``
     - Hong's particle pencil-beam model. Reference implementation for protons/ions.
   * - ``"FRED"``
     - `FRED <https://www.fred-mc.org>`_ Monte Carlo engine (requires FRED installation).
       Validated for protons only; ion calculations warn that their doses do not yet
       reproduce the reference.
   * - ``"AIBeamlet"``
     - AI beamlet engine: a trained model predicts each beamlet's dose (see
       :ref:`concept_ai_dose_calculation`). Research feature.

.. code-block:: python

    pln.prop_dose_calc = {"engine": "HongPB"}
    dij = calc_dose_influence(ct, cst, stf, pln)

.. _lateral-tail-sampling:

Lateral cut-off and tail sampling (particles)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A pencil beam is laterally unbounded, so the particle pencil beam engines limit the voxels
they compute per beamlet. ``dosimetric_lateral_cutoff`` sets the level of a lateral radius
and ``cut_off_method`` how the level is measured and what happens beyond the radius.

By default (``"integral"``) the engines cut the lateral profile off and scale the
remaining dose with one compensation factor per energy. The factor restores the dose of a
single beamlet on average, but the dose of a plan still depends on the cut-off, since the
missing tails of neighbouring beamlets add up differently for every field size.

The ``_tail_sampling`` methods remove this dependence. Every voxel within the radius is
computed as before. Beyond it, a voxel is kept with a probability that follows the lateral
fall-off of the dose, and a kept voxel is weighted with the inverse of that probability. The
expected dose of every voxel is therefore the dose without any cut-off, at the price of
statistical noise in the low-dose tail, which averages out over the beamlets of a plan. The
decision uses only the radial distance and the depth of a voxel, so rejected voxels are
never evaluated.

.. code-block:: python

    pln.prop_dose_calc = {
        "engine": "HongPB",
        "cut_off_method": "relative_tail_sampling",
    }
    dij = calc_dose_influence(ct, cst, stf, pln)

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - ``cut_off_method``
     - Meaning
   * - ``"integral"``
     - The radius encloses the fraction ``dosimetric_lateral_cutoff`` of the lateral dose
       integral. The dose beyond is cut off and compensated.
   * - ``"relative"``
     - The radius ends where the dose has dropped to ``1 - dosimetric_lateral_cutoff`` of
       its lateral maximum. The dose beyond is cut off and compensated.
   * - ``"integral_tail_sampling"``
     - The radius of ``"integral"``; the dose beyond is sampled.
   * - ``"relative_tail_sampling"``
     - The radius of ``"relative"``; the dose beyond is sampled.

Without an explicit ``dosimetric_lateral_cutoff`` the level is 99.5 % for the two methods
that cut the dose off and 98 % for the sampling methods, which do not lose the dose beyond
the radius. For ions, ``"relative_tail_sampling"`` gave the smallest matrices at the accuracy
of an uncut calculation in our tests; for VHEE, whose double Gaussian has a strong halo,
``"integral_tail_sampling"`` is the less noisy choice.

Both radii are the same for a single Gaussian. With a halo (double Gaussian), the relative
radius follows the narrow component and gives the smaller matrix, while the integral radius
reaches into the halo. With sampling, a larger radius lowers the noise and enlarges the
matrix.

Two more settings apply to the sampling methods. ``tail_sampling_min_probability`` sets
where the sampled tail ends: the dose beyond that radius is added to the sampled tail, so a
larger value computes fewer voxels but moves the far tail inwards. ``tail_sampling_seed``
seeds the random sequence; the same seed reproduces the same matrix.

A sampled matrix is a random realisation: single entries in the tail differ from the exact
dose, and two seeds give two different matrices. Quantities derived from the dose (LET,
biological quantities, range scenarios) use the same samples and weights.

.. _concept_ccc_kernel:

Collapsed cone kernel and energy spectrum
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``"CCC"`` engine builds its kernel for each beam energy from two inputs: a database of
monoenergetic energy deposition kernels in water and the photon energy spectrum of the beam.
The database shipped with pyRadPlan (``data/kernels/photons_collapsedCone_kernelDatabase_water.mat``,
:func:`~pyRadPlan.machines.photons.load_kernel_database`) holds kernels for 18 energies between
0.1 and 25 MeV computed with EGSnrc/EDKnrc, and the mass attenuation coefficients of water. The
kernels are combined with the fraction of the TERMA that each spectral bin carries
(:func:`~pyRadPlan.machines.photons.combine_collapsed_cone_kernels`) and the polyenergetic
kernel is fitted per polar bin
(:func:`~pyRadPlan.machines.photons.get_collapsed_cone_kernel`), starting at half the smallest
voxel size of the dose grid. The fit is cached, so repeated dose calculations do not repeat it.

The spectrum is that of the machine for the beam energy
(:attr:`~pyRadPlan.machines.PhotonLINAC.energy_spectra`, read from ``data.energySpectrum`` of a
matRad machine file; the Generic machine carries the 6 MV spectrum of Mohan et al.,
Med. Phys. 12, 592 (1985)), unless the plan gives one in ``energy_spectrum``, as a dictionary
with the bin energies ``energy`` in MeV and the relative ``fluence``, or as the path of an
EGSnrc spectrum file (:func:`pyRadPlan.io.read_egsnrc_spectrum`). Without a spectrum the engine
refuses the calculation. A warning reports spectra with more than 1 % of their TERMA outside of
the energy range of the database.

The kernel and the cones are configured in ``kernel_settings``; fields that are not given keep
their default and unknown fields are ignored with a warning:

.. code-block:: python

    pln.prop_dose_calc = {
        "engine": "CCC",
        "kernel_settings": {
            "num_polar_angles": 12,        # divides the 48 cones of the database
            "num_azimuthal_angles": 8,
            "num_scatter_exponentials": 1,
            "scatter_fit_radius": 200.0,   # mm
            "tilt": "beam",                # or "ray"
            "database": None,              # or the path of another database
        },
        "energy_spectrum": None,           # or {"energy": [...], "fluence": [...]}
    }

Primary photon fluence in bixel-based calculation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A photon machine stores the primary fluence profile of its open field, normalized to 1 on the
central axis. It rises slightly away from the axis for flattened beams and falls off strongly for
flattening-filter-free (FFF) beams. In bixel-based calculation (the dose influence matrix), the
``"SVDPB"`` engine's ``bixel_primary_fluence`` decides how this profile enters each bixel:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Value
     - Bixel fluence
   * - ``"weighted"``
     - The default. A uniform bixel scaled by the mean primary fluence across it: the
       right fluence per bixel at the cost of a single kernel convolution per beam, but
       without the fluence gradient across the bixel.
   * - ``"uniform"``
     - Unit fluence. Every bixel is computed with the same kernel convolution and the primary
       fluence is ignored, so the bixel weights are not what the machine delivers: accounting
       for the primary fluence is up to you. Sequencing such a dose influence matrix logs a
       warning.
   * - ``"convolved"``
     - The primary fluence across the bixel convolved with the kernel, including its gradient
       across the bixel. The kernel convolution is repeated for every bixel, which makes the
       calculation slower.

.. code-block:: python

    pln.prop_dose_calc = {"engine": "SVDPB", "bixel_primary_fluence": "convolved"}

With ``"weighted"`` and ``"convolved"`` the bixel weights are relative machine weights, so an
optimized fluence can be sequenced directly. Field-based calculation (MLC shapes) always
convolves the primary fluence, and ``force_uniform_fluence=True`` replaces it by a uniform
fluence in all cases. The dose influence matrix records which model was used in
``dij.primary_fluence``. The former switch ``use_custom_primary_photon_fluence`` is
deprecated: ``True`` corresponds to ``"convolved"``, ``False`` to ``"uniform"``.

.. _concept_ai_dose_calculation:

AI-based dose calculation
-------------------------

The ``"AIBeamlet"`` engine replaces the analytical kernel with a trained model: for every
beamlet it samples the CT on a beamlet-local grid, lets the model predict the dose cuboid and
interpolates that cuboid onto the dose grid. Everything around it -- steering, the ``Dij``, the
optimization -- is unchanged, so switching engines is one line plus the model to use:

.. code-block:: python

    pln.prop_dose_calc = {
        "engine": "AIBeamlet",
        "model": "DKFZ-RadOpt/pyRadPlan-dosecalc-Det-proton-lung",
    }
    dij = calc_dose_influence(ct, cst, stf, pln)

.. warning::

   AI dose calculation is a **research feature and not intended for clinical use**. A model is
   valid only for the anatomy, radiation mode and machine it was trained on; used outside that
   domain it may be confidently wrong, and pyRadPlan cannot detect this for you. Verify
   predicted dose against an established engine before drawing conclusions from it.

Models and how they are found
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Models are addressed as ``"<org>/<model>"`` and resolved by
:ref:`concept_ai_modelhub`: a copy under ``settings.ai.modelhub_local_models_dir`` (or in the
HuggingFace cache) is used, otherwise the model is downloaded on first use. A model folder you
placed there yourself is used as it is and never refreshed from the Hub. A downloaded one is
refreshed from the Hub when the Hub is reachable and no ``revision`` pins it, and used as it is
offline. :func:`~pyRadPlan.ai.modelhub.list_local_models` reports what is already available
offline.

Loading a model runs the Python code shipped with it, so the engine applies the same rule as
:func:`~pyRadPlan.ai.modelhub.load_model`, described under :ref:`modelhub_trust`: a folder you
placed yourself runs as it is, while downloaded code runs only once you trust it -- with
``pyRadPlan.ai.modelhub.trust_model("<org>/<model>")``, which records a hash of the code, or for
every download with ``settings.ai.modelhub_trust_remote_code = True`` (environment variable
``PYRADPLAN_AI_MODELHUB_TRUST_REMOTE_CODE=1``). Changed code is refused until you trust it again.
A plan cannot grant trust by itself.

The engine reads the repository's ``model_config.json`` and adapts to what it declares, so
pyRadPlan carries no per-model code. All fields are optional except ``grid_parameters``; how a
model author fills them in is described under :ref:`model_repository_contract`:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Declaration
     - Effect
   * - ``metadata.dose_calc.grid_parameters`` (``spacing``, ``lateral_range``,
       ``depth_offset_start``, ``depth_range``, all in mm)
     - Required. The sampling grid of every beamlet, see below. A missing or invalid entry makes
       the calculation fail with a validation error.
   * - ``metadata.dose_calc.quantities``
     - The quantities the model predicts, e.g. ``physical_dose``, ``physical_dose_var``,
       ``let_dose``; each gets its own influence matrix in the ``Dij``. Defaults to
       ``["physical_dose"]``. List ``physical_dose`` first: it decides which voxels a beamlet
       stores.
   * - ``metadata.training.modality`` (older models: ``metadata.dose_calc.radiation_mode``)
     - The radiation mode the model was trained for. A plan using another mode is reported by
       ``AIBeamletEngine.is_available`` and makes the calculation
       raise a ``ValueError``.
   * - ``metadata.dose_calc.energy_range_mev``
     - ``[min, max]`` in MeV. Energies of the steering information outside it log a warning; the
       calculation runs.
   * - ``metadata.dose_calc.trained_machine``
     - Name of the machine the model was trained on. Another machine in the plan logs a
       warning; the calculation runs.
   * - ``metadata.requirements``
     - Packages the model's code needs (``torch``, ``onnxruntime``, ...). If one is not
       installed, ``AIBeamletEngine.is_available`` reports the engine
       unavailable for a plan naming this model. The engine itself requires no particular ML
       framework.
   * - ``metadata.task``
     - ``"dose_calc"``. Only used to filter model lists, e.g. for the suggestions of the GUI's
       engine configuration dialog; a model that declares a ``metadata.dose_calc`` section is
       suggested as well.

The sampling grid
^^^^^^^^^^^^^^^^^

For every ray, the engine builds a regular grid of cell centers in the beamlet's own frame: a
cuboid aligned with the beamlet, whose depth axis follows the ray from the source through the
beamlet's target point and whose lateral axes are the beam's lateral axes (the BEV ``x`` and
``z`` axes, rotated about the source point with the ray). All beamlets of a ray share it.

* ``spacing`` is the isotropic cell size along all three axes.
* ``lateral_range`` is the total width of the cuboid along each of the two lateral axes. It is
  centered on the ray, so the lateral extent is ``±lateral_range / 2``.
* ``depth_offset_start`` and ``depth_range`` place the cuboid along the ray. Depth is measured
  relative to the isocenter plane (the plane through the isocenter perpendicular to the beam
  axis; the source-to-point distance along the ray minus the SAD), positive away from the
  source. The cuboid starts at ``depth_offset_start`` (negative values start upstream of the
  isocenter plane) and ends at ``depth_offset_start + depth_range``.
* The cuboid has ``ceil(depth_range / spacing)`` samples along the depth axis and
  ``ceil(lateral_range / spacing)`` along each lateral axis.

The engine samples the CT at these points by linear interpolation (``-1000`` HU outside the
CT) and hands the model the cuboid with the axis order ``(depth, lateral, lateral)``. The model
returns each quantity for the same grid, as an array of shape ``(batch, depth, lateral,
lateral)`` with one entry per beamlet energy. The engine interpolates these cuboids linearly
onto the dose grid voxels selected for the calculation; voxels outside the cuboid receive
nothing, and values at or below the ``dose_threshold`` parameter (see below) are not stored.

Engine parameters
^^^^^^^^^^^^^^^^^

Besides the usual dose engine parameters, ``pln.prop_dose_calc`` accepts:

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Parameter
     - Default
     - Meaning
   * - ``model``
     - ``None``
     - The model as ``"<org>/<model>"``. Required; a calculation without one raises a
       ``ValueError``.
   * - ``max_batch_size``
     - ``32``
     - Maximum number of beamlets (energies) per model call. A ray with more beamlets is split
       into calls of this size, which bounds the model's memory use; ``None`` predicts a whole
       ray at once.
   * - ``ensemble_size``
     - ``None``
     - Number of ensemble members per prediction, for models that sample an ensemble. It is
       passed to the model's preprocessor as ``config["ensemble_size"]``, so it only has an
       effect on a model whose preprocessor reads it; ``None`` keeps the model's own setting.
   * - ``dose_threshold``
     - ``1e-7``
     - Predicted dose at or below which a voxel is not stored in the influence matrix, in the
       unit of the model's ``physical_dose`` output. Raising it makes the ``Dij`` sparser.

Scenarios
^^^^^^^^^

Only setup scenarios are supported: each setup shift is computed as its own beam geometry. The
model has no input for a range error, and only one CT phase is sampled per calculation, so a
scenario set that varies the range or the CT phase is refused with a ``ValueError``.

Availability
~~~~~~~~~~~~

The engine is offered in :func:`~pyRadPlan.dose.engines.get_available_engines` and in the
GUI's engine list without a model on disk, so a model can be picked at all. It reports itself
unavailable when the plan names a model that is already on disk and cannot be used -- trained
for another modality, or its declared packages are not installed -- or names a model that is
not an ``"<org>/<model>"`` id. Where nothing could be downloaded because ``huggingface_hub``
is not installed, as in the web version, it is offered only with a usable model on disk. The
reason is part of the answer:

.. code-block:: python

    from pyRadPlan.dose.engines import AIBeamletEngine

    available, reason = AIBeamletEngine.is_available(pln, machine=None)
    # e.g. (False, "Model '<org>/<model>' was trained for 'VHEE', but the plan uses 'protons'.")

This check only consults the file system and never contacts the hub. A model that is not on
disk is resolved -- and downloaded, unless ``PYRADPLAN_AI_MODELHUB_OFFLINE=1`` -- only when a
calculation runs; if it cannot be found, that calculation fails with an error naming the model.
The suggestions in the GUI's engine configuration dialog do list the models of the configured
hub organization.

Devices and backends
~~~~~~~~~~~~~~~~~~~~

The engine's arrays follow ``settings.xp`` like every other engine, and the model is loaded onto
the device those arrays live on, so no data crosses devices per beamlet. Choosing the array
backend the model's framework uses (``settings.xp.preferred_gpu_array_backend = "torch"`` for a
torch model) additionally avoids a conversion per ray. Without a device of its own -- NumPy, for
instance -- the model is placed on ``PYRADPLAN_AI_MODELHUB_DEVICE`` (default ``cpu``).

A runnable end-to-end plan is in the
:doc:`AI dose calculation tutorial </tutorials/examples/ai_dosecalc>`.

Backend-agnostic computation
-----------------------------

Dose engine and quantity code use the
`Python Array API standard <https://data-apis.org/array-api/latest/>`_ where practical. The
preferred compute backend is the ``xp`` sub-configuration of the global
:data:`pyRadPlan.settings` and can be set via environment variables
(``PYRADPLAN_XP_PREFER_GPU``, ``PYRADPLAN_XP_PREFERRED_GPU_ARRAY_BACKEND``), a ``.env`` file, or
at runtime:

.. code-block:: python

    from pyRadPlan import settings

    settings.xp.prefer_gpu = True
    settings.xp.preferred_gpu_array_backend = "cupy"
    dij = calc_dose_influence(ct, cst, stf, pln)

The ``Dij`` object can also convert its influence matrices explicitly with
``dij.to_namespace("cupy")`` or another supported namespace.

.. _jit-compiled-kernels:

Jit-compiled kernels
~~~~~~~~~~~~~~~~~~~~

A handful of hot-path computations (currently in the Siddon ray tracer and the lateral tail sampling) are written once
as plain Array API code and additionally wrapped in
:func:`pyRadPlan.core.xp_utils.jittable`. This decorator gives such a kernel jit-compiled
execution paths per backend — a `numba <https://numba.pydata.org>`_ implementation for
NumPy, or the backend's own tracer (``jax.jit``, ``torch.compile``) for backends where the
kernel is written in a jit-traceable, static-shape style — while still falling back to the
plain implementation everywhere else, and whenever a compiled path is unavailable or fails.

Which backends actually take the jit-compiled path is controlled by
``settings.xp.jit_backends``, a comma-separated list (``PYRADPLAN_XP_JIT_BACKENDS``,
default ``"numpy,jax"``):

.. code-block:: python

    from pyRadPlan import settings

    settings.xp.jit_backends = "numpy,jax,torch"   # also let torch.compile try
    settings.xp.jit_backends = ""                  # disable jitting everywhere

The NumPy path requires the ``[numba]`` extra (``pip install "pyRadPlan[numba]"``); without
it, NumPy silently runs the plain implementation. If a backend's jit fails to compile or
raises on its first execution (this can happen with ``torch.compile`` when the platform's
Triton install is missing or incompatible), pyRadPlan emits a ``RuntimeWarning`` once and
continues with the plain implementation for the remainder of the run — jitting is always a
performance option, never a correctness requirement.

Multi-scenario support
-----------------------

When the plan carries an uncertainty scenario model (``pln.scenarios``, see
:ref:`concept_uncertainty`), ``calc_dose_influence`` resolves it into a
:class:`~pyRadPlan.scenarios.ScenarioSet`, checks the set against the engine's
``supported_uncertainties`` and returns a ``Dij`` whose quantity matrices are flat object-array
containers with one influence matrix per computed scenario, addressed by the scenario's flat
index (``dij.scenarios`` records the set). Scenarios sharing CT phase and setup shift share the
ray tracing; the range perturbation is applied per scenario. The quantities evaluate every
scenario of the set and the optimization problem aggregates over them.
