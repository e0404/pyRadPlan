.. _concept_gamma_analysis:

Gamma index analysis
====================

The gamma index (Low et al. 1998) compares two dose distributions by combining a dose
difference criterion with a distance-to-agreement (DTA) criterion. It is used to compare
dose engines (e.g. a pencil-beam engine against Monte Carlo), a recalculated dose against a
reference, or a measurement against a calculation. pyRadPlan computes the full 3D gamma index
with :func:`~pyRadPlan.analysis.gamma_index`, which returns a
:class:`~pyRadPlan.analysis.GammaResult`.

Definition
----------

For every voxel :math:`\vec{r}` of the *reference* distribution :math:`D_r` that lies above
the dose threshold, the gamma index is the smallest combined deviation found in the
*evaluated* distribution :math:`D_e`:

.. math::

    \gamma(\vec{r}) = \min_{\vec{s}} \sqrt{\frac{|\vec{s}|^2}{\Delta d^2}
    + \frac{\left(D_e(\vec{r} + \vec{s}) - D_r(\vec{r})\right)^2}{\Delta D^2}}

with the DTA criterion :math:`\Delta d` in mm and the dose difference criterion
:math:`\Delta D`. A voxel *passes* if :math:`\gamma \le 1`; the *pass rate* is the
percentage of evaluated voxels that pass.

- **Global** (default): :math:`\Delta D` is ``dose_diff`` percent of the normalization dose,
  which is the maximum of the reference unless ``normalization_dose`` is given (e.g. the
  prescribed dose).
- **Local** (``local=True``): :math:`\Delta D` is ``dose_diff`` percent of the reference dose
  in each voxel, which is stricter in low-dose regions.

In both cases, ``threshold`` is a percentage of the normalization dose: only reference voxels
with at least this dose are evaluated, all others are ``NaN`` in the result.

Note that the gamma index is not symmetric: the reference voxels are evaluated, and the
evaluated distribution is searched around them. Swapping the two generally gives a different
result.

Computing the gamma index
-------------------------

:func:`~pyRadPlan.analysis.gamma_index` takes the two doses as SimpleITK images or as 3D
arrays. Images carry their voxel size and position, so nothing else is needed:

.. code-block:: python

    from pyRadPlan.analysis import gamma_index

    reference = result_pb.physical_dose.values    # sitk.Image
    evaluated = result_mc.physical_dose.values    # sitk.Image

    gamma = gamma_index(
        reference,
        evaluated,
        dta=3.0,          # mm
        dose_diff=3.0,    # % of the reference maximum (global)
        threshold=10.0,   # % of the reference maximum
    )

    print(gamma.criteria_label())   # 3 % / 3 mm (global, 10 % threshold)
    print(f"{gamma.pass_rate():.1f} %")
    gamma_image = gamma.image()     # the gamma map as an image with the reference's geometry

The defaults are 3 % / 3 mm (global) with a 10 % threshold. For images, the gamma map is in
SimpleITK's (z, y, x) array order, and ``gamma.image()`` returns it as an image, e.g. to save
or overlay it.

Arrays need the voxel size of the reference in mm *along the array axes*. SimpleITK arrays are
ordered (z, y, x), so the image spacing, which SimpleITK gives as (x, y, z), is reversed:

.. code-block:: python

    gamma = gamma_index(
        sitk.GetArrayFromImage(reference),
        sitk.GetArrayFromImage(evaluated),
        reference.GetSpacing()[::-1],
    )

Parameters
~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Parameter
     - Description
   * - ``reference``, ``evaluated``
     - SimpleITK images or 3D dose cubes. Any array namespace supported by
       ``array_api_compat`` works (numpy, cupy, torch); the gamma map is returned in the same
       namespace and on the same device. ``NaN`` doses are treated as zero. An evaluated image
       needs a reference image.
   * - ``resolution``
     - Voxel size of ``reference`` in mm along the three array axes. Required for arrays;
       taken from a reference image.
   * - ``dta``
     - Distance-to-agreement criterion in mm (default 3).
   * - ``dose_diff``
     - Dose difference criterion in percent (default 3), of the normalization dose (global)
       or of the local reference dose (``local=True``).
   * - ``threshold``
     - Only reference voxels with at least this percentage of the normalization dose are
       evaluated (default 10).
   * - ``local``
     - Use the local instead of the global dose difference criterion.
   * - ``normalization_dose``
     - Dose that the global dose difference and the threshold are relative to, e.g. the
       prescription. Defaults to the maximum of the reference.
   * - ``max_gamma``
     - Search radius in units of ``dta`` (default 2, at least 1). Gamma values up to ``max_gamma`` are
       exact; larger values are only upper bounds.
   * - ``interp_fraction``
     - The search step is ``dta / interp_fraction`` (default 10, as in pymedphys).
   * - ``evaluated_resolution``
     - Voxel size of ``evaluated`` in mm, if it lies on a different grid than the reference.
   * - ``evaluated_offset``
     - Position of the first evaluated voxel relative to the first reference voxel in mm,
       along the array axes (default ``(0, 0, 0)``).
   * - ``cst``
     - Structures to report the gamma index for: a :class:`~pyRadPlan.cst.StructureSet`, or a
       mapping of structure name to mask array on the reference grid. Optional.

The result
~~~~~~~~~~

:class:`~pyRadPlan.analysis.GammaResult` holds the gamma map together with the criteria it
was computed with:

- ``gamma`` — gamma index per reference voxel, ``NaN`` where the voxel was not evaluated.
- ``evaluated`` — boolean mask of the evaluated voxels.
- ``values(mask=None)`` — gamma values of the evaluated voxels (within ``mask``) as a numpy
  array, e.g. for a histogram.
- ``pass_rate(mask=None)`` — percentage of evaluated voxels (within ``mask``) with
  :math:`\gamma \le 1`; ``NaN`` if no voxel is evaluated there.
- ``criteria_label()`` — a short description such as ``"3 % / 3 mm (global, 10 % threshold)"``.
- ``dta``, ``dose_diff``, ``threshold``, ``local``, ``max_gamma``, ``normalization_dose`` —
  the criteria used.
- ``voi_masks``, ``voi_pass_rates()``, ``voi_values()`` — the structure masks given as
  ``cst``, and the pass rate and the gamma values of each structure.
- ``image(reference=None)`` — the gamma map as a SimpleITK image, with the geometry of the
  reference image it was computed from (stored in ``geometry``) or of ``reference``.

Gamma per structure
~~~~~~~~~~~~~~~~~~~

Pass the structure set as ``cst`` to get the gamma index separated by structure. Its masks
are SimpleITK images, whose arrays share the (z, y, x) order of the dose arrays above; a
mask that does not have the reference's shape raises a ``ValueError``.

.. code-block:: python

    gamma = gamma_index(
        sitk.GetArrayFromImage(reference),
        sitk.GetArrayFromImage(evaluated),
        reference.GetSpacing()[::-1],
        cst=cst,
    )

    for name, rate in gamma.voi_pass_rates().items():
        print(f"{name}: {rate:.1f} %")      # NaN for structures without evaluated voxels

    target_gamma = gamma.voi_values()["PTV"]  # gamma values of the evaluated PTV voxels

Instead of a structure set, ``cst`` can be a mapping of name to mask array, e.g.
``{"high dose": dose > 50}``. Without ``cst``, ``pass_rate(mask)`` and ``values(mask)``
evaluate any single mask.

Distributions on different grids
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The evaluated distribution does not need to share the reference grid; it is interpolated at
the reference voxel positions, and reference voxels outside the evaluated grid are not
evaluated. Images are placed by their origin and spacing, so a Monte Carlo dose on its own grid
can be passed as it is; both images need the same direction. For arrays, give the evaluated
voxel size and the offset of its first voxel:

.. code-block:: python

    gamma = gamma_index(
        reference_array,                # 2 mm grid
        evaluated_array,                # 3 mm grid
        resolution=(2.0, 2.0, 2.0),
        evaluated_resolution=(3.0, 3.0, 3.0),
        evaluated_offset=(1.0, 1.0, 1.0),
    )

If both arrays are on the same grid (no ``evaluated_resolution`` or ``evaluated_offset``),
they must have the same shape.

How the search works
--------------------

The evaluated dose is trilinearly interpolated, so shifts smaller than a voxel are found. The
shifts :math:`\vec{s}` lie on spheres ``dta / interp_fraction`` apart around each reference
voxel, up to a radius of ``max_gamma * dta``, following Wendling et al. (2007) as in
`pymedphys <https://docs.pymedphys.com>`_. The spheres are searched from the inside out, and a
voxel drops out of the search as soon as no farther shift can lower its gamma, so passing
voxels are cheap. Points outside the evaluated grid are never used as a match.

The work is split into chunks of bounded size, so memory use stays limited also for large
cubes, and runs on the GPU when cupy or torch arrays on a GPU are passed.

Trade-offs:

- A larger ``interp_fraction`` finds the minimum more exactly but takes longer.
- A larger ``max_gamma`` gives exact values over a wider range (relevant for the mean and the
  maximum gamma, not for the pass rate) but takes longer for failing voxels.

Gamma analysis in the GUI
-------------------------

The plan analysis window has a **Gamma Analysis** tab next to **DVH / QI**. In the main GUI
it opens with **Analyze plan** in the viewer, with the quantities of the loaded results, the CT
and the structures.

- **Distributions**: choose the reference and the evaluated quantity, e.g. the physical doses
  of two results.
- **Criteria**: DTA, dose difference, dose threshold, global or local normalization, the dose
  the criteria are relative to (the reference maximum or a custom dose such as the
  prescription), and the search step (``DTA / interp_fraction``).
- **Compute** runs :func:`~pyRadPlan.analysis.gamma_index` and shows the overall pass rate.
  Controls changed after the computation are framed until the result is recomputed. The status
  line warns when the two quantities have different units, and when the voxel size is unknown
  (1 mm is assumed then).
- The **viewer** shows the gamma map over the CT with the structure contours (navy to white
  for passing voxels, yellow to red for :math:`\gamma > 1`), or the dose difference evaluated
  minus reference (red where the evaluated dose is higher, blue where it is lower).
  **Recenter** goes to the slice with the most evaluated voxels.
- The **histogram** shows the distribution of the gamma values, and the **table** lists pass
  rate, mean and maximum gamma and the number of evaluated voxels for all evaluated voxels and
  per structure. Selecting a row restricts the histogram to it; its checkbox toggles the
  structure's contour.

From a script, :func:`~pyRadPlan.gui.analysis_viewer` opens the same window. Pass the doses
to compare as a mapping and, optionally, a gamma result computed beforehand; the window then
opens on the gamma tab and shows it:

.. code-block:: python

    from pyRadPlan.gui import analysis_viewer

    analysis_viewer(
        cst,
        {"MC/physical_dose": dose_mc, "pencil beam/physical_dose": dose_pb},
        gamma=gamma,
        gamma_quantities=("pencil beam/physical_dose", "MC/physical_dose"),
    )

``gamma_quantities`` names the reference and the evaluated quantity of ``gamma`` (default:
the first two quantities). Keys of the form ``"<result>/<quantity>"`` are shown as e.g.
"dose (MC)" in Gy. For SimpleITK images the voxel size is taken from the images; for plain
numpy arrays pass it as ``resolution={"x": ..., "y": ..., "z": ...}`` in mm.

The example ``examples/mc_fred.py`` compares the FRED Monte Carlo engine with the pencil-beam
engine in this way.

References
----------

- D. A. Low, W. B. Harms, S. Mutic, J. A. Purdy, "A technique for the quantitative evaluation
  of dose distributions", *Med. Phys.* 25(5), 656–661 (1998).
- M. Wendling et al., "A fast algorithm for gamma evaluation in 3D", *Med. Phys.* 34(5),
  1647–1654 (2007).
