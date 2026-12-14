.. _concept_quantities:

Quantity System
===============

Radiotherapy optimization requires more than just physical dose. RBE-weighted dose, biological
effect, and LET-weighted dose all depend on combinations of raw dose matrices stored in the
:class:`~pyRadPlan.dij.Dij` object. pyRadPlan's *quantity system* manages these dependencies
automatically, resolving which matrices need to be combined and caching intermediate results.

Motivation
----------

Consider RBE-weighted dose in the LQ model:

.. math::

    d_\text{RBE} = \frac{-\alpha_x + \sqrt{\alpha_x^2 + 4\beta_x \cdot E}}{2\beta_x}

where :math:`E = \alpha \cdot w + \beta \cdot w^2` is the biological effect and
:math:`\alpha`, :math:`\beta` are dose-influence matrices stored inside ``dij``. Computing
this by hand for every optimizer iteration — including correct gradient propagation — is
error-prone and backend-specific. The quantity system handles all of this transparently.

Available quantities
--------------------

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Class
     - Identifier
     - Description
   * - :class:`~pyRadPlan.quantities.Dose`
     - ``"physical_dose"``
     - Physical absorbed dose in Gy.
   * - :class:`~pyRadPlan.quantities.DoseWeightedLET`
     - ``"let"``
     - Dose-averaged LET, derived from LET-weighted dose and physical dose.
   * - :class:`~pyRadPlan.quantities.LETxDose`
     - ``"let_dose"``
     - LET-weighted dose matrix.
   * - :class:`~pyRadPlan.quantities.AlphaDose`
     - ``"alpha_dose"``
     - Alpha-weighted dose for LQ model.
   * - :class:`~pyRadPlan.quantities.SqrtBetaDose`
     - ``"sqrt_beta_dose"``
     - Square-root-beta-weighted dose for LQ model.
   * - :class:`~pyRadPlan.quantities.Effect`
     - ``"effect"``
     - Biological effect :math:`E = \alpha D + \beta D^2` (LQ model).
   * - :class:`~pyRadPlan.quantities.RBExDose`
     - ``"rbe_x_dose"``
     - RBE-weighted dose in Gy(RBE). Derived from ``effect``, ``alpha_dose``,
       ``sqrt_beta_dose``.
   * - :class:`~pyRadPlan.quantities.LinearPOLO`
     - ``"linear_polo"``
     - Linear predictor :math:`\eta` of the POLO model, before the sigmoid. Voxels below
       the model's dose threshold are returned as ``-inf``. See :ref:`polo_model`.
   * - :class:`~pyRadPlan.quantities.POLO`
     - ``"polo"``
     - Probability of lesion origin per voxel of the dose grid, volume-corrected from the
       voxel size the model was fitted on. Derived from ``physical_dose`` and ``let_dose``, evaluated on the course
       dose (``num_of_fractions`` times the per-fraction dose). Fitted on conventional
       fractionation (1.8-2 Gy per fraction); there is no correction for fraction size.
       See :ref:`polo_model`.

.. _polo_model:

The POLO model
~~~~~~~~~~~~~~

The probability of lesion origin (POLO) estimates, per voxel, how likely a late
contrast-enhancing brain lesion is to originate there after proton therapy. It is a
logistic model of the course dose, the dose-averaged LET and whether the voxel lies in
the periventricular region (the structure named by ``risk_voi_name``, by default
``"Ventricles_4mm"``), fitted on low-grade glioma patients by Bahn et al., Int. J.
Radiat. Oncol. Biol. Phys. 107 (2020) 571
(`doi:10.1016/j.ijrobp.2020.03.013 <https://doi.org/10.1016/j.ijrobp.2020.03.013>`_).
``linear_polo`` is the model's linear predictor :math:`\eta`. ``polo`` is the probability
:math:`p = 1 / (1 + e^{-\eta})`, corrected for the voxel size of the dose grid as
:math:`1 - (1 - p)^k`, where :math:`k` is the ratio of the dose grid voxel volume to the
voxel volume of the fit (1.08 mm³). Objectives on both are listed in
:ref:`concept_optimization`.

Selecting a quantity for optimization
--------------------------------------

Objectives reference a quantity by identifier. The identifier is resolved against the
quantity registry and the available matrices in ``dij``:

.. code-block:: python

    from pyRadPlan.optimization.objectives import SquaredDeviation

    # Optimize on physical dose (default)
    obj = SquaredDeviation(priority=1000, d_ref=60.0, quantity="physical_dose")

    # Optimize on RBE-weighted dose (requires alpha_dose and sqrt_beta_dose in dij)
    obj = SquaredDeviation(priority=1000, d_ref=60.0, quantity="rbe_x_dose")

Resolution modes
----------------

Each :class:`~pyRadPlan.quantities.FluenceDependentQuantity` checks whether its corresponding
matrix is already present in ``dij`` (``"direct"`` mode) or must be derived from other
quantities (``"indirect"`` mode):

**Direct mode**
    The quantity matrix (e.g. ``dij.physical_dose``) exists and can be multiplied by the
    fluence vector directly. Fastest path.

**Indirect mode**
    The quantity is not pre-computed but can be derived from other available matrices
    (e.g. ``rbe_x_dose`` is computed from ``alpha_dose``, ``sqrt_beta_dose``, and reference
    tissue parameters α\ :sub:`x` / β\ :sub:`x`). The resolver chains quantity computations
    in the correct dependency order.

The QuantityResolver
--------------------

:class:`~pyRadPlan.quantities.QuantityResolver` is the component that binds a set of
quantities to a specific ``dij``. During optimization, the planning problem instantiates a
resolver and calls it by identifier:

.. code-block:: python

    from pyRadPlan.quantities import QuantityResolver

    resolver = QuantityResolver(dij)

    # Compute physical dose for a given fluence vector
    dose = resolver.get("physical_dose")(fluence)

    # Compute RBE-weighted dose (resolver handles the dependency chain automatically)
    rbe_dose = resolver.get("rbe_x_dose")(fluence)

Gradients and the Array API
-----------------------------

Quantity objects also expose ``compute_chain_derivative()`` for propagating derivatives back
to the fluence vector. Both forward evaluation and derivative propagation follow the Python
Array API standard, so operations can run on NumPy, CuPy, or PyTorch arrays depending on the
configured backend and installed optional dependencies.

Adding custom quantities
------------------------

New quantities can be added by subclassing
:class:`~pyRadPlan.quantities.FluenceDependentQuantity` and registering the class in the
``pyRadPlan.quantities.QUANTITIES`` dictionary. A custom quantity must implement the
single-scenario forward calculation and chain derivative methods used by the optimization
problem; use the existing quantity classes in ``pyRadPlan/quantities`` as templates.
