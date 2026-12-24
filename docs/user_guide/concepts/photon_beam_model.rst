.. _photon_beam_model:

Photon beam models
==================

A photon machine (:class:`~pyRadPlan.machines.photons.PhotonLINAC`) holds one
:class:`~pyRadPlan.machines.photons.PhotonBeamModel` per beam quality in ``beam_models``, keyed
by the nominal energy [MV]:

``pb_kernel``
    The singular value decomposed pencil beam kernels of the SVD pencil beam engine.
``spectra``
    Fluence spectra by id, e.g. ``total``, ``primary``, ``extraFocal`` and
    ``electronContamination``.
``source_models``
    Virtual source models of the treatment head by type: ``tacke`` (a single focal spot) and
    ``twoSource`` (focal and extra-focal source).
``has_flattening_filter``
    False for a flattening filter free beam.

The distances of the treatment head are in ``machine.head_geometry``. Spectra and source models
are ports of those of matRad.

.. note::

    No dose engine of pyRadPlan uses spectra, source models or the head geometry yet. Dose
    calculation with the SVD pencil beam engine uses the kernels only, and its results are
    unchanged.

Reading spectra and source models
---------------------------------

A source model holds parameters only. Binding it to the machine resolves its spectra, infers
missing parameters and returns an object that answers the queries:

.. code-block:: python

    import numpy as np

    from pyRadPlan.machines import load_from_name

    machine = load_from_name("photons", "Generic")

    spectrum = machine.get_spectrum(6)  # spectrum "total"
    binned = spectrum.get_binned_spectrum(off_axis_angle=5.0)  # [deg]
    print(f"mean energy 5 deg off axis: {binned.mean_energy:.2f} MeV")

    source = machine.get_source_model(6, "tacke")
    x = np.array([0.0, 50.0, 100.0])  # [mm]
    fluence = source.get_fluence(x, np.zeros(3), distance=1000.0)
    print(np.round(fluence / fluence[0], 3))
    print(source.get_beamlet_edge_fwhm(1000.0))  # penumbra [x, y] in mm
    print(source.messages)  # notes on inferred parameters

:meth:`~pyRadPlan.machines.photons.PhotonLINAC.select_source_model` picks the model a dose engine
can use, given the types it supports in the order of preference:

.. code-block:: python

    source = machine.select_source_model(6, supported=("twoSource", "tacke"))
    print(source.type)

A machine without stored models still gives a Tacke model, inferred from the primary fluence and
penumbra of its pencil beam kernel, and the generic spectrum of Ali and Rogers for its nominal
energy (4 to 25 MV). A two-source model cannot be inferred.

matRad machine files
--------------------

pyRadPlan reads matRad's photon machine files, whose fields map as follows:

.. list-table::
    :header-rows: 1

    * - matRad ``machine``
      - pyRadPlan
    * - ``meta.SAD``, ``meta.SCD``
      - ``sad``, ``scd``
    * - ``meta.headGeometry``
      - ``head_geometry``
    * - ``data.energy``
      - ``beam_models[energy].energy``
    * - ``data.hasFlatteningFilter``
      - ``beam_models[energy].has_flattening_filter``
    * - ``data.spectra``
      - ``beam_models[energy].spectra``
    * - ``data.energySpectrum``
      - ``beam_models[energy].spectra["total"]``, if ``spectra`` has none
    * - ``data.sourceModels``
      - ``beam_models[energy].source_models``
    * - ``data.m``, ``betas``, ``kernel``, ``kernelPos``, ``primaryFluence``,
        ``penumbraFWHMatIso``
      - ``beam_models[energy].pb_kernel``

Spectra and source models of types unknown to pyRadPlan and unknown fields of ``data`` are
ignored with a warning. Other top-level fields of the file, such as ``constraints``, are not
read.

Older files and saved machines
------------------------------

Machine files without spectra and source models load as before, and a file may also come without
pencil beam kernels. ``machine.pb_kernels`` is still available as a read-only mapping of energy
to kernel. Plans, workspaces and pickles that stored ``pb_kernels`` are converted to
``beam_models`` when loaded.
