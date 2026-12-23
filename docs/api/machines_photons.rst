machines.photons
================

.. currentmodule:: pyRadPlan.machines.photons

.. autosummary::
    :toctree: generated/machines/

    PhotonLINAC
    PhotonBeamModel
    PhotonSVDKernel

See :ref:`photon_beam_model` for an overview. The spectra and source models are part of
:mod:`pyRadPlan.machines`.

Fluence spectra
---------------

.. currentmodule:: pyRadPlan.machines

.. autosummary::
    :toctree: generated/machines/

    FluenceSpectrum
    FluenceSpectrumHistogram
    PhotonSpectrum
    PhotonSpectrumFippel
    PhotonSpectrumAliRogers
    FluenceSpectrumUnion
    BinnedSpectrum
    validate_fluence_spectrum

Virtual source models
---------------------

.. autosummary::
    :toctree: generated/machines/

    VirtualSourceModel
    TackeSourceModel
    TwoSourceModel
    VirtualSourceModelUnion
    BoundSourceModel
    BoundTackeSourceModel
    BoundTwoSourceModel
    SourceModelContext
    validate_source_model
    validate_source_models
    bind_source_model
    select_source_model

Treatment head geometry
-----------------------

.. autosummary::
    :toctree: generated/machines/

    HeadGeometry
    BeamGeometry
