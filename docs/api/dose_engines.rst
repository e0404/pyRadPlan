dose.engines
============

.. currentmodule:: pyRadPlan.dose.engines

.. autosummary::
    :toctree: generated/dose/engines/

    PhotonPencilBeamSVDEngine
    PhotonCollapsedConeEngine
    ParticleHongPencilBeamEngine
    ParticleFredMCEngine
    ParticleTOPASMCEngine
    AIBeamletEngine


Engine Settings
---------------

.. autosummary::
    :toctree: generated/dose/engines/

    CollapsedConeKernelSettings


Base Classes
------------

.. autosummary::
    :toctree: generated/dose/engines/

    DoseEngineBase
    ~_base_pencilbeam.PencilBeamEngineAbstract
    ~_base_pencilbeam_particle.ParticlePencilBeamEngineAbstract
    ~_base_montecarlo.MonteCarloEngineAbstract


Other Functions
---------------

.. autosummary::
    :toctree: generated/dose/engines/

    get_engine
    get_engine_class
    get_available_engines
    register_engine
