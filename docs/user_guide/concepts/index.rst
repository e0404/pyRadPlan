.. _concepts:

Concepts
========

This section explains the main building blocks of a pyRadPlan treatment planning workflow.
Each concept corresponds to one or more Python classes and to one step in the workflow shown
in :ref:`quickstart`.

.. toctree::
    :maxdepth: 2
    :caption: Concepts:

    plan
    biological_models
    biological_base_data
    photon_beam_model
    patient_data
    voxelplan
    steering
    dose_calculation
    uncertainty
    optimization
    quantities
    visualization
    gamma_analysis
    ai_agents
    ai_modelhub

.. rubric:: Workflow at a glance

.. code-block:: text

    load_patient()          →  CT  +  StructureSet  (patient_data)
    IonPlan / PhotonPlan    →  Plan                  (plan)
    generate_stf()          →  SteeringInformation   (steering)
    calc_dose_influence()   →  Dij                   (dose_calculation)
    fluence_optimization()  →  PlanResult            (optimization)
    plot_slice()            →  figure                (visualization)

    # optional AI-assisted steps
    ai_agents.generate_beam_angles()    →  Plan with gantry angles  (ai.agents)
    ai_agents.generate_voi_objectives() →  StructureSet with objectives
