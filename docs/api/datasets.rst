datasets
========

.. currentmodule:: pyRadPlan.datasets

Example datasets whose cases are downloaded when they are first loaded, see
:ref:`example_datasets` in the user guide. How to contribute one is described in
`docs/development/example_datasets.md
<https://github.com/e0404/pyRadPlan/blob/develop/docs/development/example_datasets.md>`_.

Description
-----------

.. autosummary::
   :toctree: generated/datasets/

   ExampleDataset
   ExampleCase


Registry
--------

.. autosummary::
   :toctree: generated/datasets/

   available_datasets
   get_dataset
   register_dataset
   downloadable_cases
   DownloadableCase


Sources
-------

.. autosummary::
   :toctree: generated/datasets/

   DatasetSource
   HuggingFaceSource
   WebSource
