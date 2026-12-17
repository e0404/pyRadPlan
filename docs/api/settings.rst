pyRadPlan settings
==================

Global configuration read from ``PYRADPLAN_*`` environment variables or
``.env`` files: a per-user one at ``<data_dir>/.env`` (``~/.pyradplan/.env``
unless ``PYRADPLAN_DATA_DIR`` relocates the data directory) and one in the
working directory, which takes precedence. The runtime configuration is held by
the mutable singleton ``pyRadPlan.settings``.

.. autoclass:: pyRadPlan.PyRadPlanSettings
   :members:
   :show-inheritance:

.. autoclass:: pyRadPlan.XpSettings
   :members:
   :show-inheritance:

The desktop GUI has three presentation modes, selected with ``settings.gui.ui_mode``
(``PYRADPLAN_GUI_UI_MODE``) or in the GUI under **File > UI Mode**: ``"default"`` shows every
control, ``"educational"`` reduces the widgets to the basic operations for teaching, and
``"agentic"`` adds an *Agent* tab in which the planning agent creates the plans (see
:ref:`concept_agentic_ui_mode`).

The GUI can tell you about new pyRadPlan releases. **Help > Check for Updates** asks GitHub once;
``settings.gui.check_for_updates`` (``PYRADPLAN_GUI_CHECK_FOR_UPDATES``, off by default) makes the
GUI ask when it starts, at most once a day. Switching it in the GUI under **Settings > GUI** saves
the choice as ``PYRADPLAN_GUI_CHECK_FOR_UPDATES`` in the per-user ``.env`` file. While an
environment variable or the ``.env`` file of the working directory sets the value, the GUI shows
it read-only.

.. autoclass:: pyRadPlan.GuiSettings
   :members:
   :show-inheritance:

.. autoclass:: pyRadPlan._settings.AiSettings
   :members:
   :show-inheritance:
