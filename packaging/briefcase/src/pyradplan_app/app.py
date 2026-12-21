"""Start the pyRadPlan GUI from the bundled application.

The whole GUI lives in :mod:`pyRadPlan.gui`; this module only hands the command
line over to it so the desktop bundle and ``pyRadPlanGUI`` behave the same.
"""

import os
from pathlib import Path
import sys

# pyRadPlan.gui first: it loads Qt before pyRadPlan.settings pulls in SimpleITK (see there).
from pyRadPlan.gui import main as gui_main
from pyRadPlan import settings

#: Base data the app ships in addition to pyRadPlan's, the phantoms of matRad that the build
#: downloads with scripts/fetch_matrad_phantoms.py.
BASE_DATA = Path(__file__).with_name("data")

#: Present in the install folder if "Check for updates" was ticked in the Windows installer
#: (scripts/post_install.bat).
UPDATE_CHECK_MARKER = Path(__file__).resolve().parents[2] / "check_for_updates"


def add_bundled_base_data() -> None:
    """Search the app's base data folder after the shared ones the user configured.

    Its phantoms are also offered by Load Phantom…, after the provided phantom folders
    configured (``PYRADPLAN_PROVIDED_PHANTOMS_PATH``).
    """
    if BASE_DATA.is_dir():
        roots = [settings.base_data_path, str(BASE_DATA)]
        settings.base_data_path = os.pathsep.join(root for root in roots if root)
        folders = [settings.provided_phantoms_path, str(BASE_DATA / "phantoms")]
        settings.provided_phantoms_path = os.pathsep.join(f for f in folders if f)


def apply_installer_defaults() -> None:
    """Switch on what was chosen in the installer, unless the user has set it themselves."""
    gui = settings.gui
    if UPDATE_CHECK_MARKER.is_file() and "check_for_updates" not in gui.model_fields_set:
        gui.check_for_updates = True


def main() -> None:
    """Launch the pyRadPlan main window and exit with its status."""
    add_bundled_base_data()
    apply_installer_defaults()
    # The Linux desktop entry passes every selected file (Exec=... %F); open the first one.
    sys.exit(gui_main(sys.argv[1:2]))
