.. _concept_voxelplan:

Legacy Voxelplan / KonRad data
==============================

Voxelplan and KonRad are the treatment planning systems formerly developed at DKFZ. Their
projects are folders of loosely related files (CT series, contours, plans, steering files,
beamlet weights, dose cubes). The format has no public documentation; everything on this page
was reverse engineered from example data (the *quasimodo* phantom and a few prostate cases)
and is marked as unverified where it is a guess.

:class:`~pyRadPlan.io.VoxelplanImporter` reads such a folder and converts it to the pyRadPlan
objects described in :ref:`concept_patient_data`, :ref:`concept_steering` and :ref:`concept_plan`.
The importer is **import only**; there is no export to Voxelplan formats.

Quick usage
-----------

.. code-block:: python

    from pyRadPlan.io import VoxelplanImporter

    imp = VoxelplanImporter("path/to/quasimodo")

    imp.list_patients()                  # patients with their CT series and plans
    imp.list_plans()                     # plans of the selected patient

    ct = imp.load_ct()                   # CT
    cst = imp.load_cst(ct)               # StructureSet on the CT grid
    plan = imp.load_plan(107)            # dict: stf, pln, weights, result, info
    dose = imp.load_dose(107)            # sitk.Image in Gy on the CT grid
    dvh = imp.load_reference_dvh(107)    # KonRad's own DVH: names, dose, volume

    data = imp.load_data(107)            # ct, cst, stf, pln, result, dose in one call

:func:`pyRadPlan.io.load_patient` and :func:`pyRadPlan.io.load_data` also accept such a folder
(they detect it by a CT header or by a plan cube plus ``.cst``).

The constructor takes a folder or any file inside it. With a file name, the patient (and, for
a plan-level file, the plan) are taken from the name. A CT series file selects its own series.
``patient=`` selects a patient if the folder holds several; ``series=`` overrides the CT series
selection. Without a series file or an explicit selection, the first series is used.

Selecting plans and combining files
-----------------------------------

Every ``plan`` argument accepts either the plan number (``107`` or ``"107"``) or the path to
any file belonging to that plan (e.g. ``folder / "quasimodo107.pln"``).

:meth:`~pyRadPlan.io.VoxelplanImporter.load_cst` can combine files explicitly:

.. code-block:: python

    cst = imp.load_cst(
        ct,
        plan=folder / "quasimodo107.pln",
        structures=folder / "quasimodo101.voi",
        constraints=folder / "quasimodo107.cst",
    )

``structures``
    The geometry: a ``.vdx``, a ``.voibits``, a patient-level ``.voi`` or a plan-level
    ``.voi``. A plan labelmap keeps the geometry of its own plan (the plan cube grid).

``constraints``
    A ``.cst`` supplying the VOI types, colors, priorities and objectives and, for a plan
    labelmap, the label names (patient labelmaps keep the names of the patient-level ``.cst``).

This matters: the 2009 plans 105-109 of the quasimodo phantom were optimized on
``quasimodo101.voi``, an older and smaller target than the one in the current ``.vdx``. With the
default ``.vdx`` their target D95 is about 4.6 Gy instead of about 57 Gy; with ``101.voi`` the
reference DVHs are reproduced on the plan cube grid (D95 56.9 Gy). On the CT grid, the
linear interpolation of the dose lowers the target edge, and D95 drops to about 53 Gy:

.. code-block:: python

    cst = imp.load_cst(ct, plan=folder / "quasimodo107.pln", structures=folder / "quasimodo101.voi")

Doses of plans carry ``dose_convention="total"``, as the doses in the ``.cst`` files are
total-course doses.

Plans are imported with :meth:`~pyRadPlan.io.VoxelplanImporter.load_plan`. The radiation mode is
assumed from the stf energies (up to 25: photons, otherwise protons) unless given with
``radiation_mode=``. Particle energies are snapped to the energies of the chosen ``machine=``
(Generic by default) and must lie within ``energy_tolerance`` of them:

.. code-block:: python

    from pyRadPlan.machines import load_machine

    hit = load_machine("path/to/protons_HITfixedBL.mat")
    plan = imp.load_plan(107, machine=hit, energy_tolerance=0.5)

In the desktop GUI
------------------

*Load Folder* detects a Voxelplan / KonRad folder and opens an import dialog. A folder that
also holds DICOM or image files (NIfTI, NRRD, MetaImage) asks which to import; the more common
formats come first and DICOM, else the image files, is the default. Only the files directly in
the folder are read, not those of subfolders. File names are matched without regard to case, so exports with upper-case names
(``PAT000.HED``) work. *Load File* with a ``.pln``, ``.hed`` or ``.dos`` file opens the dialog
of its folder, whatever the file is called: the patient and plan or CT series of the file are
preselected if its name has the form ``<patient><number>.<ext>``, and a ``.dos`` file is checked
as dose. A file with another name, such as the backup ``quasimodo105.2009Dec22_141328.pln``,
opens the dialog on the first patient of the folder (the message "No Voxelplan data found" appears
if the folder has none). The dialog offers:

* the patient (if the folder has several) and the CT series;
* the plan, described by what it has (``107 - 3 fields (stf+bwf, siemens), dose, DVH``), or
  "None" to import the CT and structures only;
* the structures (``Auto``, ``None``, a ``.vdx``, ``.voibits`` or ``.voi`` of the folder or
  any other file) and the ``.cst`` constraints (``Auto``, one of the folder or any other);
* "Import plan and weights" with the radiation mode, the machine (those of the mode or a
  machine ``.mat`` file) and the energy tolerance (about 5 for ``siemens`` plans on the Generic
  proton machine, 0.5 for a HIT machine file);
* a scrollable table of the doses of the patient: the nominal (``_dc.h5``), best case
  (``_bc_dc.h5``) and worst case (``_wc_dc.h5``) cubes and the ``.dos`` files (``S.dos`` and
  further ``S_<name>.dos`` of a plan, with their ``.hed``), each with its plan. The nominal dose
  of the chosen plan is checked by default. "Add .dos files..." adds any ``.dos`` file with a
  header ``.hed`` of the same name (e.g. a dose calculated for a worst case scenario) by hand;
* "Keep dose on its own grid" (ticked): the dose cubes (``_dc.h5``, a box around the target on
  the resolution of the dose calculation) and ``.dos`` files stay on their grid if its axes are
  those of the CT, instead of being resampled onto the CT grid; they become results of the CT,
  which the viewers and analyses treat like any dose-grid result. Unticked, they are resampled
  onto the CT grid (linear, zero outside the cube);
* "Use the grid of the dose for the dose calculation": the plan takes the grid of the first dose
  that is not on the CT grid as its dose grid, so that a recalculation lands on its voxels. It
  is ticked while a plan is imported together with a dose (until you click it yourself) and
  disabled without a dose, without "Keep dose on its own grid" and with the plan's dose
  influence matrix, which lies on the CT grid. If the grid reaches beyond the CT or does not
  cover the structures with objectives, only its voxel size is taken and a message says why
  (see :doc:`patient_data`);
* "Current CT" as CT series, offered when a patient is already loaded: the loaded CT and patient
  are kept and the import is added to them. The doses are always added, as further results.
  Structures, plan and dose influence matrix are stored for the CT grid of the folder, so they
  can only be imported if a CT series of the folder has the same grid as the loaded CT (size,
  spacing and origin, compared from the headers to 1e-3 mm). Then the entry reads "Current CT
  (keep patient)" and the structures (by default "Keep current structures"), constraints, plan,
  weights, matrix, radiation mode, machine and tolerance are offered as for a new patient. If no
  series matches, the entry reads "Current CT (import doses only)", only doses can be imported,
  and the dialog says that the grid of the loaded CT differs from the CT of the folder.
  *Load File* of a ``.dos`` file preselects "Current CT" and imports only that dose (no plan
  unless chosen), that of a ``.pln`` file does so if a series matches, and that of a ``.hed``
  file selects the series of the file (a new patient).

The plan result with the imported weights is the active result and each dose is a result of its
own, named by its file (``quasimodo101_dc``, ``quasimodo101_bc_dc``, ``quasimodo101``, ...; a
name used twice gets a suffix). Onto the current CT, the weights do not replace the active
result: they are added as a result named after the plan (``quasimodo105``, with a suffix if
taken) and become the active one, and the existing results stay. A plan imported without its
dose influence matrix removes the matrix of the previous plan, which belongs to other beamlets. Doses are independent of the plan: whichever plan, if any, is imported, they are kept on
their own grid or resampled onto the CT grid as chosen below.
A plan or dose that cannot be imported (for example particle energies further from the machine
than the tolerance) does not stop the import: the rest is loaded and the reason is shown.

In the browser (prototype)
--------------------------

Use *Load Folder*, choose a patient, and check the files to make available to the importer.
As in the desktop GUI, a folder that holds DICOM files as well as Voxelplan data asks which of
the two to import (DICOM is the default). A folder with neither says why: only files directly in the chosen folder are
read, so if the data is in subfolders the message names them and you choose one of them instead.
Only recognized input files in that folder are offered; backups, reports and nested folders
are ignored. A ``.hed`` / ``.dos`` file whose name gives no patient (a dose named by hand with
its header) is offered with every patient. Files of 128 MiB or more, and all ``.dij`` /
``.dij.info`` files, start unchecked.
The next dialog selects the CT series, structures, plan and doses. The doses are listed in a
table, unchecked at first, and only those among the files checked before are listed: a browser
cannot add a ``.dos`` file from elsewhere, so keep it (with its ``.hed``) in the folder. With a CT
already loaded, "Current CT" works as in the desktop GUI (see above). Structures, doses and full
dose-influence matrices require explicit selection. *Load File* of a ``.pln``, ``.hed`` or
``.dos`` file points to *Load Folder*, as the browser gives the dialog only that file.

Files stay on your computer and are accessed read-only, on demand. Checking a ``.dij`` file
lets the importer read its steering metadata and isocenter samples; loading the complete
matrix requires the separate *Load full dose-influence matrix* option. Without the file,
some plans cannot recover steering or the isocenter and may fall back to their target point.

The prototype compares estimated decoded memory with a budget shown in the import dialog.
The budget adapts to current Python allocator use and the runtime's memory ceiling, constrained
by browser capacity hints, with headroom reserved for other allocations. It is refreshed before
loading. A conservative 1 GiB fallback applies only if runtime memory counters are unavailable.
The estimate follows the choices in the import dialog, not every file made available in the
file checklist. It counts image data once, allows for conversion and viewer copies, and uses
the actual organ count for labelmaps. Rejection messages break the estimate down by component.
Compressed file size alone is not a useful memory limit. This check is conservative and
cannot guarantee enough free memory in the tab; use the desktop importer for larger data.
The browser prototype uses the default machine and isocenter settings; their overrides
remain available in the desktop dialog. Canceling or finishing an import releases file access.

Which file feeds which pyRadPlan object
---------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - pyRadPlan object
     - Source files
   * - :class:`~pyRadPlan.ct.CT`
     - ``.hed`` + ``.ctx`` (or ``.ctx.gz``); ``.hed.xml`` provides the DICOM coordinates and
       patient information. Fallback: the plan cube ``_ct.h5`` (or ``.ct`` + ``.dif``).
   * - :class:`~pyRadPlan.cst.StructureSet`
     - Geometry from ``.vdx`` > ``.voibits`` > ``.voi`` (a plan ``.voi`` when a plan with one
       is selected). Types, colors, priorities and objectives from ``.cst``.
   * - :class:`~pyRadPlan.stf.SteeringInformation`
     - ``.stf`` (beam angles and spot positions)
   * - :class:`~pyRadPlan.plan.Plan`
     - ``.pln`` (isocenter, number of fractions). Its radiation type field is unreliable
       (always ``PHOTON``); the mode is inferred from the stf energies.
   * - Weights / :class:`~pyRadPlan.result.PlanResult`
     - ``.bwf``, only if it matches the stf exactly
   * - :class:`~pyRadPlan.dij.Dij`
     - ``_<n>.dij`` (+ ``.dij.info``), only on request (large)
   * - Doses
     - ``_dc.h5`` / ``_bc_dc.h5`` / ``_wc_dc.h5`` (nominal, best and worst case, in Gy) or
       ``.hed`` + ``.dos``
   * - Reference DVH
     - ``.dvh``
   * - Read, but not converted
     - ``_im.h5`` (intensity maps), ``.mlc_th`` (fluence per field)
   * - Ignored
     - subfolders, ``.xshap``, ``.xdyn``, ``.clip``, ``.org``, ``.grid``, backups

The structure objectives are derived from the ``.cst``: a positive ``MinPenalty`` gives a
:class:`~pyRadPlan.optimization.objectives.SquaredUnderdosing` and a positive ``MaxPenalty`` a
:class:`~pyRadPlan.optimization.objectives.SquaredOverdosing` (not for ``IGNORED`` organs).
Dose-volume points of organs at risk become
:class:`~pyRadPlan.optimization.objectives.MaxDVH` objectives; for targets they are only
reported in a warning.

Folder layout and naming
------------------------

A patient base name (``quasimodo``, ``prost1``, also ``0000000000_PATIENT3_PATIENT3``) is
followed by a three-digit number. Numbers that have a ``.ctx`` are **image series** (typically
``000``), as are those with a ``.hed`` of ``modality ct`` but no plan file (a plan's ``.hed``
may claim ``modality ct`` for float dose data); every other number is a **plan** (``105``,
``680``, ...). A folder may hold several patients; ``prost1103_ct.h5`` is the cube of plan
``103`` of patient ``prost1``. Without a ``patient=``, the first patient with image data is
imported (a stray ``clivus135.pln`` in the folder of ``intra2`` does not make ``clivus`` the
patient). Further ``<base><number>_<name>.hed`` files of a series (e.g. stereotactic
``..000_F01_stx.hed``) are listed as its extras and never replace its header.

Patient-level files
    ``<base><series>.hed``, ``.hed.xml``, ``.ctx`` / ``.ctx.gz``, ``.vdx``, ``.cst``, and the
    number-less ``<base>.voi`` and ``<base>.voibits``.

Plan-level files for a plan stem ``S = <base><plan>``
    ``S.pln``, ``S.cst``, ``S.voi``, ``S.ct`` + ``S.dif``, ``S_ct.h5``, ``S_dc.h5``,
    ``S_bc_dc.h5``, ``S_wc_dc.h5``, ``S_im.h5``, ``S_<n>.stf`` and ``S_<n>.bwf`` (field
    ``n = 1..N``), ``S<nn>.mlc_th`` (two-digit field), ``S.dvh``, and the dose header
    ``S.hed`` (``modality dose``) with ``S.dos``. Further ``S_*.dvh``, ``S_*.hed`` and ``S_*.dos``
    files are collected as extras.

Ignored files
    Backups (``S.2009Dec22_141328.pln``, ``*.bak``, ``*.gz.bak``) and subfolders.

File names are matched case-insensitively (``PAT000.HED``); the patient name keeps its case.

Plan files of a number that is also a series belong to the series. A ``.vdx`` of a number
without image data is ignored.

A folder may contain "cube-only" patients without ``.ctx`` or ``.hed`` (e.g. only
``prost1103.cst``, ``prost1103.voi`` and ``prost1103_ct.h5``). Their CT is the plan cube.

File format reference
---------------------

``.hed`` image header
^^^^^^^^^^^^^^^^^^^^^

Text, one ``key value`` pair per line:

.. code-block:: text

    version 1.4
    modality ct                 # or "dose"
    data_type integer           # or float
    num_bytes 2                 # 2: int16, 4: float32
    byte_order linux            # linux: little endian
    patient_name quasimodo
    slice_dimension 512
    pixel_size 0.976600
    slice_distance 2.000000
    slice_number 86
    xoffset 0  dimx 512  yoffset 0  dimy 512  zoffset 0  dimz 86
    z_table yes
    slice_no  position  thickness  gantry_tilt
      1        -86.0000       2.0000        0.0000

The z-table lists one row per slice (slice number, position, thickness, gantry tilt). Further
keys are ``created_by`` and ``creation_info`` (which can hold ``InitPatientPosition: HFS;
PatientOrientation: L P;``). ``byte_order linux`` means little endian; any other value is read
as big endian (unverified). A dose header (``modality dose``, float, 4 bytes) has the grid of
the CT; its data are in ``<stem>.dos``.

``.hed.xml`` DICOM metadata (optional)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A ``DKFZ_ImageSeries`` XML. Used tags:

* ``Patient/ID``, ``Last_Name``, ``First_Name``, ``Birth_Date``, ``Sex``; ``Study/ID``
* ``Series_Common_Attributes/DICOM_ID``, ``Frame_Of_Reference_UID``, ``Patient_Position``
* ``Geometry/DimX``, ``DimY``, ``Pixelsize_X``, ``Pixelsize_Y``, ``Number_Of_Images``
* ``Geometry/Common_Attributes/OrientationX``, ``OrientationY``, ``Slice_Thickness``
* ``Geometry/Individual_Attributes/Individual_Attributes_Index[@no]/Position``: the DICOM
  Image Position (Patient), LPS, centre of the first pixel, per slice (e.g. ``-250 -285 -86``)

``Data_Format/Byte_Order`` claims MSB although the ``.ctx`` is little endian. **Trust the
``.hed`` ``byte_order``, not the XML.**

Coordinates
^^^^^^^^^^^

Voxelplan *image coordinates* (used by the ``.pln`` target point, ``.vdx`` contours and plan
cubes) are in mm with x along the image columns, y along the image rows and z the slice
position from the z-table. Pixel ``(i, j)`` has its **centre** at
``((i + 0.5) * ps, (j + 0.5) * ps)``, i.e. the origin is the pixel corner (the other convention
misses the target boundary by one voxel); slice ``k`` is at ``z_table[k]``. With
``OrientationX = (1, 0, 0)`` and ``OrientationY = (0, 1, 0)`` the axes are aligned with DICOM
LPS.

The pyRadPlan world coordinates (LPS) follow as

.. math::

    \mathbf{x}_\mathrm{world} = \mathbf{x}_\mathrm{image} + \mathbf{o}

With a ``.hed.xml``, the offset places the centre of pixel (0, 0) of slice 1 at the XML
position :math:`(P_x, P_y, P_z)`:

.. math::

    \mathbf{o} = (P_x - 0.5\,ps,\; P_y - 0.5\,ps,\; P_z - z_\mathrm{table}[0])

Without XML, :math:`\mathbf{o} = 0`. A non-identity orientation in the XML raises
``NotImplementedError``. The patient position is taken from the XML ``Patient_Position``,
else from ``InitPatientPosition:`` in the ``.hed`` ``creation_info``, else ``HFS`` with a
warning.

``.ctx`` CT data
^^^^^^^^^^^^^^^^

Raw data without header: ``dimz`` slices of ``dimy`` rows of ``dimx`` columns, with the data
type and byte order from the ``.hed`` (int16, little endian in the examples), in Hounsfield
units directly (range -1000 to 405 in the examples). ``np.fromfile(..., "<i2").reshape(dimz,
dimy, dimx)`` has the (z, y, x) order of SimpleITK. The image has spacing
``(ps, ps, slice spacing)``, identity direction and the origin
``(0.5 ps, 0.5 ps, z_table[0]) + o`` (centre of voxel (0, 0, 0)). If the slice positions are
not uniformly spaced (tolerance 1e-3 mm), a warning is issued and the median spacing is used.
Slice positions must be strictly increasing: descending, duplicate or unordered positions
are rejected, since reordering also requires consistent changes to label grids and dose
influence matrix indices.
``.ctx.gz`` is read transparently.

Plan cubes ``_ct.h5``, ``_dc.h5``, ``_bc_dc.h5``, ``_wc_dc.h5``, and ``.ct`` + ``.dif``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

HDF5 files with the dataset ``cube`` (int16 for CT, float32 for dose in Gy) and root
attributes, for example:

.. code-block:: text

    Number-Of-Voxels-Neg-X 88   Number-Of-Voxels-Pos-X 86
    Number-Of-Voxels-Neg-Y 33   Number-Of-Voxels-Pos-Y 40
    Number-Of-Voxels-Neg-Z 91   Number-Of-Voxels-Pos-Z 54
    Number-Of-Voxels-in-CT-Cube-Z 146
    Pos-Isocenter-X 249.7655  Pos-Isocenter-Y 76.0  Pos-Isocenter-Z 149.60098
    Resolution-Of-Voxels-X/Y/Z 2.62

The shape is ``(nZ, nY, nX)`` with ``nX = NegX + PosX + 1`` etc. (here ``(146, 74, 175)``).
The isocenter sits at cube index ``(NegX, NegY, NegZ)``. The cube axes follow an IEC-like
frame: **cube X = +x(image), cube Y = +z(image) (slices), cube Z = -y(image) (anterior)**. This
was verified by body extents and target positions. The conversion to an identity-direction
image in (z, y, x) order is

.. code-block:: python

    arr_zyx = np.ascontiguousarray(cube.transpose(1, 0, 2)[:, ::-1, :])   # (nY, nZ, nX)
    origin_image = (iso_x - NegX * res, iso_y - PosZ * res, iso_z - NegY * res)  # voxel 0
    origin_world = origin_image + offset      # spacing (res_x, res_z, res_y)

The isocenter in image coordinates is preferably the ``Target Point`` of the ``.pln``. Without
a ``.pln``:

.. math::

    x_\mathrm{iso} = \texttt{Pos-Isocenter-X}, \quad
    y_\mathrm{iso} = n_Z\,\mathrm{res} - \texttt{Pos-Isocenter-Z}, \quad
    z_\mathrm{iso} = \texttt{Pos-Isocenter-Y} + z_\mathrm{edge0}

with :math:`n_Z` = ``Number-Of-Voxels-in-CT-Cube-Z`` and
:math:`z_\mathrm{edge0} = z_\mathrm{table}[0] - \mathrm{thickness}[0] / 2` if a CT header is
known; otherwise 0 with a warning (z is then only relative). Verified on plans 105 and
680/678: ``382.52 - 170.72 = 211.80`` equals the ``.pln`` y and ``-87 + 78 = -9`` equals the
``.pln`` z.

Dose cubes use their own geometry attributes, so a separate plan CT cube is not required
when an image-series CT is available. The isocenter comes from the ``.pln`` when present,
otherwise from the dose cube attributes using the same conversion above.

``.ct`` is a raw little-endian int16 cube in the same ``(nZ, nY, nX)`` layout. Its geometry
comes from the ``.dif`` file::

    Delta-X 2.62 ... Dimension-CT-X 175, Dimension-CT-Y 74, Dimension-CT-Z 146 (also -Dose-)
    ISO-Index-CT-X 88, ISO-Index-CT-Y 33, ISO-Index-CT-Z 91 (also -Dose-)

``ISO-Index`` equals the ``Neg`` counts and ``Pos = Dim - 1 - Neg``. The isocenter position
must come from the ``.pln``.

``_im.h5`` holds intensity maps: root attributes ``Number-Of-Voxels-X/Y`` (399) and
``Resolution-Of-Voxels-X/Y`` (5.0), groups ``Beam0``, ... each with the dataset ``intmap``
(399 x 399 float32), the intensity map in the beam's-eye-view grid. It is read but not
converted.

``.voi`` labelmap and ``.voibits`` bitmask
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``.voi``
    Raw uint8, one byte per voxel; the value is the 0-based organ index and **127 means no
    organ**. The index refers to the ``ConstraintOID`` suffix in the matching ``.cst``
    (``TARGET_3`` is 3). Overlaps are already resolved (one label per voxel). The grid is
    deduced from the file size:

    * A plan-level ``S.voi`` has the size of the plan cube and the same layout and
      orientation (see above).
    * A patient-level ``<base>.voi`` has the CT layout ``(z, y, x)`` at CT resolution or
      downsampled in-plane by an integer factor ``f`` (e.g. 256 x 256 x 86 for a
      512 x 512 x 86 CT, ``f = 2``). Pixel centres follow the coordinate convention above with
      pixel size ``ps * f``.

``.voibits``
    A 16-byte header of four little-endian int32 ``(number_of_vois, dimx, dimy, dimz)``, for
    example ``(4, 256, 256, 86)``, then ``ceil(n / 8)`` bytes per voxel. VOI ``i`` is bit
    ``(byte >> (7 - i % 8)) & 1`` of byte ``i // 8`` (verified for ``n = 4``: 128 = voi0,
    64 = voi1, 32 = voi2, 16 = voi3). **The layout for more than 8 VOIs is unverified.**
    Overlaps are preserved. Layout and downsampling are as for the patient-level ``.voi``;
    the VOI indices follow the order of the patient-level ``.cst``.

``.cst`` constraints
^^^^^^^^^^^^^^^^^^^^

XML in the namespace ``www.siemensmedical.com`` (prefix ``CST``):

.. code-block:: xml

    <CST:OCS><CST:CST val="1.0" ConstraintSetOID="quasimodo105">
      <CST:PatientID val=".."/> <CST:PlanFile val=".///quasimodo105.pln"/>
      <CST:NumberOfOrgans val="4">
        <CST:OrganNumber val="1" ConstraintOID="CONTOUR_0">
          <CST:ConstraintUnit val="Gy"/> <CST:OrganName val="CONTOUR"/>
          <CST:OrganType val="CONTOUR"/> <CST:OrganIsBody val="TRUE"/>
          <CST:OrganColor red="255" green="204" blue="127"/>
          <CST:OrganClass val="IGNORED"/>      <!-- TARGET | OAR | IGNORED -->
          <CST:MaxDose val="1"/> <CST:MaxPenalty val="1"/>
          <CST:MinDose val="0"/> <CST:MinPenalty val="0"/>
          <CST:PriorityUsed val="TRUE"/> <CST:Priority val="3"/>   <!-- 0 = highest -->
          <CST:MarginUsed val="FALSE"/> ... <CST:DVPUsed val="FALSE"/>
          <CST:NumberOfDVPs val="5"><CST:DVP val="1" DVPOID=".." dose="10" volume="90"/>...

Files of KonRad 1.1 (2007) use ``<CST:MRC xmlns:CST="http://www.mrc-heidelberg.de">`` with
the same elements and no ``ConstraintOID``; namespaces are ignored when reading. ``OrganColor``
is 0-255 in most files, but fractions of 1 in others (``red="0.100008" green="1"``, e.g.
prostate-35); a file whose colors are all within 0-1 and not all integers is read as fractions.

The organ index is the integer suffix of the ``ConstraintOID`` after the last ``_`` (fallback:
``OrganNumber - 1``). Different plans order the organs differently (105: ``TARGET_2``,
``OAR_3``; 112: ``OAR_2``, ``TARGET_3``), so always map by this index. The mapping to VOIs is:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - pyRadPlan
     - From the ``.cst``
   * - VOI type
     - ``OrganIsBody TRUE``: EXTERNAL; class TARGET: TARGET; class OAR: OAR; ``IGNORED`` or
       other: HELPER
   * - Color
     - ``OrganColor``
   * - ``overlap_priority``
     - ``Priority``, if ``PriorityUsed``; see below for the direction
   * - Objectives
     - see above
   * - Prescribed dose of the plan
     - largest ``MinDose`` of the target organs

The direction of ``Priority`` depends on the program that wrote the file (``CreatedBy``).
KonRad (``MRC KonRad v1.1``, ``KonRad Inverse Planning v2.2``) ranks the organs: 0 wins, the
body comes last and the targets first. DynaPlan (``DynaPlan Interactive Dose Shaping``), which
came later, counts the other way: the labelmaps (``.voi``) written with its files give every
voxel shared by two contours to the organ with the higher number (checked on prost2,
prostate-35, -36, -47 and PATIENT6). pyRadPlan's ``overlap_priority`` lets the lower number
win, so the priorities of a DynaPlan file are inverted on import (``max - Priority``). Files
of any other creator are read like KonRad files, as are files without ``CreatedBy`` (older
Voxelplan versions), the latter with a warning.

``.vdx`` contours
^^^^^^^^^^^^^^^^^

Text, version 2.0:

.. code-block:: text

    vdx_file_version   2.0
    all_indices_zero_based
    number_of_vois  4
    voi CONTOUR
    key empty
    type 10            # 1 = target, 2 = organ, 10 = outer contour
    contours
    reference_frame
     origin 0 0 0 / point_on_x_axis 1 0 0 / ...     (identity here)
    number_of_slices 86
    slice 0
    slice_in_frame -2.000
    thickness 2.000  reference  start_pos -3.000  stop_pos -1.000
    number_of_contours 1
    contour 1
    internal false
    number_of_points 5
     29.298 99.613 -2.000  0.000 0.000 0.000     # x y z (image coordinates) + 3 unused

Slices are not ordered by z. A ``voi`` block ends at the next ``voi`` line. Names may differ
in case from the ``.cst`` (``Target`` vs ``TARGET``) and are matched case-insensitively.
Contours are converted to world coordinates, assigned to the CT slice nearest to their z
(skipped if more than half a slice away) and combined slice-wise with the even-odd rule, so a
contour inside another one is a hole. Contours marked ``internal true`` are **not** holes: they
are short construction polygons between vertices of the outer contour (seen in 5 of 107 files,
e.g. 4-point polygons inscribed in a phantom's outline) and are ignored, which reproduces
KonRad's own ``.voibits`` masks. Rasterizing them cut straight lines through the structures.
After a ``facets`` line, a VOI block lists a surface mesh between the slices (``slab``,
``connecting``, ``facet``), which is not read. A non-identity reference frame or a
version other than 2.0 only triggers a warning. The ``type`` values 1, 2 and 10 are verified;
other values fall back to a guess from the structure name when no ``.cst`` entry exists.

``.pln`` plan file
^^^^^^^^^^^^^^^^^^

Text, "RTP File Version 6.0". Header lines ``Key<spaces>Value`` (fixed-width key column), then
``Number of Fields N`` and N field blocks starting with ``Field Name``. Used header keys:
``Plan Number``, ``Plan Name``, ``Name of Patient``, ``Patient Id``, ``Dose Calculated on``
(e.g. ``quasimodo000.ctx``), ``No of Fractions``, ``Prescribed Dose``. Per field:
``Field Name``, ``Field Number``, ``Irradiation Device``, ``Radiation Type`` (reads
``PHOTON`` even for particle plans and is **not reliable**), ``Iso Distance``, ``Energy``,
``Target Point (x,y,z)`` (the isocenter, image coordinates), ``Gantry Angle``,
``Patient Support  Angle`` (double space), ``Beam Limiting Device Angle``,
``Multi Leaf Name`` and the leaf widths. A line ``DC09 Information: Ref. point for dose
calculation (image coordinates) x: .. y: .. z: ..`` may exist.

A field may hold sub groups, e.g. the seven beams of a star field (``Field Type ST7``,
``Nr of Sub Groups 7``): each ``Sub Group Number: k`` block lists the values it changes
(``Indiv. Parameter Flags`` ``rXG``: here weight and ``Gantry Angle``), the others are those
of the field. Each sub group is imported as a field of its own, numbered consecutively like the
``_<n>.bwf`` files (PatA1: one ``ST7`` field, seven ``.bwf``, gantry 0, 50, ..., 310). The file
ends with
``CRC=...``. The raw parse is returned in ``info["pln"]`` of
:meth:`~pyRadPlan.io.VoxelplanImporter.load_plan`.

``.stf`` steering file (per field)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

    # Header information
    # Machinename: siemens          (siemens | hcl)
    # Gantry-Angle: 255.000004
    # Table-Angle: -0.000000
    # Colli-Angle: 0.000000
    # Delta X: 5.000000 Delta Y: 5.000000
    0 125.480865 0.000000 0.000000 0.000000 R 0.000000 -20.000000 10.000000

.. list-table::
   :header-rows: 1
   :widths: 10 90

   * - Column
     - Meaning
   * - 0
     - Beamlet index
   * - 1
     - Energy: MV for photons (e.g. 6.0), MeV(/u) for particles (56-200)
   * - 2
     - Unknown
   * - 3
     - Unknown. 0 for photons and ``siemens``; for ``hcl`` a varying value of 10-140 (maybe
       depth or range shifter). Kept raw, not used.
   * - 4
     - Unknown
   * - 5
     - Flag ``R``
   * - 6
     - Unknown
   * - 7
     - x in mm
   * - 8
     - y in mm

``(x, y)`` is the position in the isocenter plane in the **IEC gantry system** (X_G, Y_G),
verified, i.e. the same convention as the DICOM Scan Spot Position Map. Several rows can share
one ``(x, y)`` (one ray with several energies); the importer turns each distinct position into
a ray holding one beamlet per row.

``.bwf`` beamlet weights (per field)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

    #Beam Number: 0
    #Number of DBs: 1068
    #DB Weight SSD NP Used cFree index ray-x y
    0 0.000000 0 2579 1 0 80393 -25.000000 10.000000

In some files (VIRTUOS photon plans, PatA1) the column header has no ``#``; every line that
does not start with a number is skipped.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Column
     - Meaning
   * - DB
     - Beamlet index
   * - Weight
     - Weight (unit unknown)
   * - SSD
     - Source-surface distance in mm
   * - NP, Used, cFree
     - Unknown / flags
   * - index
     - Ray index in a 399 x 399 grid of 5 mm in the beam's-eye view
   * - ray-x, y
     - Ray position in mm

The ray index is

.. math::

    \mathrm{index} = (y / 5 + 199) \cdot 399 + (x / 5 + 199)

Row *i* of a ``.bwf`` refers to row *i* of the ``.stf`` **only if** the row counts agree and
all ``(x, y)`` agree (tolerance 1e-3 mm). Several ``.stf`` files in real folders are stale:
the importer uses the ``.stf`` header for the beam geometry and the ``.pln`` for isocenter
and fractions, warns on inconsistencies, and attaches weights only if the files match;
otherwise it imports the steering without weights. If a plan has ``.bwf`` files that do not
match its own ``.stf`` (or has none), it looks for another plan of the patient whose ``.stf``
files match every ``.bwf`` position by position and borrows these with a warning. A photon plan
with only ``.bwf`` files is rebuilt from the beamlet positions with the energy and angles of
the ``.pln``.

``.dij`` dose influence matrices (per field)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``S_<n>.dij`` holds the sparse dose influence matrix of field *n* and ``S_<n>.dij.info`` the
number of its non-zero entries per CT slice. Both are little endian binary files (reverse
engineered and verified on PatA1).

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Part
     - Content
   * - Header (52 bytes)
     - ``float32[8]`` (``-gantry``, couch?, collimator?, bixel width x and y, 0, 0, 0; kept
       raw), ``int32`` nx, ny, nz (the CT grid, x fastest), ``int32`` number of beamlets,
       ``float32`` ``-1``
   * - Per beamlet (in the order of the ``.bwf`` / ``.stf`` rows)
     - ``float32`` energy, ``float32`` x, ``float32`` y (as in the ``.bwf``), ``int32``
       entry count *m*, ``float32`` scale, then *m* entries of ``uint32`` voxel index
       (``x + nx * (y + ny * z)``, strictly increasing) and ``uint16`` value
   * - ``.dij.info``
     - ``int32`` number of beamlets, then ``int32`` counts of shape ``(n_slices, n_beamlets)``

The dose of an entry is ``value * scale``, in Gy per unit ``.bwf`` weight **for the whole
course**: the sum over all fields and beamlets of ``weight * value * scale`` equals the dose
of KonRad (verified on PatA1 against its dose cube). The blocks end exactly at the end of the
file; the reader raises a ``ValueError`` otherwise. A field is 100 to 200 MB (PatA1: 33
million entries), a whole plan several GB.

:meth:`~pyRadPlan.io.VoxelplanImporter.load_dij` (or ``load_plan(..., load_dij=True)``)
returns a :class:`~pyRadPlan.dij.Dij`:

* every field of the plan needs a ``.dij`` (no subsets: the matrix must belong to the whole
  steering information);
* the columns follow the bixel order of the imported steering information, i.e. the order of
  its weights. For photons this is the row order of the files; for particle plans the rows are
  grouped into rays, which permutes the columns. The beamlet positions, raw energies and
  number of beamlets of every ``.dij`` are checked against the steering rows (a ``ValueError``
  names the field). Energies are compared before machine-energy snapping, with an absolute
  tolerance of 0.001 for text/float32 rounding;
* the grid is the CT grid (also the dose grid); a ``.dij`` with other dimensions raises a
  ``ValueError`` (no resampling);
* the dij holds the dose **per fraction**: the values are divided by the number of fractions
  of the plan (``dose_convention="total"``), so the ``.bwf`` weights as fluence give KonRad's
  total dose, and ``Dij.compute_result_ct_grid(weights, num_of_fractions=pln.num_of_fractions)``
  reproduces it;
* the values are ``float32`` with ``int32`` indices; building the matrix needs about twice its
  size in memory. ``load_data`` does not load it; the GUI import dialog offers it as an
  unchecked option with the size of the files.

``pyRadPlan.io.voxelplan._readers.read_dij`` and ``read_dij_header`` (header and beamlet
blocks without the entries, for cheap checks) read a single file.

.. _voxelplan_isocenter:

Isocenter of a ``.dij``
^^^^^^^^^^^^^^^^^^^^^^^

The ``.dij`` header holds no isocenter, and KonRad does not always compute a matrix around the
``Target Point`` of the ``.pln``. For PatA1 (plan 101, seven photon fields) the forward dose of
a field correlates with the dose of its ``.dij`` at r = -0.23 to 0.44 with the target point of
the ``.pln`` (world (-2.6, 62.7, 10.6) mm), but at r = 0.96 to 0.98 around the DICOM world
origin (0, 0, 0). For hn-20 (a plan with ``.dij`` only) the target point is at (-2.1, -6.3, 0)
and the matrices were computed around the origin as well. For the quasimodo plans (no ``.dij``)
the target point of the ``.pln`` is right.

The importer therefore estimates the isocenter from the ``.dij`` files
(``pyRadPlan.io.voxelplan.dij_isocenter``). The dose of a beamlet lies on a line through the
source, the line of the beamlet at the BEV position ``(x, y)`` passes through
``isocenter + offset(x, y, gantry, couch)``. For the 12 beamlets closest to the beam axis of
every field the voxels with more than 60% of the maximum are fitted by a weighted line, and
the isocenter follows from a linear least squares problem. The result is reported with the rms
distance of the lines (PatA1: isocenter (-0.9, 0.0, -0.1) mm, rms 1.0 mm; hn-20: (-0.1, 0.2,
0.0) mm, rms 0.7 mm; with the opposite lateral sign the rms is 10 to 13 mm). The estimate needs
at least two fields and reads about 100 small blocks per field (seconds over a network share);
the importer keeps it per plan.

``load_plan(..., isocenter=...)`` chooses the isocenter of the beams:

``"auto"`` (default)
    Plans with ``.dij`` files for their fields: the target point of the ``.pln`` if the
    estimate lies within 2 mm of it, else the world origin if the estimate lies within 2 mm of
    it, else the estimate. If the result differs from the target point by more than 2 mm, a
    warning (shown in the GUI) and a note in ``info["notes"]`` say so. An estimate with an rms
    above 3 mm keeps the target point (with a warning), and an estimate that is not possible (a
    single field) is only noted. Plans without ``.dij`` use the target point, as before.
``"pln"``
    The target points of the ``.pln`` (one per field).
``"dij"``
    The estimate (``ValueError`` without ``.dij`` files).
a 3-vector
    The isocenter in world (LPS) coordinates in mm, for all beams.

``info["isocenter"]`` holds the ``mode``, the ``source`` (``"pln"``, ``"origin"``, ``"dij"``,
``"explicit"``), the estimate and its rms.

``.dij``-only plans
^^^^^^^^^^^^^^^^^^^

About 35 KonRad folders (cervix, hn, prostate and others) have ``S_<n>.dij`` files but neither
``.stf`` nor ``.bwf``. The header is then the only steering information: a field without
``.stf`` and without ``.bwf`` takes its beamlets (``x``, ``y``, energy) from the ``.dij`` and
its gantry angle from the first header float as ``(-header[0]) mod 360`` (PatA1: header -50 for
gantry 50; hn-20: 0, 50, 80, 155, 205, 280, 310 as in the ``.pln``). The pln angle is
preferred; a difference of more than 0.5 degree is warned about. The second header float is
probably the couch angle; it is 0 in all data seen and is only used (with a warning, its sign
is unverified) if it is non-zero and the ``.pln`` has no angle. Such plans import without
weights; ``load_dij`` gives the matrix and the bixel order of the imported steering information,
and ``has_steering`` is true for them in ``list_plans()`` and in the GUI catalog. For
photon plans with ``.bwf`` and ``.dij`` the ``.bwf`` rows are kept and compared with the
``.dij`` (a warning if they differ); a particle plan with ``.bwf`` and ``.dij`` but no ``.stf``
takes the rows and energies of the ``.dij``.

``.dvh`` reference DVHs
^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

    Integrated, complete (not 'exclusive') dose volume histograms
    for targets and organs at risk (relative volume in %)

    Dose (Gy); CONTOUR; NT; OAR; TARGET
      0.000;   0.000; 100.000; 100.000; 100.000

:meth:`~pyRadPlan.io.VoxelplanImporter.load_reference_dvh` returns the structure names, the
dose axis and the volumes (relative, in %) as an array of shape ``(n_dose, n_voi)``. It is
meant for validation.

``.mlc_th`` fluence per field
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Text with ``x-resolution [mm] = 10.000``, ``y-resolution``, ``x-count = 54``, ``y-count = 54``,
``data:`` and then rows of floats. The reader returns the resolution, the counts and the 2D
array; it is not converted.

Validation and known limitations
--------------------------------

The importer was checked against the quasimodo phantom with the following findings.

Structures
    ``.vdx`` and ``.voibits`` agree with Dice coefficients of 0.96 to 1.00. The ``.voibits``
    layout for more than 8 VOIs is unverified.

Dose-volume histograms
    The DVHs of plans 112 and 114 computed from the imported structures and doses reproduce
    KonRad's ``.dvh`` (target D50 59.9 vs 60.0 Gy). The 2009 plans 105-109 need
    ``quasimodo101.voi`` as structures (see above).

Missing or stale steering files
    Plan 108 has no ``.stf``, but its ``.bwf`` matches the ``.stf`` of plan 107 position by
    position (likewise 113 and 112). The importer borrows such an ``.stf`` with a warning.
    Plans 105, 106 and 109 have no matching ``.stf`` and import without weights. The
    ``.stf`` of plan 101 has other gantry angles than its ``.pln``.

Machine ``siemens`` (protons)
    The ``siemens`` stf machine of the proton plans is the HIT prototype proton beamline. Its
    energies lie within 0.44 MeV of the HIT proton energy table (matRad ``protons_HITfixedBL``
    and ``protons_HITgantry``), at about every second HIT energy. Pass such a machine with
    ``machine=`` and ``energy_tolerance=0.5``. With pyRadPlan's Generic proton machine, the
    energies deviate by up to about 3 MeV (``energy_tolerance=5`` is needed).

Isocenter of the dose influence matrices
    Verified on PatA1 and hn-20 (see :ref:`voxelplan_isocenter`): the ``.dij`` files were
    computed around the world origin, not the target point of the ``.pln``. The isocenter
    estimate has a precision of about 1 mm and needs two or more fields with a ``.dij``; the
    couch angle of ``.dij``-only plans is unverified (always 0 in the data seen).

Forward dose with KonRad weights
    The forward dose of plan 108 with the KonRad weights correlates with KonRad's ``_dc.h5`` at
    r of about 0.975 inside the dose region. There is a constant factor of about 2.7 to 2.8
    between the ``.bwf`` weights and pyRadPlan's fluence (the unit of the ``.bwf`` weights is
    unknown). KonRad's spots appear narrower than those of both machines.

``hcl`` plans
    The ``.stf`` files of plans 112, 114 and 680 (machine ``hcl``) carry a constant energy per
    field (160 or 200) and a varying fourth column (10-140, meaning unknown, maybe depth or
    range shifter). The importer warns about this column; a recalculation of these plans is
    not meaningful.

Photons
    Photon plans of the ``siemens`` machine (6 MV) should match the photon Generic machine
    reasonably well. Photon energies are snapped to the closest machine energy.

Unverified details
    Non-little-endian ``byte_order`` values, the ``.voibits`` layout for more than 8 VOIs, the
    meaning of the unknown ``.stf`` columns and of target dose-volume points in the ``.cst``.
