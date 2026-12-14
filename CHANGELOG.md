# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Probability of Lesion Origin (POLO) biological risk model: `POLO` and `LinearPOLO` quantities, `NTCPPOLO`, `HellingerPOLO`, `LogSumExpConvPOLO`, and `HellingerConvPOLO` objectives, and TG119 example script (`pencilbeam_proton_polo.py`)
- POLO quantities take a `dose_threshold` (default 2.0 Gy): below it the model is treated as undefined, matching the dose domain the model was fitted on (Bahn et al. 2020). `POLO` returns 0 there, `LinearPOLO` returns `-inf`
- The POLO objectives take a `dose_threshold` as well and forward it to their quantity. `NTCPPOLO` and `HellingerPOLO` default to 2.0 Gy, the index filter of Ortkamp et al. (2026, Sec. 2.3). `LogSumExpConvPOLO` and `HellingerConvPOLO` default to 0.0 and so deviate from the paper: with the filter the set of voxels they sum over depends on the fluence, which makes them discontinuous and non-convex in it (a voxel crossing the threshold enters with a linear predictor of about -26). `LogSumExpConvPOLO` could then lower itself by taking the dose out of the plan, target included, and `HellingerConvPOLO` stalled the line search. `HellingerConvPOLO` sums the linear predictor without the model's intercept: the constant of -26.3 per voxel made a solver's relative stopping criterion fire early (TG119: 37 instead of 199 iterations)
- POLO quantities evaluate the model on the course dose, `num_of_fractions` times the per-fraction dose of the dij, since the model was fitted on course dose. `num_of_fractions` is a required argument; during optimization `PlanningProblem` supplies it from the plan through the quantity resolver's context, independently of `Plan.dose_convention`
- Quantities can warn about a plan outside the conditions their model was fitted for (`FluenceDependentQuantity.check_fit_domain`, given the objective regions using the quantity). The planning problem logs the warnings and reports them, so the GUI shows them. POLO warns about an objective region inside a GTV, or without any voxel of its risk structure (e.g. when overlap handling removed it), and about a plan whose radiation mode is not protons. Quantities receive the structure set before overlap priorities are applied, so POLO's risk structure keeps the voxels overlap handling removes from it as an objective region. Regions whose name another structure shares are named by their cst index in the warnings
- `ParameterMetadata(kind="voi_reference")` marks an objective parameter holding a VOI name. The objective editors of the Qt GUI and of the web version show such parameters as a dropdown of the structure set's VOIs, with a name missing from the structure set marked as such (`objectives.catalog` describes them with the field type `voi_ref`). The POLO objectives' `risk_voi_name` uses it, so the risk structure can be chosen there. A `risk_voi_name` matching several structures raises instead of using the first
- `Objective.quantity_params` declares which objective fields are forwarded to the constructor of its quantity. `QuantityResolver` forwards only declared fields. Objectives requesting different values get independent instances of the quantity, keyed by `QuantityResolver.key` (e.g. `"polo[risk_voi_name='Core']"`), which share their dependencies
- Objectives check that they can be evaluated on their quantity (`Objective.accepts_quantity`, `Objective.compatible_quantities`): a quantity lists the parameters only an objective can supply (`RTQuantity.required_objective_params`), and an objective may restrict its quantities (`Objective.allowed_quantities`). `polo` and `linear_polo` need `risk_voi_name`, so they can only be used with the POLO objectives, which in turn accept only their own POLO quantity. The objective editors of the Qt GUI and the web version offer only compatible quantities, and "Change all quantities" leaves objectives that cannot use the chosen quantity unchanged
- `FluenceDependentQuantity.compute` moves the fluence onto the quantity's own array namespace and device when it differs, so quantities can be evaluated on an optimization result (which `PlanningProblem.solve` returns as NumPy) after being constructed on a GPU backend
- GUI and web version: Export… in the last column of the workflow panel asks what to export and then which parts: DICOM (CT series, structure set as RTSTRUCT or SEG, the RT (Ion) Plan of the active result and RTDOSE files that reference each other, optionally with DVHs and anonymized), binary images (the CT, one mask per structure and the doses as NIfTI, NRRD or MetaImage, a folder Import Binary Patient reads back) or a workspace file of the chosen objects. File > Export DICOM… and Export Binary… open the second step directly. The web version downloads one zip archive and cannot write binary images. Application protocol: `export.options`, `export.bundle`
- `DicomExporter(export_ct=False)` writes the other objects without the CT series: the CT still gives them their geometry and DICOM identifiers, and a structure set references the CT series the CT was imported from (not when anonymizing)
- `dicom-codecs` extra (`pip install "pyRadPlan[dicom-codecs]"`, python-gdcm): decodes compressed DICOM images (JPEG, JPEG-LS, JPEG 2000) on import; part of the standalone desktop app
- Web version: Load Folder (File menu and Workflow panel) imports a DICOM folder chosen in the browser, as Import DICOM does in the desktop GUI: the CT series, structure set and dose are picked in the same dialog; files of the folder that are not DICOM are not uploaded. Application protocol: `data.scan_dicom`, `data.import_dicom`, `data.discard_dicom`
- `pyRadPlan.analysis.gamma_index`: 3D gamma index of an evaluated against a reference dose distribution (default 3 % / 3 mm, global, 10 % threshold), with a global or local dose difference criterion, an optional normalization dose (e.g. the prescription) and evaluated distributions on a different grid (`evaluated_resolution`, `evaluated_offset`). The evaluated dose is trilinearly interpolated and searched on spheres `dta / interp_fraction` apart up to `max_gamma * dta` (Wendling et al. 2007, as in pymedphys); it runs on numpy, cupy, torch and jax arrays (on jax, the array shapes it computes with are padded to a few sizes, so that new doses reuse the compiled operations). It returns a `GammaResult` with the gamma map (NaN where not evaluated), the criteria, `pass_rate(mask)`, `values(mask)` and `criteria_label()`. A running computation stops on request of the active `ComputeControl` (`observe_control`); the new `pyRadPlan.core.checkpoint()` offers this cooperative pause/stop point to code outside a `ProgressReporter`
- GUI: the plan analysis window ("Analyze plan", now titled "Plan Analysis") has a working Gamma Analysis tab: reference and evaluated quantity, criteria and search step, the gamma map or the dose difference over the CT with structure contours, a gamma histogram and pass rate, mean and maximum gamma per structure. It computes in the background, and Compute turns into Stop meanwhile
- Web version: the analysis window is opened with "Analyze plan" and titled "Plan Analysis", as in the desktop GUI, and its Gamma Analysis tab works as in the desktop GUI (application protocol: `analysis.gamma`). The browser computes single-threaded, so the tab starts with the search step DTA / 3 instead of DTA / 10, about ten times faster; the finer step can still be chosen
- `analysis_viewer(..., resolution=..., gamma=..., gamma_quantities=...)` compares several doses, takes the voxel size for numpy input and opens on the gamma tab with a precomputed `GammaResult`
- Documentation: a user guide page on the gamma index analysis; the FRED example compares FRED with the pencil-beam engine in a gamma analysis
- AI beamlet dose engine (`"AIBeamlet"`, research feature, not for clinical use): a trained model predicts the dose of each beamlet, selected with `pln.prop_dose_calc = {"engine": "AIBeamlet", "model": "<org>/<model>"}`. The model is taken from disk or downloaded from the HuggingFace Hub when a calculation runs; a downloaded model runs only once trusted (see below). `max_batch_size`, `ensemble_size` and `dose_threshold` tune the calculation. Setup scenarios are supported, range and CT-phase scenarios are refused
- AI dose-calculation models declare in their `model_config.json` the quantities they predict (e.g. physical dose, its variance and LET), their sampling grid, the radiation mode they were trained for and the packages they need (`metadata.requirements`); their preprocessor runs the prediction with `predict(model, model_input)`. The engine is listed without contacting the hub and checks only models already on disk: a plan naming one trained for another radiation mode, or one whose packages are missing, is refused with the reason. Where no model can be downloaded (no `huggingface_hub`, as in the web version) it is listed only with a usable model on disk
- `pyRadPlan.ai.modelhub.trust_model("<org>/<model>")` downloads a model without running it and records a hash of its code, so it may run without `settings.ai.modelhub_trust_remote_code`; `untrust_model` and `is_trusted` manage the records
- GUI and web version: the configuration dialog of the AI beamlet engine suggests the fitting models found on disk and, in the desktop GUI, on the configured hub organization; the dialog opens at once and the hub suggestions are added when they arrive. Any other id can still be typed
- Documentation: a user guide section on AI dose calculation and the `ai_dosecalc` tutorial
- Outcome objectives (research feature, not validated clinically) steer a plan by a probability predicted from its dose, e.g. an NTCP. `OutcomeModel` uses a torch model from the model hub (e.g. a CNN on the dose distribution), whose preprocessor implements the new `pyRadPlan.ai.modelhub.OutcomePreprocessor`; a downloaded model runs only once trusted with `trust_model(...)`. `OutcomeLR` (logistic regression, analytic gradient) and `OutcomeSklearn` (any binary scikit-learn classifier with `predict_proba`, finite-difference gradient) use dose and geometry features of segments (`FeatureOutcomeObjective`). `monitor_only` records the probability without steering the plan, and `warmup_iterations` does the same for the first iterations. The optimizer works on the dose of one fraction: with the plan's total-dose convention the model gets the dose of the whole course automatically, with the per-fraction convention pass `num_of_fractions` for a model trained on total-course dose. Outcome objectives are created in code: the GUI, the web version and the AI planning agents do not offer them, but display one set in code. `OutcomeObjective` is the base class for own models
- `pyRadPlan.ai.modelhub.load_pyanno4rt_model` loads an outcome model trained with pyanno4rt as estimator and feature specification (`OutcomeModelSpec`), from `<label>/model.sav` or `<label>/predictor.*`. The feature order is taken from the model folder's `configuration.json`, else from the estimator or the header of the training table; models trained with feature preprocessing other than identity are refused. Segment area and sphericity equal pyanno4rt's values only when the x and y resolutions of the CT are equal. Needs `scikit-learn`, which is not installed with pyRadPlan
- `VOI.overlap_handling`: `"cut"` (default) removes the voxels of overlapping VOIs with a higher priority as before, `"keep"` keeps the VOI's voxels while it still cuts VOIs of lower priority, and `"ignore"` leaves the VOI out of the overlap handling, e.g. for a helper VOI that hands the whole dose to an outcome objective
- `Objective.setup(ct, cst)` is called by the planning problem with the CT and the structures before the optimization, and `Objective.report_info()` returns data an objective collected during it, found in `opt_info["objective_info"]` (e.g. the probability history of an outcome objective)
- Documentation: a user guide section on outcome model objectives and the tutorials `ntcp_optimization_tg119`, `ntcp_optimization_xero_cnn` and `ntcp_optimization_xero_lr`
- Photon leaf sequencing: `pyRadPlan.run_sequencing(result, pln, stf, dij)` turns the optimized fluence of a photon plan into deliverable MLC segments. The sequencers of Xia (`"xia"`, reducing levels or sliding window), Siochi (`"siochi"`) and Engel (`"engel"`) are selected and configured in `pln.prop_seq` (`sequencer`, `num_of_levels`, `mode`); `pyRadPlan.sequencing.sequencer.get_available_sequencers` lists them. The result keeps the optimized quantities and gains the delivery sequence `result.sequence` and, with a dose influence matrix, the dose of the fluence the segments deliver (their open area over each beamlet) as `physical_dose_sequenced` with its per-beam counterparts
- Photon machines (`PhotonLINAC`) can define their MLC (`mlc`: leaf width, number of leaf pairs, orientation X or Y). Sequencing then places the segments on the leaf rows of the machine and refuses a field that does not fit its leaf bank; `MLC.full_leaf_positions()` gives the positions of all leaves of the device
- Delivery sequences have their own data model in `pyRadPlan.result`: a `Sequence` holds one `BeamSequence` per deliverable beam, made of `Segment`s that deliver a weight in one `MachineState` (step and shoot) or while moving linearly from a start to an end state (sliding window, arcs); a state holds the MLC, the jaws and optionally gantry and couch angle. Leaf speed, gantry speed and dose rate follow from a segment's `duration`. `BeamSequence.from_shapes` builds a step-and-shoot sequence from MLC shapes and weights, `BeamSequence.control_points()` gives the DICOM-like list of control points with cumulative weights
- `ApertureInfo` (`sequence.aperture_info(stf)`) relates a sequence to the beamlets of the steering information: the beamlet weights the apertures deliver (`bixel_weights`, by open area within the jaws, so also for leaf positions between beamlet edges and leaves wider than the beamlets), their derivative with respect to weights and leaf positions (`bixel_jacobian`), and the variable vector with its bounds for an optimization over apertures (`to_vector`, `bounds`, `update`, `to_sequence`)
- matRad results with `apertureInfo` are imported as delivery sequences and exported again; with `save_data(..., result=result, stf=stf)` the export also holds what matRad derives from the beamlets (shape masks, beamlet index maps, leaf travel limits), as long as the leaves are as wide as the beamlets
- The `photonSingleBixel` steering generator accepts `beam_sequences` (one `BeamSequence` per beam), so a sequenced plan or a field defined by hand can be recomputed with the field-based forward dose calculation. Segments with moving leaves or jaws are sampled at intermediate states
- `pyRadPlan.plot_aperture_info` plots the MLC segments of a sequenced plan per beam, shaded by their weight, optionally with the optimized and the delivered fluence and dose next to each other. `pyRadPlan.plot_dose_comparison` plots two dose distributions and their difference on one slice
- GUI: photon plans can be sequenced. The plan panel has "Run sequencing" with a sequencer selection and its settings, the workflow panel a "Run Sequencing" button that sequences the current result, and "Show Sequence" in the Visualization panel opens the sequence viewer: per beam the MLC segments with playback, the delivered and the optimized fluence and their difference, and overlays of the leaf boundaries, the bixel grid and the target outline. The sequenced doses can be selected like any other quantity. `pyRadPlan.gui.launch_sequence_viewer` opens the viewer from a script. A saved workspace keeps the sequence of a result; Save Result does not export it yet
- Web version: sequencing as in the desktop GUI, with the same settings, the "Run Sequencing" button and the sequence viewer, which fills the screen on phones and in short browser windows
- Photon SVD pencil beam engine: `bixel_primary_fluence` selects how the machine's primary fluence enters bixel-based dose calculation: `"weighted"` (default, see Changed: the kernel is convolved once per beam and each bixel's dose is scaled by the mean primary fluence across it, which gets its total fluence right but not the fluence gradient across it), `"convolved"` (the primary fluence across each bixel is convolved with the kernel per ray) and `"uniform"` (unit fluence per bixel, the former default: the weights are then not machine weights, and accounting for the primary fluence is left to the user)
- `Dij.primary_fluence` records how a photon engine applied the primary fluence to the columns (`"uniform"`, `"weighted"` or `"convolved"`, `None` if unknown); it is kept in the matRad export. Photon sequencing logs a warning for a dose influence matrix with `"uniform"` fluence, whose weights it cannot deliver as planned

### Changed

- Photon SVD pencil beam engine: bixel-based dose calculation applies the machine's primary fluence by default (`bixel_primary_fluence="weighted"`), so the bixel weights are relative machine weights and an optimized fluence can be sequenced as it is. Before, every bixel had unit fluence, which changes photon dose influence matrices off the central axis: by a few percent for flattened beams, by tens of percent for flattening-filter-free profiles. `bixel_primary_fluence="uniform"` restores the former behavior, as does `use_custom_primary_photon_fluence=False` in plans that still set it. matRad's default does not apply the primary fluence yet
- Web version: loading data no longer speaks of uploading, as nothing leaves the browser. The first Load Folder in a tab explains that the files are loaded locally into the browser tab, before the browser's own prompt asks to "upload" them to the site; the Import DICOM dialog and the Load File / Load Folder tooltips say the same, and the log reads "Reading … into the Python runtime of this browser tab"
- pydicom 3.0 or newer is required (was 2.4.4): the DICOM export already used pydicom 3 API (`save_as(enforce_file_format=...)`) and failed with pydicom 2, and the DICOM import's decoder check uses `pydicom.pixels`
- The DICOM import reads the pixel data of CT series and RTDOSE files with pydicom instead of SimpleITK, so it runs unchanged in the web version; images, geometry and doses are the same as before. Compressed pixel data (JPEG, JPEG-LS, JPEG 2000) is decoded by python-gdcm from the new `dicom-codecs` extra, which the standalone desktop app includes. Without it, and always in the web version, loading such files shows a warning with the transfer syntax and what to do (install the extra, or decompress the files) instead of an error. Multi-frame (Enhanced) CT is refused with a message, and uneven slice spacing gives a warning
- Qt and web GUIs use the documentation's blue/cyan accents for panel headings, selections and focus, with a uniform background behind panels and logos in both light and dark mode
- Loading a model (`load_model`, the AI beamlet engine) decides by where the model came from whether its code may run, not by how it is named. A model folder you placed yourself now runs without `trust_remote_code` also when it is loaded by id, and is never refreshed from the Hub (an unpinned load by id could overwrite it before). `load_model` raises `UntrustedModelError`, a `ValueError`, for downloaded code that is not trusted
- **Breaking:** the `photonSingleBixel` steering generator no longer has the options `blds`, `field_shape` and `field_based`; fields are given as `beam_sequences` (see Added), and a plan that still sets one of the old options is refused with an error
- Steering generators warn about and ignore `prop_stf` entries they do not have; before, the warning never appeared and the value was stored unused
- A jaw with descending positions (upper edge first) is refused, and field-based photon beamlets refuse a beam limiting device with a collimator angle (`device_angle`), which they would have ignored
- `plot_slice` labels its axes with the LPS coordinate plotted on each
- The `gui` extra and the desktop bundle allow PySide6 6.12 from 6.12.1 on (`pyside6-essentials>=6.4,!=6.12.0,<6.13`); 6.12.0 stays excluded, as it segfaults or hangs while tearing down the GUI's widgets at interpreter exit (PYSIDE-3479, fixed in 6.12.1)

### Deprecated

- Photon SVD pencil beam engine: `use_custom_primary_photon_fluence` (also as matRad's `useCustomPrimaryPhotonFluence` in `pln.prop_dose_calc`), replaced by `bixel_primary_fluence`. `True` sets `"convolved"`, `False` `"uniform"`; a `bixel_primary_fluence` given at the same time takes precedence. Plans storing the old switch keep it through the engine configuration of the GUI and the web version

### Fixed

- Qt numeric controls reserve space for compact arrow buttons; on Windows 11 the penalty controls in Objectives and constraints no longer overlap their numbers
- Qt panel title styling preserves explicit widget fonts, including the bold, enlarged Gamma Analysis pass rate
- Photon SVD pencil beam engine: the absolute dose depended on `int_conv_resolution`. The first entry of the tabulated kernels is the kernel integrated over the central disc of radius `kernel_pos[1]` (0.5 mm), as written by the kernel fit, but it was sampled like a density, so it scaled with the resolution squared: open field doses were about 3 % higher at 0.25 mm and about 3 times higher at 1 mm than at the default 0.5 mm. The disc is now a fixed weight on the central pixel, which leaves doses at 0.5 mm unchanged and keeps them within 1 % at 0.25 and 1 mm, as in matRad

### Security

- Downloaded model code (in the local models folder, a `local_dir` or the HuggingFace cache) runs only once trusted with `trust_model(...)` or `settings.ai.modelhub_trust_remote_code = True`, which now also records the code it loads, so it keeps running after the setting is switched off. Models you downloaded before need to be trusted once. Before, a downloaded folder passed as `local_dir` ran without asking. When the code of a trusted model changes, e.g. after an update from the Hub, loading is refused until it is trusted again

## [0.10.2] - 2026-12-06

### Changed

- Packaging: license declared as SPDX `BSD-3-Clause` instead of the deprecated classifier (removes the setuptools warning on install); requires setuptools >= 77
- Web version on phones: the Plan panel comes before the slice viewer, right after the workflow
- Web version on touch screens: a finger dragged over the slice viewer scrolls the page instead of moving the image, and a pinch zooms the image around the pinch position (the page itself is not zoomed). Dragging a beam source marker still rotates the beam, and a double tap resets the view

### Fixed

- Web version on phones: the gantry and couch angles of the plan form each have their own labelled row; before, the couch angle label could end up in the field column between the two fields ([#81](https://github.com/e0404/pyRadPlan/issues/81))
- Web version on phones and in short browser windows (below 720 px wide or 600 px high, e.g. a phone in landscape): the DVH / QI window fills the screen and scrolls, so the controls, the DVH plot and the QI table can all be reached; before, the controls were cut off at the right and the plot and table were squeezed or hidden ([#81](https://github.com/e0404/pyRadPlan/issues/81))
- Web version on phones and in short browser windows: the Optimization Status window is pinned to the top and its objective plot shrinks to the screen height, so Pause and Stop stay reachable; before, they were cut off below the screen on a phone in landscape
- Web version on a phone in landscape: the slice viewer takes the visible height instead of sharing it with the logo and the visualization panel
- Web version on phones: the dose grid resolution fields wrap onto a second line instead of being squeezed until their numbers no longer fit
- Web version on phones: the logo on the loading screen is scaled to fit the loading screen box
- matRad machine files with several focus settings but no emittance data (e.g. HIT base data) can be loaded; before, the focus data were validated as one 2-D array and loading failed
- Empty MATLAB strings in machine metadata (`description`, `created_by`, `last_modified_by`, `data_type`, `created_on`, `last_modified`) are read as an empty string or no date instead of failing validation
- TOPAS: a machine without beam emittance or energy spectra (e.g. the generic helium and carbon machines) is refused with a clear error; before, writing the TOPAS input failed with a `TypeError`

## [0.10.1] - 2026-12-01

### Added

- GUI and web version: Help > Quickstart, a short guide to the first plan (open the TG119 phantom, choose radiation mode and beam preset, Calc. Dose Influence, Optimize, inspect the results); the web version notes that DICOM import is not available there, only native formats such as matRad `.mat` files
- GUI and web version: while nothing is loaded, File > Open Example Phantom > TG119 is highlighted as the place to start
- Web version: memory figures on the splash screen and in the status bar (WebAssembly memory the tab can allocate, Python memory, loaded native libraries and, where the browser reports it, the memory of the tab), and a warning when the browser can allocate less than 2 GB of WebAssembly memory, typically a 32-bit browser
- Web version landing page: the pyRadPlan and DKFZ logos, the colors of the documentation and a "Launch pyRadPlan (latest: vX.Y.Z)" button; the other channels follow in one line

### Changed

- Web version: the landing page opens the app after the countdown only in a suitable browser (WebAssembly, workers and at least 2 GB of WebAssembly memory); otherwise it shows a warning recommending a 64-bit browser
- Web version: the Pyodide packages are loaded in groups (numpy, scipy, then the rest) instead of in one call

### Fixed

- Web version: in the Edit VOI dialog, a tissue parameter edited just before Apply, Match base data, Relabel or Derive from model could come back after the operation and replace its result
- TOPAS: helium beams above 125 MeV/u had ranges that were too short, because TOPAS 4.0 builds its EM tables only up to 500 MeV total kinetic energy by default. `ParticleTOPASMCEngine` now writes `EMRangeMin`, `EMRangeMax` (9500 MeV) and `EMBinsPerDecade` into the physics settings, configurable through the new `em_range_min`, `em_range_max` and `em_bins_per_decade` attributes (`None` keeps the TOPAS default)
- TOPAS: the physics modules line of the beam setup file ended with a stray quote (`... "g4radioactivedecay""`)
- Web version: running out of memory during startup shows a short explanation with advice (close other tabs, or use a 64-bit browser) instead of a long traceback, and the start is retried once unless the tab can allocate little memory. A native library that failed to load ("dynamic module does not define module export function") counts as running out of memory. The failures seen in Firefox come from 32-bit builds, which can hold only 140 MiB of compiled code, less than loading scipy needs

## [0.10.0] - 2026-11-25

### Added

- `pyRadPlan.result`: `PlanResult` holds the quantities of a plan on the CT grid as `QuantityDistribution`s (`result.physical_dose.values` is a `sitk.Image`), the per-beam quantities (`result.beam.physical_dose[i]`), the per-scenario quantities with their labels (`result.scenario.physical_dose[i]`, `result.scenario_labels`), the fluence and a summary of the solver information. All quantities of a result share one grid and agree in their number of beams and scenarios. It is saved and loaded by the IO backends and is the result the GUI works with. A matRad `resultGUI` is read with `PlanResult.from_matrad` (as the `.mat` importer does), which translates the matRad field names (e.g. `RBExDose` to `rbe_x_dose`) and places the cubes on the CT grid
- GUI and web version: the data cursor of the DVH view also shows a horizontal line at the mouse pointer and its volume in the readout
- Experimental web version of the GUI in `web/`: pyRadPlan runs in the browser with Pyodide (numpy backend), without a server. It mirrors the desktop GUI (plan form, objectives, dose influence, optimization with scipy or ipax, slice viewer, DVH and quality indicators, workspace load and save) and uses a 5 mm dose grid by default. Not available in the browser: image and DICOM import, Monte Carlo engines, IPOPT, GPU backends and the AI features; pickle files cannot be loaded there, because unpickling runs code from the file (saving them works). On tablets the configuration panels form a collapsible row above the viewer; on phones all panels are stacked in one column with only the workflow and the viewer expanded at first
- `pyRadPlan.app`: a session layer without Qt (`Session`, `Workspace`, `dispatch`) that holds the workflow logic of the GUIs. The desktop GUI and the web version both run on it. Hosts can refuse pickle loading and process-wide settings changes (`SessionManager(allow_pickle=..., allow_global_settings=...)`)
- Documentation: an imprint and a privacy policy covering the documentation and the web version, linked from the footer of every documentation page, the README, the web version's landing page, Info panel, About dialog and first-visit notice, and the desktop GUI's About dialog
- Web version: the landing page opens the newest release after a 5 s countdown, which the visitor can cancel ("Stay on this page", or `?stay` in the URL)
- Documentation: a FAQ section on the Help and support page, starting with the GUI failing to start on Windows with an outdated Visual C++ Redistributable
- `CT.dicom_info`: a new `DicomInfo` model (`pyRadPlan.ct`) holding patient, study, frame of reference and source series metadata. It replaces matRad's `dicomInfo` and `dicomMeta` structs, which were dropped on import, is filled by the DICOM and matRad importers and written back to `.mat` files as `dicomInfo`
- DICOM export keeps the patient, `StudyInstanceUID` and `FrameOfReferenceUID` of the source CT (series and SOP instance UIDs are always new) and accepts `DicomExporter(path, metadata=..., anonymize=True)` to override metadata or anonymize consistently. `save_data` forwards such options via `exporter_options`
- `dicom-validator` in the `dev` extra; the export tests validate exported CT, RTSTRUCT, RTDOSE and SEG files against the DICOM standard (skipped when the standard cannot be downloaded)
- DICOM export: `DicomExporter(path, overwrite=False, roi_interpreted_types=None)`. Exporting into a directory that already contains DICOM files raises `FileExistsError` unless `overwrite=True`, which deletes exactly those DICOM files (top level only) before writing, so no stale slices remain. `roi_interpreted_types` maps ROI names to a Defined Term of RT ROI Interpreted Type. `pyRadPlan.io.dicom.find_dicom_files` lists the DICOM files of a directory
- GUI: saving a structure set or a result as DICOM asks before replacing DICOM files that already exist in the chosen folder (`prepare_save_path` of `pyRadPlan.app` raises `PreconditionError(code="exists")` unless `overwrite=True`)
- DICOM export of results: `save_data(..., format="dcm", result=result, pln=pln)` writes the dose quantities of a `PlanResult` as RTDOSE files (`physical_dose` as Dose Type `PHYSICAL`, `rbe_x_dose` as `EFFECTIVE`); other quantities and non-nominal scenarios are skipped with a warning. `per_beam_doses=True` adds one `BEAM` RTDOSE per beam (`result.beam_quantities`). The Dose Summation Type follows `pln.dose_convention` (`FRACTION` for per-fraction, `PLAN` for total doses)
- GUI and web version: "Save Result" exports the physical and RBE-weighted doses as DICOM together with the CT and the RT (Ion) Plan of the active result, which the RTDOSE files reference (one folder per result when doses of several results are selected); other quantities are skipped
- DICOM import of RT Ion Plans: `DicomImporter.list_plans()` and `load_plan()` return steering information, spot weights (`weights`, also as `result.fluence` of a `PlanResult`) and an `IonPlan` from the IEC 61217 geometry; each spot gets the focus closest to the Scanning Spot Size of its own layer, and `load_data()` includes them. Proton, helium, carbon and oxygen plans, the patient positions HFS/HFP/FFS/FFP, range shifters and a meterset in particles (NP) or in MU with a `particles_per_mu` calibration are supported. Weights are in units of 1e6 particles, as the dose engines interpret them (a meterset in MU gives `weight = MU * particles_per_mu / 1e6`). Photon RT Plans are listed but raise `NotImplementedError` on load
- DICOM export of ion plans as RT Ion Plan (`RTPLAN.dcm`, plan intent RESEARCH, unapproved) from `stf`, spot weights (`weights=` or `result.fluence`) and `pln`, for Head First Supine, also without CT or dose (`save_data(..., format="dcm", pln=pln, stf=stf, weights=w)`). Spot weights are written as numbers of particles per fraction (`w * 1e6`, dosimeter unit NP). The RTDOSE files of the same export reference the plan, and the plan references the exported RTSTRUCT. New exporter option `export_plan` (default True). The GUI's DICOM result export includes the plan
- DICOM export of photon plans as RT Plan (`RTPLAN.dcm`, plan intent RESEARCH, unapproved, Head First Supine) from `stf`, weights optional. Field-based beams with beam limiting devices are exported with jaws (`ASYMX`/`ASYMY`) and multileaf collimators (`MLCX`/`MLCY`); bixel-based beams give an open field around the weighted bixels and warn that the plan is not deliverable (no leaf sequencing). No meterset is written because photon weights have no calibration to MU. The RTDOSE files of the same export reference the plan
- Lossless JSON serialization of the data models: `model_dump(mode="json")`, `model_dump_json()` and `model_validate` / `model_validate_json` now round-trip `CT`, `StructureSet`, plans, `SteeringInformation`, `Dij` and `PlanResult` (also through `validate_ct`, `validate_cst`, `validate_pln`, `validate_stf`, `validate_dij` and `validate_result`; plain constructors do not decode JSON dumps). Arrays are written as plain JSON lists, sparse matrices as CSC components and images with their geometry and pixel type, as tagged `{"__array__": ...}` dictionaries; NaN and infinity are written as strings, so the output is standard JSON. `pyRadPlan.core.encode_tree` / `decode_tree` apply the same encoding to plain dictionaries such as dose calculation results, with pluggable leaf encoders for other storage backends
- Analysis exports: `DVH`, `DVHCollection` and `QICollection` have `to_json(path)`; DVHs write `to_rows()` / `to_csv(path, kind="cumulative"|"differential", absolute_volume=False)` (collections as one dose column plus one column per structure when the dose points are shared, otherwise as long format with a `structure` column and the doses in the unit of the first DVH; DVHs in incompatible units raise `ValueError`), and `QICollection.to_rows()` / `to_csv(path)` hold the table of the GUI QI widget, which now uses it. `DVH.total_volume` (cm3) is set by `DVH.compute` for SimpleITK doses. `DVH` units now serialize to JSON and validate back from strings
- DICOM export option `DicomExporter(path, dvh=True)` adds the RT DVH module to each RTDOSE (one cumulative DVH per ROI of the RTSTRUCT exported in the same call, in cm3, with minimum, maximum and mean dose), computed on the dose grid; without an RTSTRUCT it warns and skips the DVHs
- HDF5 import/export backend (`.h5`, `.hdf5`, format `"hdf5"`, `pyRadPlan.io.hdf5`) storing a complete workspace (`ct` with `dicom_info`, `cst` with objectives, `pln`, `stf`, `dij`, `result` (`PlanResult`), the named results of a GUI workspace, weights and any plain extra objects) losslessly and without pickle: loading never executes code. Objects are stored as JSON trees with the sparse matrices, images and arrays of 4 KiB and more as HDF5 datasets (gzip level 1 above 64 KiB; smaller numeric arrays stay inline in the JSON tree, which avoids one dataset per ray vector of a stf; a structure set on the saved CT references it instead of storing it again), the layout is documented in `pyRadPlan.io.hdf5`. Objects that cannot be rebuilt are skipped with a warning (`Hdf5Exporter(path, strict=True)` raises instead; the GUI workspace save uses it)
- `pyRadPlan.io.ExportBundle`: a typed container (dataclass) with the optional fields `ct`, `cst`, `pln`, `stf`, `dij`, `result` (`PlanResult`), `weights`, `dose` and `extras`. `bundle.save(file_name, format=None, **exporter_options)` saves it, `ExportBundle.load(path)` loads a file (unknown objects go to `extras`), `to_dict()` returns the objects that are set, and `save_data` accepts a bundle as its `data` argument
- Every exporter declares the objects it stores in `BaseExporter.supports` (`ct`, `cst`, `dose` for npz and the image formats; additionally `result`, `pln`, `stf`, `weights` for DICOM; `ANY_OBJECT` for mat, pickle and HDF5; the default of the base class is `ANY_OBJECT`, so exporters registered by users keep receiving every object). `save_data` passes only supported objects to the exporter (a format that stores a dose but no result gets the physical dose of a `result`) and issues one `UserWarning` per call naming the objects the format cannot store, e.g. "The npz format cannot store pln, stf, dij; they were not saved."; if nothing supported is left it raises `ValueError`. `None` entries are ignored
- Monte Carlo input export: `save_data(..., format="topas")` and `format="fred"` (`TopasExporter`, `FredExporter` in `pyRadPlan.io.mc`, directory targets, also selected by the extensions `.topas` / `.fred`) write the simulation inputs of an ion plan (CT/patient, beam and run files of TOPAS; the `inp` tree of FRED) from `ct`, `pln`, `stf` and spot weights (`weights=` or `result.fluence`) without running or installing the Monte Carlo code. The engine is configured from `pln.prop_dose_calc` (dose grid, histories, ...), `exporter_options` such as `num_histories` override it, and existing input files raise `FileExistsError` unless `overwrite=True`. The dose engines gain `write_inputs(ct, cst, stf, weights, directory)` for this; FRED inputs are one run of the whole plan, not one per beam. A FRED forward calculation with `external_calculation` no longer fails when finalizing the dij
- 4D export and import: NIfTI, NRRD and MetaImage write a 4D CT and 4D dose as one 4D image file (phases along the 4th axis) and read it back as a 4D CT with identical geometry; the npz backend stores 4D CT, dose and structure sets; the DICOM export writes one CT series per phase into the same folder (shared Study and Frame of Reference UIDs, own Series Instance UIDs, Series Description `pyRadPlan CT phase k/N`, Temporal Position Identifier and Number of Temporal Positions). The DICOM importer reads CT series with distinct temporal positions that share frame of reference, slice count and geometry as one 4D CT (otherwise it imports the largest series with a warning). RTSTRUCT and SEG exports hold the first phase (with a warning) and reference the first series; the importer repeats those structures on every phase
- Overlap-preserving segmentations for NIfTI, NRRD and MetaImage: the exporter option `segmentation="auto"|"labelmap"|"layers"` (`save_data(..., exporter_options={"segmentation": ...})`). `"layers"` writes a 3D Slicer segmentation `cst.seg.nrrd` (layers as first axis, `Segment<i>_ID/_Name/_LabelValue/_Layer/_Color/_Extent`) for NRRD and a 4D one-hot image with one channel per VOI for NIfTI and MetaImage, both with the JSON sidecar; `"labelmap"` (default, as in earlier versions) writes a label map, `"auto"` a label map unless VOIs overlap. The importers read label maps, Slicer segmentations with layers and one-hot images; 4D structure sets are written as one file per phase (`cst_phase<N>`). An export into a folder removes the structure set files of earlier exports there (`cst.<ext>`, `cst.seg.<ext>`, `cst_phase<N>.<ext>` and the `.json` sidecars), which would shadow it on import
- Example `utils_export.py`: exporting a plan as DICOM (CT, RTSTRUCT, RTDOSE with DVHs, RT Ion Plan) and importing it again, HDF5 workspaces, lossless JSON, Slicer segmentations, DVH and QI tables and Monte Carlo inputs

### Changed

- **Breaking:** `fluence_optimization` returns a `PlanResult` instead of the fluence vector, which is available as `result.fluence`. `Dij.compute_result_ct_grid`, `Dij.compute_result_dose_grid` and `calc_dose_forward` return a `PlanResult` instead of a dictionary of images; their `"<quantity>_scenario"` lists are `result.scenario_quantities`
- `fluence_optimization(..., scenarios=True)` also reports the optimized quantities of every scenario (`result.scenario_quantities`)
- GUI and web version: the workspace keeps every result on its own. A snapshot, an imported dose and the result being worked on are separate results (`Workspace.results`, `add_result`, `remove_result`, `active_result` in `pyRadPlan.app`, also on the desktop GUI's `WorkspaceManager`; `workspace.result` is the active one), each with its own beams, scenarios and scenario labels. Optimizing or recalculating replaces only the active result, and a recalculation no longer leaves quantities of the previous doses behind. The viewer, the analysis window and the reference dose of an objective list the quantities of all results, e.g. `dose (protons_30fx)`. An imported dose keeps its own grid, is shown resampled onto the CT, and a dose loaded together with a patient is listed as `dose (imported)`. Save Result exports the quantities of all results. Saved workspaces store all results; workspaces saved with earlier versions are split into their results when loaded. Any name can be used for a snapshot, including `beam` and `scenario`. Loading a result or a dose without a CT adds it to the results of the current patient instead of replacing them
- GUI: replacing the CT marks the dose influence matrix and the result as outdated
- GUI: the engine settings dialog no longer shows `dose_grid`, `mult_scen`, `bio_model`, `voxel_sub_ix` and `select_voxels_in_scenarios`; the plan form sets them
- GUI: a plan that leaves the dose engine to its radiation mode keeps doing so when it is applied
- GUI: file dialogs take their formats from one table. NIfTI is the default format for result images, DICOM folders are loaded with Load Folder only, and a file name ending in another format's extension is refused instead of getting a second extension
- GUI: a structure edited while a computation runs is updated when the computation ends
- GUI: a dose-only `.npz` file can be loaded as a dose
- GUI: structures are addressed by position, so a structure set with duplicate structure names can be edited; a structure edit queued during a computation is dropped if another structure set was loaded meanwhile
- Replacing a structure's mask marks the dose influence matrix as outdated
- Optimization starts faster: resampling the structure set onto the dose grid no longer computes the voxel indices and shape statistics of every structure on the CT grid first (about 4.7 s down to 1.4 s for one carbon beam on the LIVER phantom)
- GUI and web version: "Save CST" offers "NRRD Slicer segmentation, keeps overlaps" next to the label maps, and HDF5, which keeps the objectives (`structure_format: "layers"` and `format: "hdf5"` in the export table of `pyRadPlan.app`)
- GUI and web version: "Save Workspace" writes HDF5 (`.h5`, `.hdf5`) by default, which stores the workspace with all of its results without pickle and loads without executing code, also in the browser, where pickles cannot be loaded; pickle (`.pkl`, `.pickle`) remains the second format. Load File reads HDF5 workspaces
- `save_data` with the DICOM format no longer only logs "ignores unsupported objects" for objects DICOM cannot store (e.g. `dij`), but warns with the uniform `UserWarning` described above
- `StructureSet` built from dictionaries creates the VOI subclasses (`OAR`, `Target`, ...) instead of plain `VOI`, and `create_cst` no longer overwrites the `ct_image` of a dictionary when no `ct` is passed
- DICOM export writes the required Type 1 and Type 2 attributes of the CT, RTSTRUCT, RTDOSE and SEG IODs (character set, equipment, series and instance dates, patient position, structure set date, dimension organization of SEG)
- DICOM RTSTRUCT export writes RT ROI Interpreted Type from the VOI type and name (`EXTERNAL`, `GTV`/`CTV`/`PTV`, `ORGAN`/`AVOIDANCE`, `CONTROL`) instead of only `PTV` and `ORGAN`. DICOM import maps it back to the VOI type and falls back to the name heuristic when it is missing or has no counterpart. A ROI with a body-like name (e.g. `Body`, `Skin`) typed `ORGAN`, `AVOIDANCE` or `OAR`, as matRad and earlier pyRadPlan versions export it, stays `EXTERNAL`
- `save_data(format="dcm")` without `file_name` raises a `ValueError` instead of writing into the current working directory
- Exporting overlapping VOIs as a label map (`segmentation="labelmap"`) warns and names the VOIs that lose voxels; `segmentation="layers"` (or `"auto"`) keeps the overlaps by writing layers instead. The sidecar `cst.json` gained an `encoding` entry (older files without it are label maps)
- DICOM SEG export writes no file (with a warning) when every mask is empty, as a SEG needs at least one frame; an RTSTRUCT ROI without contours has no empty `ContourSequence`

### Fixed

- `plot_slice` / `plot_multiple_slices` failed for a dimensionless `overlay_unit` such as `"1"` (e.g. in the carbon example)
- `calculate_machine_scale` read the forward dose as a dictionary and failed
- `Grid.resample` now centers the resampled grid on the original one (issue #32). The origin is the center of the first voxel, but the grid was centered as if it were the voxel corner, so every grid coarser than the CT, including the default dose grid of the dose engines, was shifted by half the resolution difference per axis (e.g. 1.5 mm for a 5 mm dose grid on a 2 mm CT). Doses were always placed at the correct world positions, but structures resampled onto the dose grid were represented asymmetrically. This changes numerical results: dose grid voxel positions, structure voxels on the dose grid, and therefore dose influence matrices and optimized plans differ slightly from earlier versions
- GUI: comparing saved results in the DVH view no longer puts RBE-weighted doses of two plans (e.g. proton and carbon) on separate x axes; saved results now keep the unit and label of their quantity
- GUI: the problem settings of a plan with `convert_dose_objectives` could not be edited ("Unknown field(s)")
- GUI: changing the radiation mode of a plan with an explicit scenario set failed
- GUI: the status line kept showing "Saving ..." after a save
- Base data files could be removed outside the base data folder through a file name containing `..` or a path separator
- Wrong masks and DVHs for structures sharing a name in the session layer
- GUI: unexpected errors while preparing or committing a step were printed instead of shown
- GUI on Windows machines with an outdated Microsoft Visual C++ Redistributable: Qt failed to load, because SimpleITK was imported first and made Qt use the system's older `msvcp140.dll` instead of the one PySide6 ships. Qt is now imported first. The standalone Windows app, which did not start, now also ships the runtime of PySide6 next to its executable, so it no longer depends on the one installed in Windows
- A GUI dependency that is installed but fails to load is no longer reported as a missing `gui` extra. Importing `pyRadPlan.gui` warns with the original error, and starting the GUI raises it
- Radiological depth for oblique beams: where a ray passes through a voxel corner (for example at 45°), the voxel could get the depth at the end of the ray's path through it instead of the middle, up to half that path too deep (about 2 mm for 3 mm voxels). On the GPU, the affected voxels could differ from those on the CPU. The Siddon ray tracer listed such a voxel twice, because the coinciding plane intersections differ slightly in float32 and leave a sliver segment in the same voxel. Consecutive segments in the same voxel are now merged
- Range shifters in the particle pencil-beam engines, aligned with matRad: a beamlet with a range shifter raised a `KeyError` (the range shifter was read with camelCase keys), and the range shifter scattering never reached the lateral profile of the Hong engine. The scattering model now uses the base data range in cm instead of mm, scales to helium, carbon and oxygen ions, and is applied in the lateral cut-off as for the dose. Radiation modes without a scattering model (VHEE) warn and only shift the depth
- Photon machines: the penumbra (`penumbraFWHMatIso`) was read under a misspelled key, so every machine used the default of 5 mm. This did not change the generic photon machine, whose penumbra is 5 mm
- GUI: the Edit VOI dialog now shows the predefined tissue (base data class or cell line preset) a structure already has in its tissue picker, also after Apply and Match base data. Pressing OK with a tissue selected in the picker but not applied now asks whether to apply it, discard the selection or keep editing, instead of silently dropping it
- Web version: the Edit VOI dialog now offers the tissue picker with Apply, Match base data, Relabel and Derive from model, with the same preselection and the same warning for an unapplied selection as the desktop GUI. The tissue editor of that dialog had no picker before
- `IonSpot` and `PhotonBixel` beamlets stay `IonSpot` and `PhotonBixel` after dict, JSON and HDF5 round trips (the type follows the radiation mode of the beam), so a loaded `SteeringInformation` equals the saved one; `model_dump()` and `to_matrad()` are unchanged
- DICOM RTSTRUCT import combines contours on the same slice even-odd, so an inner contour is a hole; ring structures stored as an outer and an inner contour (e.g. PTV minus CTV) were imported filled
- `Jaw` derived the device type `JawX`/`JawY` from the orientation, so validating a dumped jaw again failed; field-based photon beamlets keep their `MLC`/`Jaw` and beamlet subclasses when validated from a dump
- Field-based photon dose calculation mirrored jaw and MLC openings left-right: `FieldShapeAsBLD` flipped the device x axis on the assumption that IEC X points to the patient's right. Per IEC 61217 (and DICOM PS3.3) the beam limiting device x axis at collimator angle 0 is the beam's eye view x axis, the patient's left at gantry and couch angle 0 for a head-first supine patient. Doses of fields with x-asymmetric apertures change accordingly
- DICOM RTDOSE export of flipped and oblique dose grids: the Grid Frame Offset Vector is projected on the slice normal, and positions, orientation and spacing are written as valid Decimal Strings
- DICOM SEG import placed frames mirrored by the patient position and dropped single-frame SEGs: each frame is now mapped to the CT grid through its own plane position and orientation, so asymmetric structures round-trip exactly for HFS, HFP and flipped CTs
- DICOM RTSTRUCT import: contours of the same plane combine even-odd (exact duplicates count once), different planes mapping to one CT slice are combined by union instead of cancelling, and contours more than half a slice outside the CT are skipped with one warning per ROI
- DICOM RTSTRUCT export lost mask slices touching the image border (a full slice gave no contour, a corner region an open line); slices are padded before contouring
- DICOM export wrote Decimal Strings longer than 16 characters (CT position, spacing and orientation, RTSTRUCT `ContourData`, SEG geometry); all of them are now quantized
- DICOM RTDOSE export of a dose containing NaN wrote an all-zero dose; non-finite voxels are written as 0 with a warning

## [0.9.0] - 2026-11-18

### Changed

- numpy 2.4 and 2.5 are supported
- All dependencies have upper version bounds: below the next major release, or below the next minor release for 0.x packages, PySide6, numpy and pydantic. New releases are allowed after they were tested with pyRadPlan
- Documentation: the photon SVD pencil beam engine and `PhotonSVDKernel` docstrings describe the attributes, units, kernel data layout and the dose calculation steps. The `betas` of a kernel are described as build-up coefficients, not weighting factors
- Fluence optimization on the GPU evaluates objectives and gradients faster: structure voxel indices are transferred to the device once per optimization instead of at every evaluation, and Squared Overdosing / Squared Underdosing no longer wait for the host. On TG119 with 5 photon beams and CuPy, an evaluation takes about half the time

### Deprecated

- `StructureSet.get_reference_lq_params` and `get_tissue_class_indices`: the `overlap_is_applied` argument has no effect, because the result is the same with and without overlap priorities applied. Passing it emits a `DeprecationWarning`

### Fixed

- Exporting steering information in matRad format (e.g. to a `.mat` file) failed with numpydantic 2.0
- Dose influence matrices failed to validate ("Invalid shape!") with numpydantic 2.0 on Python 3.12.3, the system Python of Ubuntu 24.04, so no dose could be calculated there. This also broke the Linux desktop installer
- Photon SVD pencil beam engine: in bixel-based dose calculation, the bixel lay half a convolution pixel beside its ray (0.25 mm in both lateral directions at the default 5 mm bixel width and 0.5 mm resolution). It is now centered, which slightly shifts all bixel-based photon doses and dose influence matrices. `use_custom_primary_photon_fluence=True` no longer fails with a `KeyError` in this mode
- Photon SVD pencil beam engine with `use_custom_primary_photon_fluence=True`: the primary fluence across a bixel was evaluated mirrored through the ray center and with its two lateral directions swapped, so a bixel off the central axis in x had its fluence tilt along z and vice versa, pointing inward. The mean fluence per bixel was correct, so the effect on dose is small
- Photon SVD pencil beam engine: the Gaussian penumbra filter and the dose kernels were sampled on grids without their last positive sample, which made photon doses slightly asymmetric when the kernel is cut off (up to 0.03 % of the maximum dose with a 20 mm kernel cutoff). Both grids are now symmetric around the ray
- Photon SVD pencil beam engine: field-based dose calculation mirrored the field shape along IEC Y, so an MLC opening toward the gantry deposited dose on the opposite side (e.g. inferior instead of superior for a head-first supine patient). Fields symmetric in IEC Y were not affected
- GUI: the slice viewer drew every voxel square, so CTs with a slice spacing different from the in-plane resolution (e.g. the head and neck phantom) looked squished in the sagittal and coronal views. Slices are now drawn with the correct aspect ratio.
- Ray tracers: the lateral cut-off was applied on the ray-matrix plane behind the patient instead of at the isocenter plane, and did not account for the tilt of off-axis rays, so the traced region was narrower than the geometric cut-off of the dose engines (about 11 % for photons in a 240 mm phantom, ~1 % for ions). Voxels in between got no radiological depth and no dose. Every voxel inside the geometric cut-off now gets a depth. Photon dose influence matrices gain entries at the edge of the cut-off, existing entries are unchanged (TG119, two beams, 50 mm cut-off, dij sampling off: +0.7 % non-zeros, dose up to +0.26 % of the maximum). With dij sampling on (the default), the additional voxels shift the random sampling, so photon results with a fixed `random_seed` differ from 0.8.0 within the sampling noise (up to ±1.6 % of the maximum dose in the same case). Photon ray tracing traces about 30 % more rays and takes correspondingly longer. Proton dose influence matrices on TG119 are bit-identical. matRad applies the cut-off unscaled on the ray-matrix plane, so photon dose influence matrices now have slightly more entries than matRad's
- Quantities: `compute_chain_derivative` returned the derivative of the previous cotangent when it was called again with the same fluence and a different cotangent. It now always uses the cotangent it is given
- `import pyRadPlan.raytracer` (or `from pyRadPlan.raytracer import RayTracerSiddon`) as the first pyRadPlan import failed with a circular `ImportError`
- GUI: in the plan settings, the orange border that marks a field with unapplied changes no longer changes how the field is drawn. On spin boxes such as the dose grid resolution, the up/down arrows used to change their look and position while the field was marked; they now look the same with and without the border
- Overlap priorities: a VOI without objectives removed its voxels from VOIs with a higher overlap priority number, so those voxels lost their objectives. This can cause problems if a CTV inside a PTV has no objective. Overlap priorities are now only resolved among VOIs with objectives; VOIs without objectives keep their full masks. A warning is logged when a VOI with objectives is completely overlapped. Reference LQ parameters and tissue classes of voxels that several VOIs share come from the VOI with the lowest overlap priority number. They used to come from the VOI listed last, so a dose influence matrix with `alphax` / `betax` calculated with 0.8.0 can differ where VOIs with different tissues overlap; optimizing it then raises a `ValueError` (see below), and it has to be recalculated. Empty placeholders such as `None` in a VOI's objectives are dropped, so such a VOI counts as having no objectives.
- Optimization: the check that the Dij's `alphax` / `betax` match the structure set only logged an error, and computed the reference values differently from the dose engines. The check now builds the values with `StructureSet.get_tissue_data`, like the dose engines, and raises a `ValueError`.

## [0.8.0] - 2026-11-05

### Added

- `core.resample.resample_array` resamples NumPy, CuPy, PyTorch and other Array API arrays and returns them on their namespace, device and dtype. Full volumes use SimpleITK by default; `prefer_native=False` resamples on the array's backend. `ArrayBackendGridResampler` prepares repeated sampling of selected voxels
- `core.xp_utils.ArrayBackendGridInterpolator` and `ArrayBackend1DInterpolator`: interpolation on rectilinear grids that keeps its grid preparation across queries and evaluates several fields with one coordinate search; `interpnd` takes `prefer_native` to choose between the native (SciPy/CuPy/JAX) and the generic Array API implementation
- `core.xp_utils.grouped_max`: maximum per integer group on the arrays' device
- Ray tracers: `trace_cubes_array` returns the radiological depth arrays on the tracing backend; `trace_cubes` still returns images
- GUI: a *Dark Mode* switch in the *View* menu of the main and result windows. It follows the operating system's color scheme until it is used; where the platform cannot switch the scheme itself (e.g. Linux sessions without a GNOME/KDE theme plugin, or Qt < 6.8), the GUI switches to the Fusion style with a dark or light palette
- GUI: the slice viewer marks the isocenter with a red "x", and the 5 slices on either side of it show a fainter half cross pointing in the mouse-wheel direction that leads to the isocenter slice
- JupyterHub sessions of the browser GUI: the `pyradplan-hub` image (`packaging/container/Dockerfile.hub`, published as `ghcr.io/e0404/pyradplan-hub` with each release) runs as a JupyterHub server and gives every logged-in user a pod of their own with the GUI, ending when the GUI is closed; `packaging/container/jupyterhub-values.yaml` installs Zero to JupyterHub into a single Kubernetes namespace without cluster-wide permissions, with users set up in advance with a password each (`packaging/container/make_hub_users.py`), a limit on simultaneous sessions and culling of sessions whose browser tab was closed
- Desktop installers and browser container images: the phantoms of matRad 3.2.3, the CORT patient cases `HEAD_AND_NECK`, `LIVER` and `PROSTATE` and the `BOXPHANTOM`, are listed under File → Open Example Phantom next to TG119. The builds download them from the matRad release; they are not part of the Python package
- Robustness operators carry a `label` (e.g. "Voxel-wise worst case"); custom operators may set one, otherwise their `name` is shown
- FRED engine: `simu_dir` keeps FRED's `inp/` and `out/` folders in a folder of your choice (without it, a temporary folder is used and deleted after the calculation as before). The `inp/` and `out/` folders of a previous calculation in `simu_dir` are replaced
- FRED engine: the HU table is built from `hlut`, the HU to rSP lookup table of the analytical engines (`default_hlut()` unless set). `material_converter="hlut"` (default) lets FRED interpolate the table and warns about CT values outside it; `"RSP"` writes one entry per HU value of the CT, as TOPAS does in its RSP mode
- FRED engine: `dose_per_beam` (on by default) runs one forward calculation per beam (`inp/beam_<b>`, `out/beam_<b>`), so the forward result holds the dose of every beam; an output folder without `beam_<b>` subfolders is read as one combined dose
- FRED engine: `external_calculation` works as in TOPAS: `True` writes the input files only (in a new folder below the pyRadPlan data folder unless `save_input` or `simu_dir` is set), logs the FRED commands to run them and returns a zero dose; a folder reads the output of those runs
- FRED and TOPAS engines: `ignore_outside_patient` sets the dose, LET and biological quantities to zero in voxels outside all structures (off by default)
- FRED engine: version 3.60.0 is accepted
- TOPAS engine: the Schneider material converter. `material_converter={"mode": "Schneider"}` uses the OpenTOPAS example converter shipped with pyRadPlan (`HUtoMaterialSchneider.txt`, MIT license), `"converter_file"` a TOPAS Schneider parameter file of your own; the CT is clipped to the HU range the converter covers
- TOPAS engine: the physical dose is read from the dose-to-water scorer when only that one is switched on

### Changed

- Pencil-beam dose calculation is faster with unchanged results. On TG119 with the GUI defaults (3 mm dose grid, 5 mm bixels), five-field photon IMRT is 2.2x faster with NumPy and 3.2x faster with CuPy, three-field protons 1.4x and 1.6x faster. Main contributions: photon dose sampling uses a grouped maximum instead of sorting each ray, the convolved photon kernels share one interpolator, beam geometry and voxel masks are compacted once per beam instead of per ray, dose setup and tissue data preparation are faster, and radiological depths stay on the compute device
- Influence matrices store row indices and column pointers as int32 when they fit, a third less memory for the sparse buffers; larger matrices keep int64
- Browser container: without `XPRA_PASSWORD` the web client connects without asking for a password (it asked for one and accepted any); `XPRA_BIND` sets the address the web client listens on
- Browser container: with a CPU limit, the calculations use as many threads as the limit allows instead of one per CPU of the host, so the session keeps responding during dose calculations and optimizations
- Browser container: `PYRADPLAN_BASE_DATA_PATH` is `/shared:/opt/pyradplan/data` by default, so a course folder mounted at `/shared` is found without setting it; a deployment that sets it must keep `/opt/pyradplan/data` for the phantoms of matRad
- GUI: the plan widget lists dose engines, scenario models, planning problems and solvers, and the objective table lists robustness settings, by their full names; the identifiers stay visible in the open dropdowns
- GUI: the Objective, Quantity and Robustness columns of the objective table are narrower; longer names are shortened with "…" and shown in full in the open dropdown
- Display names of the scenario models and the planning problem: `wcScen` is "Worst-case Grid", `impScen` "Importance Grid", `rndScen` "Random Samples" and `nonlin_fluence` "Fluence (nonlinear)"
- FRED engine: the energy of each layer is the mean energy of the machine's spectrum, as in TOPAS (it was the nominal energy); without a spectrum the beam is monoenergetic. The HU table is `default_hlut()` instead of a fixed table of 8 points. Both change FRED doses
- FRED engine: forward calculations return one dose column per beam (see `dose_per_beam`); set `dose_per_beam=False` for the single combined column of before
- FRED engine: missing dose output raises `FileNotFoundError` (an empty dose matrix was returned), and missing LETd output when LET or a biological model needs it raises a `ValueError` (it was only logged)
- TOPAS engine: the dose outside the patient is no longer set to zero by default; set `ignore_outside_patient=True` for the behavior of before
- TOPAS engine: `physics_modules` is a list of Geant4 modules (it was a dict with the list under `"default"`), and `material_converter["load_from_file"]` is replaced by `"converter_file"`; the `input_filenames` key `matConv_Schneider_loadFromFile` is now `matConv_Schneider_default`
- TOPAS engine: missing or incomplete dose output raises a `ValueError`, and `calc_dose_influence` raises `NotImplementedError` (TOPAS computes forward doses only)
- FRED and TOPAS engines: CTs with a direction matrix other than the identity are refused (the anatomy was placed wrongly)
- `plot_slice`: overlays with negative values (e.g. a dose difference) get a color window symmetric around zero and the diverging `RdBu_r` colormap by default; the threshold and the global maximum use absolute values
- GUI: the workflow's "Save / Keep Result" button is now "Snapshot Result" with tooltip to counter ambiguity
- GUI: the slice viewer responds much faster on large patients, with unchanged display. On a 456 × 456 × 125 head-and-neck CT with 24 structures, a slice step takes about 3 ms instead of about 210 ms, and the main window opens in about 1 s instead of 2.6 s. Structure contours and dose isolines are traced in C (contourpy) instead of Python, only within each structure's bounding box, and cached per slice. Full-volume minima and maxima are computed once instead of on every slice. Dragging the slider or scrolling with the mouse wheel renders only the latest slice
- `StructureSet.target_center_of_mass` is about 5x faster on large images, with unchanged results

### Deprecated

- `resample_numpy_array`: use `resample_array`, which takes the same arguments and also accepts arrays of other backends

### Fixed

- Loading matRad `.mat` files is more lenient about objectives. Files with an EUD objective no longer fail with "pop from empty list": missing or invalid objective parameters now keep their defaults and log a warning. Mean-dose objectives now read and write matRad's `f_diff` setting (stored as 1 = linear, 2 = quadratic). Objectives without a pyRadPlan equivalent, such as matRad's `DoseConstraints`, are now skipped with a warning instead of stopping the import
- Loading matRad `.mat` files now reads each structure's visibility (`Visible`); before, all structures were shown. Colors stored as whole numbers, such as `[0 0 1]` for blue, are read on matRad's 0–1 scale instead of as almost black. Saving to matRad `.mat` now writes the visibility and color of each structure
- GUI: widgets no longer switch to a larger font after pressing Apply or when a modified field is reset. The compact font is now set on the application rather than the main window, and the VOI and analysis group boxes no longer use fixed font sizes
- GUI: labels and buttons outside the workflow panel and menus now consistently use sentence case
- GUI: the slice viewer drew the isocenter marker and the beam axes half a voxel off the isocenter, towards the top left of the image (1.5 mm in each direction on TG119's axial slices), so the dose appeared shifted against them. They now sit on the isocenter
- GUI: Optimize and Recalculate Dose over a scenario set keep the per-scenario results of every quantity. Before, they kept them only for the physical dose and the quantities the objectives evaluate, so a proton plan with physical-dose objectives, shown as RBE-weighted dose, offered no scenarios in the viewer and the DVH widget
- TOPAS engine: the physics-modules line of the beam setup ended in a stray `"`, so TOPAS could not read the generated input, and the patient file spelled `Ge/Patient/ImagingToMaterialConverter` with a lower-case "t"; the patient file also swapped the voxel counts in X and Y, which distorted CTs that are not square in the axial plane
- TOPAS engine: changing `scorer`, `material_converter` or `input_filenames` on one engine changed the class defaults and so every other engine
- TOPAS engine: a missing run output shifted the remaining runs onto the wrong beams; it is now an error
- FRED engine: with several scorers (e.g. dose and LETd), the scorers were written twice to the input file
- FRED engine: `save_input` and `save_output` no longer copy a folder onto itself or fail when there is no output folder
- `plot_slice`: overlays with negative values were drawn with a window starting at zero, hiding the negative part
- IPOPT solver ignored `bounds` (always solved on [0, inf)), wrote the solution into the caller's `x0` and returned garbage for a float32 `x0`
- SciPy solver ignored `max_time`, and cancelling a TNC run raised `StopIteration` instead of returning the last iterate
- SciPy and IPOPT solvers used outside the built-in planning problems (called directly or from a custom planning problem) evaluated a torch `x0` on the default device instead of its own
- ipax solver reported `num_iter` one too high (ipax also counts the starting point)
- `register_solver` accepted a solver without `short_name`

## [0.7.0] - 2026-11-02

### Added

- Scenario models for uncertainty handling, matching matRad's `nomScen`, `wcScen`, `impScen` and `rndScen` (realizations, probabilities, weights and the `(ct, shift, range)` layout verified against matRad reference tables): `NominalScenarioModel`, `WorstCaseScenarioModel`, `ImportanceScenarioModel` and `RandomScenarioModel` in `pyRadPlan.scenarios`, with matRad's `combinations`, `combineRange`, grid-point counts, `nSamples` and `includeNominalScenario`. A model is a pydantic configuration of *uncertainty dimensions* (`SetupUncertainty`, `RangeUncertainty`, `CTPhaseUncertainty`; each declares whether it affects geometry, range or per-voxel parameters) and a joint distribution (`IndependentGaussian` as in matRad, or a `MultivariateGaussian` with full covariance), and generates a `ScenarioSet` lazily. The set lists the realizations with probability, weight, tags and a flat index, answers `group_by`, `extent`, `voxel_param_set` and `nominal_index`, can be built from explicit points (`ScenarioSet.from_points`) and extended (`extend`), may hold *derived* scenarios defined as linear combinations of computed ones (`ScenarioBasis`; a unit coefficient shares the referenced matrices), and offers a re-tieable grid view (`layout`, `with_axes`, `isel`, `sel`, `grid_view`, optional `to_xarray`). `ExplicitScenarioModel` wraps a hand-built set; new dimensions, distributions and models register with `register_dimension`, `register_distribution` and `register_scenario_model`. User guide: *Uncertainty and Scenarios*
- Dose calculation over scenario sets: the pencil-beam engines compute one influence matrix per scenario (flat `(n,)` containers addressed by the scenario's flat index), sharing the ray tracing between scenarios with the same setup shift and applying CT phase and range perturbations per scenario; engines declare `supported_uncertainties` and refuse sets with dimensions they cannot apply. `calc_dose_influence` / `calc_dose_forward` accept a `scenarios=` override. The progress reporting (console bars and the GUI status line) counts the computed scenarios as the outermost level ahead of the beams and rays; `ProgressReporter.progress()` handles can advance by any step and optionally show a console bar. `Dij.scenarios` records the set (validated against the containers), `Dij.num_of_scenarios`, `voxel_param_column`, `attach_scenarios` and `extend_scenarios` were added, and the per-voxel parameter arrays (`alphax`, `betax`, `tissue_class_ix`) carry one column per voxel parameter set (per used CT phase). matRad `dij` cell arrays are flattened on import and written back on the `(ct, shift, range)` grid on export. The quantities evaluate every scenario of the set, including derived ones, and the stf generators derive their target margins from the set's extents
- The influence matrices of several computed scenarios share one sparsity pattern: `Dij.share_scenario_structure()` rewrites them over the union of their patterns with a single row-index array (int32 where it fits) and explicit zeros where a scenario misses a voxel, so the index arrays are stored and uploaded to the GPU once; the dose engines apply it when the option `share_scenario_structure` is set (off by default) and log the share of explicit zeros. `Dij.to_namespace` also uploads index arrays shared by several matrices as int32, so cupy keeps sharing them instead of copying them per matrix
- Robust optimization on scenario sets. Objectives carry a `robustness` setting (matRad's property; its names `STOCH`, `VWWC`, `VWWC_INV`, `OWC`, `COWC` are accepted and normalized) selecting a robustness operator from `pyRadPlan.optimization.robustness`: `none` (nominal scenario only), `expected_value` (weighted average over the scenarios with the set's weights), `expected_quantity` (objective of the expected dose), `voxel_worst_case` / `voxel_worst_case_inverted` (per-voxel minimum in targets and maximum in organs at risk, or the reverse), `objective_worst_case` and `composite_worst_case` (worst scenario per objective or over all objectives sharing the operator, with matRad's `logsumexp` / `pnorm` smooth maximum or the exact maximum, configured through `pln.prop_opt["max_approximation"]` and `["p_norm"]`). Operators return per-scenario cotangents, so every scenario's gradient is back-projected through its own influence matrix; custom operators register with `register_robustness_operator`
- 4D structure sets in robust optimization: objectives evaluate each scenario on the contour of its CT phase, as matRad does (`none`, `expected_value`, `objective_worst_case`, `composite_worst_case`); the voxel-wise worst case reads the contour of its single phase, the expected quantity and `Variance` the first phase. Image-reference objectives on contours that differ between the phases are refused
- `Variance` objective: minimizes the voxel-mean variance of the quantity over the scenarios (matrix-free; the probabilistic counterpart of matRad's `PROB` variance term)
- Per-scenario optimization results: `Dij.compute_result_ct_grid` / `compute_result_dose_grid` / `get_result_arrays_from_intensity` take `scenarios=True` (or a list of flat indices) and add `"<quantity>_scenario"` lists with one image per scenario of the set (`ScenarioSet.label(i)` / `Dij.scenario_labels()` name them). `ScenarioSet.nominal_indices()` lists the unperturbed scenario per CT phase. The unsuffixed results default to the nominal scenario (`Dij.nominal_scenario_index()`; the first computed scenario when the set has none) instead of the first slot
- `scenario_quantities` of `Dij.get_result_arrays_from_intensity`, `compute_result_dose_grid` and `compute_result_ct_grid` limits the per-scenario lists to the given results; the GUI keeps them for the physical dose and the quantities the objectives evaluate
- Per-scenario forward dose: `calc_dose_forward` over a scenario set with several computed scenarios returns the nominal scenario's doses as before plus a `"<quantity>_scenario"` list with one image per scenario (before, a forward calculation over several scenarios returned the first slot silently, then refused the set)
- GUI: the result selector offers the scenarios of a robust result as components next to the beams (labelled from the dose influence data's scenario set, e.g. "scenario 3: setup (+3.0, 0.0, 0.0) mm"), the DVH widget can overlay the curves of all scenarios behind the nominal ones, the objective editor has a Robustness column, and the plan widget's scenario model has a "…" button configuring the model's parameters (setup and range uncertainties, CT phases, worst-case extent, grid points, samples); the configuration forms now also edit nested pydantic models and tuple-valued parameters

### Changed

- `Plan.mult_scen` is now `Plan.scenarios` (also accepting a model name, a parameter dictionary or a `ScenarioSet`); `mult_scen` / `multScen` remain as input aliases and matRad export keeps writing `multScen`. The engine and stf-generator parameter keeps the name `mult_scen` for now
- Objectives without a robustness setting are evaluated on the nominal scenario(s) only when the dose influence data holds several scenarios (before, their values were summed over all scenarios). Quantities compute only the scenarios the objectives need (`QuantityResolver(dij, scenarios={identifier: [...]})` per quantity, widened to the consumers of a dependency), and the planning problem reports one value and one jacobian row per robust term (a composite worst case over several objectives counts once). The problem logs which scenarios each quantity evaluates, and `pln.prop_opt["evaluate_all_scenarios"] = True` makes every quantity evaluate the whole set regardless of the objectives' needs

### Deprecated

- `NominalScenario` (use `NominalScenarioModel`) and the flat scenario parameters `range_rel_sd`, `range_abs_sd`, `shift_sd`, `ct_scen_prob` and the matRad-style derived properties (`scen_mask`, `linear_mask`, `iso_shift`, ...) of the scenario models; configure the nested `setup`, `range` and `ct_phase` dimensions and query the `ScenarioSet` instead

### Fixed

- Multi-scenario dose calculation: isocenter shifts no longer accumulate across setup scenarios (the stf is copied per shift), every scenario selects its own CT phase (the first phase was used for all), the particle engines take the reference tissue parameters of each phase, the relative range margin of the stf generators no longer reuses the absolute one, and the per-voxel parameter column of a scenario is its CT phase rather than its scenario index. The stf generators now take the plan's scenario model (the plan's model was ignored and the nominal one used) and grow the target by setup shift plus range plus beamlet margin as matRad does
- Fluence optimization over several scenarios back-projects each scenario's objective gradient through that scenario's influence matrix (the summed gradient of all scenarios was applied to every matrix)
- Objectives normalize by the voxel count as a Python float, so their values and gradients keep the dose's float32 dtype on cupy (cupy promoted the division by a large integer to float64)
- GPU ray tracing (cupy, torch) could read unfinished inputs when the GPU was busy with other work, silently dropping parts of the dose and making dose calculations and optimizations irreproducible: the plane-alpha side streams of the Siddon ray tracer now wait for the current stream before they start
- `StructureSet` from a matRad cst: a cst on a 4D CT failed with a SimpleITK error (and a single index list was repeated 4 times instead of once per CT scenario), and index cells given as numpy object arrays (e.g. the output of `StructureSet.to_matrad`) failed for VOIs with more than one voxel
- `VOI.to_matrad` for a 4D VOI wrote 0-based indices in numpy order instead of matRad's 1-based column-major indices
- 4D structure sets: `apply_overlap_priorities`, `get_reference_lq_params`, `get_tissue_class_indices` and `resample_on_new_ct` failed; the LQ parameters and tissue class indices now have one column per CT scenario taken from that scenario's masks
- `apply_overlap_priorities` and `get_reference_lq_params` failed with an `IndexError` on an empty structure set
- `create_voi` rejected a lowercase or padded `voi_type` (e.g. `"target"`), which the `voi_type` field itself accepts
- Comparing CTs, VOIs or structure sets (`==`) ignored their voxel values (SimpleITK's image comparison is always truthy) and raised for a 3D and a 4D image; models holding images now compare geometry and voxel values
- Pencil-beam dose calculation failed with a broadcasting error when some rays of a beam missed the patient (e.g. under large setup shifts); such rays now take the SSD of the closest ray that hits the patient, and a beam missing the patient entirely reports it
- 4D CTs: `calc_dose_influence`, `calc_dose_forward`, `generate_stf` and the planning problems accept a 3D structure set with a 4D CT (its structures are repeated for every phase, as in matRad) as well as 4D structure sets; before, the structure set validation, the stf generators and the structure resampling of the planning problems failed with SimpleITK errors
- `CT`: creating one from a dict no longer modifies the dict or the given SimpleITK image (e.g. a second CT built from `ct.cube_hu` with a new origin moved the first one too)
- `CT.x`, `CT.y`, `CT.z` could have one element too many due to floating-point rounding
- `CT.to_matrad`: `cubeDim` was in x, y, z instead of matRad's y, x, z order, and multi-scenario CTs failed; a single-cell `cubeHU` (as `to_matrad` writes it) was read back as a 4D CT
- Multi-scenario CTs: `compute_wet` failed, a centered origin had -1 instead of 0 in its 4th component, and a 3-element `origin` (as `CT.origin` returns it) was rejected
- `CT.compute_wet` accepted HLUTs with more than two columns or a single row
- Importing a matRad stf with a beam that has only one ray no longer fails
- `FieldShapeAsMask` accepts masks given as nested lists, and the warning about padding an even-sized mask is logged correctly instead of raising a logging error
- `Plan.to_matrad` (and `.mat` export): `propStf`, `propOpt`, `propDoseCalc` and `propSeq` keys were snake_case, so matRad ignored them (e.g. `gantry_angles`)
- `create_pln(radiation_mode="VHEE")` raised "Unknown radiation mode"
- `create_pln` with a dict without radiation mode gave a proton plan without the proton default biological model
- An invalid `scenarios` (`mult_scen`) raised a `TypeError` instead of a `ValidationError`
- `Dij.to_matrad` (and `.mat` export) wrote `bixelNum`, `rayNum` and `beamNum` 0-based instead of matRad's 1-based numbering, and pyRadPlan could not import its own export
- GUI: a FRED run that failed (e.g. FRED not installed) left the application busy forever, so settings could no longer be changed; the error is now shown and the GUI stays usable

## [0.6.1] - 2026-10-30

### Added

- GUI: the info widget and the About dialog show the Python version next to the pyRadPlan version, e.g. "pyRadPlan v0.6.0 (Python 3.12.7)"
- Windows desktop installer: a "Create a desktop shortcut" option next to the installation folder and a "Launch pyRadPlan" option on the final page, both checked by default

### Changed

- Bumped ipax to 0.13.0 containing a bugfix to consistently allocate on the correct device
- macOS desktop installers require macOS 14 or later and use Apple's Accelerate for NumPy and SciPy linear algebra instead of the bundled OpenBLAS

### Fixed

- FRED retries start with a clean temporary directory after a failed simulation, so partial scorer files from the failed run cannot be read or saved as output of the retry
- The online documentation builds again on Read the Docs (the 0.6.0 build failed on numpydantic array annotations with current `sphinx-autodoc-typehints`)
- IMRT, IMPT and VHEE stf generators: with a bixel width / spot spacing below the CT resolution, the ray grid was padded on one side only, so every field lacked one row and column of rays on its +x and +z side (as in matRad, it is now padded on all sides)
- Dose engines can be reused for several calculations. A second calculation on the same engine object computed every quantity twice (twice the forward dose, an `IndexError` in a following influence calculation), and kept what the first one resolved for its own patient: the dose grid and voxel subset (dose was then computed only on the first cst's voxels), the scenario model and the biological model (one dropped for unsuitable tissues stayed dropped). A calculation now leaves these settings as the user gave them, also the particle lateral model ("auto" / "fastest" resolve per machine) and the LET scorers a LET-based model switches on in TOPAS and FRED. TOPAS no longer compounds `scaling_factor` with the weights of every call, and FRED no longer writes into the folder tree a previous calculation deleted
- `calc_dose_forward` with weights wrote them into the caller's stf, the TOPAS input pass replaced the stf weights by history counts, and field-based photon calculations resampled the stf's field shapes in place; all three now leave the stf unchanged
- `keep_rad_depth_cubes=True` failed with a `Dij` validation error: the radiological depth cubes are now stored as arrays (one per beam, dose grid in z, y, x order)
- Particle pencil-beam engines: beams after the first used the lateral cutoffs computed for an earlier beam wherever they share an energy, since the kernels were cached with their cutoffs while the cutoffs are recomputed per beam from its SSDs. This affected dose calculations with beams of different SSDs (only voxels at the lateral cutoff)
- Keyboard cancellation of optimizations on Linux and macOS: an arrow or function key pressed in the terminal stopped the optimization as if it were ESC, and an optimization started as a background job (`python run.py &`) was stopped by the shell with `SIGTTOU`
- Base data files (machines, RBE and stopping power tables) are found by name case-insensitively on Linux too, as on Windows and macOS, so e.g. `machine="generic"` no longer fails there only
- `pyRadPlanGUI` can be stopped with Ctrl+C in the terminal it was started from
- OpenMP clash detection: a package installed behind a symlink (e.g. a venv's `lib64 -> lib` on Linux) or loaded through an 8.3 short path or a junction on Windows was reported as clashing with its own runtime, which disabled that solver
- GUI "Load patient data": files with an uppercase extension (e.g. `A.MAT`) were hidden in the case-sensitive GTK file dialogs on Linux
- Desktop app on Linux: opening several files with it (`Exec=... %F`) made it exit with an argument error; the first file is opened
- `MatRadEngineOctave`: the default Octave executable was a Windows path, so it always failed on Linux and macOS; it now defaults to `$OCTAVE_EXECUTABLE` or `octave-cli` on the `PATH`
- DICOM import from a folder: files were taken in file system order, which is arbitrary on Linux (ext4), so the structure set chosen when there are several varied; they are now sorted by name
- JAX backend: converting a Dij to JAX (`Dij.to_namespace`) failed for pencil-beam dose influence matrices, and fluence optimization failed on JAX arrays

## [0.6.0] - 2026-10-28

### Added

- `OptimizerIpax` (`"ipax"`), an interface to the Array-API-native ipax interior-point solver. GPU-capable (`gpu_compatible`); `force_cpu_inner_solve` (off by default) runs ipax's interior-point linear algebra in NumPy while objective / gradient evaluations stay on the compute backend. Adds `ipax` as a dependency; its sparse-direct accelerations (Feral LDLᵀ on the CPU, cuDSS on CUDA through `ipax[sparse]`) are optional and described in the installation guide. Its `options` (an `ipax.Options` tree, with an acceptable-stopping band tuned for fluence optimization) can be configured through `prop_opt["solver"]` with a nested dictionary naming only the entries to change, e.g. `{"name": "ipax", "options": {"lbfgs": {"memory": 20}}}`
- GUI: an optimization row in the plan widget selects the planning problem and opens a "…" dialog configuring it and choosing its solver, whose settings are edited in a form generated from the solver's configuration (ipax's options as collapsible groups). Planning problems and solvers expose `config_model()` like the dose engines.
- User base data: machine files, RBE tables and stopping power tables are also found in the matching folder below the data directory (`~/.pyradplan/machines`, `~/.pyradplan/rbe`, `~/.pyradplan/physics/stopping`), next to the ones shipped with pyRadPlan and also in later sessions. Files can be copied there by hand or added with a check of their content: `pyRadPlan.machines.add_machine_file()`, `pyRadPlan.biology.models.add_rbe_table()` and `add_stopping_power_table()`. `pyRadPlan.core.list_base_data()` lists the files of a kind with their source and `remove_base_data_file()` deletes an added one; shipped files cannot be replaced or removed. The GUI has a new *Base Data* menu: an overview of all machines, RBE tables and stopping power tables with adding and removing, and direct entries to add a machine file or an RBE table. The plan editor's machine and biological model lists update right away
- Dij sampling in the photon SVD pencil beam engine (`enable_dij_sampling`, on by default, configured through `dij_sampling`). The low-dose tail of each bixel is sampled stochastically (reproducible through `random_seed`), so photon dose influence matrices are sparser and their tail values differ from earlier versions
- Ion stf generators gained `use_given_eq_density_cube` (replacing `use_given_wet_image`) and `ignore_outside_densities`, mirroring the pencil beam dose engines. Both are recorded on every generated ion beam, and the dose engines warn if they differ from their own settings, or, separately, if an ion stf does not record them (e.g. an imported one), since its energy selection then cannot be verified
- Beam angle presets: `pyRadPlan.stf.BeamAnglePreset` with a registry (`register_beam_angle_preset`, `get_beam_angle_presets`) listing presets typical for a radiation mode first. Built-in presets: single field, lateral opposing, AP/PA opposing, 3 equidistant fields, 4-field box and 5/7/9/12-field IMRT stars. The GUI plan widget offers them in a "Choose preset…" menu next to the couch angles that overwrites the gantry and couch angles; arrow keys move through the menu without changing the form, Enter applies a preset and Escape cancels, and the order follows the radiation mode, also for imported plans
- A documented and engine-tested custom biological-model extension contract. `register_model` is usable as a decorator, validates model declarations, and checks every name before modifying the registry; dose engines validate custom evaluator bindings, declarations, per-energy kernel fields and returned quantity names at their public boundaries.
- Biological models declare the reference photon parameters their formulation needs to be positive (`BiologicalModel.requires_positive_reference`); the dose engines validate that declaration against the `alpha_x` / `beta_x` of all structures before a calculation starts. The RBEmin/RBEmax models need `alpha_x > 0`, McNamara additionally `beta_x > 0`
- Dose engines declare which biological quantities they supply (`DoseEngineBase.bio_capability()`, `bio_quantities()`): pencil-beam engines read the machine's kernels (α/β, z\*, LET, fluence spectra), Monte Carlo engines only what they score themselves (FRED: dose-averaged LET). Biological model availability depends on the engine, so kernel-based formalisms are not offered for Monte Carlo engines; `get_engine_class()` resolves the engine of a plan without creating it
- `xp_utils.device_cache_key()`: hashable identity of an array's device for use as a dictionary key. It prefers the backend's own device object (which distinguishes `array_api_strict`'s logical devices, all of which share the DLPack tuple `(1, 0)`) and falls back to the DLPack `(device_type, device_id)` tuple only for backends whose device objects are unhashable
- Development implementation plan for explicit optimization quantities and opt-in `dose_auto` strategies, including prescription conversion, fraction normalization, GUI integration, and migration (design only).
- Biological models (`pyRadPlan.biology.models`): constant RBE, LET-based LQ models (Wedenberg, McNamara, Carabé, Mairani helium, linear scaling), and three formalisms evaluating base data of any radiobiological model: precomputed α/β kernels (`alpha_beta_kernels`), α/β tables averaged over the fragment fluence spectra (`alpha_beta_tables`) and z\* kernels (`zstar_kernels`, α = α_0 + β_0·z\*). Models are lightweight parameter objects declaring `required_quantities` and `output_quantities`; per-calculation state lives in a `BioModelEvaluator` created by `model.evaluator(machine, voxel_params)`, which evaluates named inputs from `BioEvaluationContext` into a mapping-backed `BioModelResult` and converts them to its declared additive influence quantities; discrete tissue classes are selected through a `TissueParameterLookup` (`"exact"`)
- `Plan.bio_model` accepts a model name, a `{"model": name, **parameters}` dict or a model instance, validates it against the radiation mode and serialises it back. Ion plans default to a biological model (`pyRadPlan.plan.default_bio_models`; protons: `constant_rbe`, helium: `HEL`, carbon/oxygen: `alpha_beta_kernels`; photons/VHEE: `none`). If the model cannot be applied to the patient (e.g. no machine tissue class matches a structure's tissue, or the machine lacks the required kernels), the dose engine warns and calculates physical dose only (`dij.bio_model` is then `None`); pass `calc_bio_dose=True` to make this an error
- `Plan.dose_convention` (`"per_fraction"`, default, or `"total"`): whether objective reference parameters (scalar values and reference images) and reported results refer to one fraction or to the total course. Conversions follow each quantity's declared fraction scaling (`RTQuantity.fraction_exponent`, `total_course_factor()`): doses and effects scale with the number of fractions, `sqrt_beta_dose` with its square root, LET not at all; custom quantities must declare it to be used with `"total"`. `Dij.compute_result_*` take `num_of_fractions` for the scaling, and the optimizer logs the interpretation it applies
- `Dij.bio_model`: the biological model the dose engine used (validated like `Plan.bio_model`; `None`, dict or instance), serialised as its parameter dict; `dij.rbe` is derived from it for constant-RBE models and a legacy scalar `rbe`/`RBE` (matRad) is folded into a `constant_rbe` model on import and written back as `RBE` on export. `alphax`/`betax` carry one column per CT scenario
- `rbe_x_dose` quantity (`RBExDose`) with two paths decided by `dij.bio_model` (`RBExDose.choose_path`): LQ inversion of the `effect` (`lq_inverse_dose`) or the constant RBE; models providing alpha/beta without matrices on the dij raise a clear error. Result assembly in `Dij` uses the same rule and inversion
- `QuantityResolver.try_get`; optional quantity dependencies that cannot be computed for a dij are skipped instead of failing the resolution
- Tissue properties (`pyRadPlan.biology.tissues`): `TissueProperties` carries the reference photon LQ parameters, `LEMTissueProperties` adds the LEM cell parameters (`d_t`, `r_nucleus`) and its `version` (LEM I to LEM IV), and `MKMTissueProperties` the MKM ones (`r_nucleus`, `r_domain`, `alpha_0`, `beta_0`). `TissueProperties.from_dict` picks the subclass from the `model` entry, taking a LEM version it names (`"LEM_II"`) over into `version`, so machine files carrying LEM or MKM tissue parameters keep them. Each class declares the fields identifying its tissue classes (`TissueProperties.identifying_fields`), which `matches`/`lookup` compare by default; LEM and MKM tissues never match each other, and neither do two LEM tissues of different versions
- `VOI.tissue_properties`: the tissue properties of each structure (one of the `pyRadPlan.biology.tissues` classes, also accepted as a dict with a `model` entry). It is the source of truth for the structure's `alpha_x` / `beta_x`: assigning either side updates the other, and conflicting values at construction raise `ValueError`. The full tissue properties (model, LEM version, cell and MKM parameters) are saved and restored by the npz and NIfTI/NRRD/MetaImage formats and in the matRad `.mat` cst (as an additional `tissueProperties` entry next to `alphaX` / `betaX`); files without them load from `alpha_x` / `beta_x`. Tissue properties compare equal when their unset (NaN) parameters are unset in both. The reference parameters α_x / β_x of a tissue are never unset: a missing value is estimated from the model parameters (MKM / mMKM), taken from a base-data tissue class when one is applied, or set to the generic 0.1 / 0.05 (`default_reference_parameters()`, also for older files); `reference_sources` records it per value (`explicit`, `published`, `estimated`, `base_data`, `default`; `reference_source` summarises both) and is saved in all formats, so overriding only α_x keeps β_x derived. `adopt_provenance` converts a tissue or cell line preset to another model, keeping the parameters both share, and `apply_tissue_class` copies a base-data tissue class onto a structure's tissue
- Biological models separate the formalism (how pyRadPlan evaluates the biology) from the provenance of the base data (the radiobiological model that produced the kernels or tables, e.g. LEM I or MKM). Machine files can declare their kernel sets (`machine.meta.kernelSets`: kind, fields, variant, provenance, reference, default) and the provenance of each tissue class (`tissueParameters`: `model`/`version`, `ref_Kernel`, `column`); RBE tables declare their formalism, provenance and reference. The declarations are exposed as `machine.kernel_sets`; files without them keep working, with the provenance inferred from their tissue classes or reported as "model not declared". The data-driven formalisms choose among several kernel sets with the optional `data_model` (provenance) and `kernel_set` parameters, LET- and z\*-based models among quantity variants with `quantity_variants`; without them the only, or the default, matching set is used. Tissue types are registered per provenance (`register_provenance`, `get_provenance`). A structure's tissue is matched to the base data by its parameters; its provenance (e.g. MKM vs mMKM, the LEM version) is a label: a differing label is evaluated with the base data's model and reported as a warning, never an error. Formalisms declare the tissue parameters they need at runtime (`required_tissue_parameters`, e.g. α_0 and β_0 for z\* kernels). The "Biological base data" page of the user guide documents the metadata for producers of base data. A tissue class parameter the base data leaves unset is not compared when matching a structure's tissue
- `bio_model_options(radiation_mode, machine, engine)` lists the biological models a machine and dose engine can run, one per formalism and kernel set, labelled e.g. "α/β kernels · LEM I", with the reason when one is unavailable. `BiologicalModel.check_tissues(machine, cst, engine=...)` reports every structure whose tissue cannot be evaluated (errors: no matching tissue class, with the closest one as suggestion; incompatible tissue type; missing parameter; invalid reference α_x/β_x) or carries a different provenance label than the base data (warning `provenance_differs`, with an optional relabel via `apply_provenance_fixes`); `TissueIssue.severity` tells them apart and only errors stop a calculation. The dose engines run the same check before a calculation. `BioMachineSummary.from_machine()` provides a lightweight, cacheable summary both accept in place of a loaded machine
- GUI: the biological model dropdown lists the models the selected machine and dose engine offer ("formalism · base data model"), with unavailable ones disabled and the reason in the tooltip; a plan model the machine cannot run is kept and marked "not supported by this machine". A warning marker next to "Set tissue parameters" lists structures whose tissues do not match the selected model. Switching the radiation mode, machine or dose engine replaces a model the new selection cannot run by its default and says so in the status line
- GUI: the tissue editors list the selected base data's tissue classes and the cell line presets of its model first, then all other presets grouped by model with their source; a preset of another model is converted to the base data's model, with a note on where the values came from. While editing, parameters that differ from the closest base-data tissue class are highlighted with the expected value, "Match base data" applies that class, and α_x / β_x not entered explicitly are shown in grey italics with their origin. On OK the editors ask before applying tissues the model cannot be evaluated for; a tissue labelled with another model than the base data (e.g. MKM for mMKM z\* kernels, another LEM version) is only tinted and offers an optional "Relabel as <model>". Before a dose calculation, tissues that cannot be evaluated offer to calculate the physical dose only (label differences are only reported), which sets the plan's biological model to `none`; invalid α_x/β_x block the calculation. Optimizing objectives on biological quantities with a dose influence computed without a biological model is explained before the run
- The generic carbon machine declares its α/β kernels as LEM IV ("α/β kernels · LEM IV"; the LEM cell parameters of this data are not documented and are left unset). The generic oxygen machine declares its kernel sets ("α/β kernels · LEM I"; "z\* kernels · mMKM", an mMKM dataset with saturation-corrected z\*), and the bundled LEM I RBE table its LEM version and reference
- GUI: biological model and dose convention selection in the plan widget (doses default to `"total"` there), a "…" dialog editing the model parameters (`BiologicalModel.config_model()`) and a "Set tissue parameters" table editing the tissue properties of all structures (RBE model per structure and its parameters). The table also lists the tissue classes of the selected machine's base data to apply to the selected structures, which is the way to obtain parameters the RBE model can match. Switching the radiation mode preselects a matching model (protons: `constant_rbe`, helium: `HEL`, carbon/oxygen: `alpha_beta_kernels`, photons/VHEE: `none`); the optimized-quantity field shows "auto", as the optimizer derives the quantity from the objectives
- GUI: the published cell line presets (`CELL_LINE_PRESETS`: HSG, CHO, T1, V79 for MKM and the LEM variants) are offered in both tissue editors - the plan widget's tissue parameter table and the VOI metadata dialog. Applying one fills all parameters of its model, unlike a base data tissue class which only supplies the parameters the model matches on. `TissueProperties.from_preset` now records the cell line it was built from. The LEM version is edited alongside those parameters in both editors
- Cell line presets carry the source of their values (a citation or any other note; `"Unverified"` when not confirmed, `"Unpublished"`), shown next to each preset in the GUI; tissues built from a preset record it as `cell_line_source`. A cell line can have several presets per model, one per publication, labelled by source; `TissueProperties.from_preset(..., source=...)` and `get_cell_line_preset(..., source=...)` pick one, `registered_cell_line_presets()` lists them and `register_cell_line_preset` adds presets with their source. Preset reference values taken from a publication are marked `published` and are not re-derived. The MKM/mMKM presets use published parameters where available: HSG · MKM from Okamoto et al. 2011, HSG · mMKM from Inaniwa et al. 2010 (matching the generic oxygen machine's z\* tissue class), CHO, T1 and V79 MKM from Kase et al. 2008 with the published X-ray reference α_x/β_x (Furusawa et al. 2000; Elsässer & Scholz 2007); further sets from Kase et al. 2006 and 2008 (HSG MKM), HSG mMKM with the Furusawa 2000 reference, Elsässer et al. 2008 (HSG LEM III), Krämer & Scholz 2000 (CHO LEM I) and Elsässer & Scholz 2007 (V79 LEM). LEM presets cite their original papers, Manganaro et al. 2018 Table 1 where no original was found. Each source names its table or page
- Tissue parameters are split into model parameters (`model_parameter_fields`; for LEM including α_x/β_x, for MKM/mMKM r_nucleus, r_domain, α_0, β_0) and the reference parameters α_x/β_x used for RBE (`reference_fields`). MKM and mMKM derive their reference parameters as α_x = α_0 + β_0·z_1D,ref, β_x = β_0, with the dose-mean specific energy of a reference radiation (saturation-corrected z\*_1D for mMKM); the reference radiation is selected per tissue (`reference_radiation`, default 200 kV X-rays with y_D = 4.2 keV/µm measured in a 1 µm site, Coppola et al. 1976 as quoted by Okamoto et al. 2011; also built in: TEPC-measured 200 kV X-rays, Co-60 and 6 MV X-rays). Reference radiations carry their source, further ones are registered with `register_reference_radiation`, and a preset selects its reference radiation. Derived values follow changes of the model parameters until they are set explicitly
- GUI: both tissue editors show the model parameters and the reference radiation parameters (for RBE) as separate groups; for MKM/mMKM the reference parameters are derived live from the model parameters (shown in grey italics with the formula and reference radiation in the tooltip), and "Derive from model" discards an explicit override. A "Reference radiation" selector chooses the reference radiation of MKM/mMKM tissues
- `TabulatedRBEModel` exposes the tissue classes its tables are tabulated for: `table_tissue_classes` for the loaded table, `available_quantity_tables()` and `available_table_tissue_classes()` for the whole RBE table folder. They carry every parameter a table was computed with (LEM version, cell geometry), not just `alpha_x` / `beta_x`
- GUI: with a tabulated RBE model selected, both tissue editors offer the tissue class of every RBE table next to the machine's own, so a tissue the model can run for can be picked without knowing the tables
- `find_machine_file(radiation_mode, machine_name)` locates a machine's base data file without reading it; `load_from_name` uses it
- docs: biological models, `dose_convention` and the `"auto"` quantity switches in the user guide; `pyRadPlan.biology` API pages
- matRad interoperability of biological models: `pln.bioModel` names (`constRBE`, `LEM`) and model structs are understood on import (`bio_model_spec_from_matrad`); `Plan.to_matrad()` writes the matRad model name and preserves explicitly configured parameters in `bioModelParameters` for a lossless pyRadPlan `.mat` round trip
- `bio_influence_from_let` derives the evaluator's declared biological influence matrices from physical dose and LET·dose matrices; the FRED engine uses it for LET-based models (`calc_bio_dose="auto"`) and stores the LET matrix under the canonical `let_dose` name
- TOPAS scores the dose-averaged LET of protons and computes LET-based biological models (e.g. `WED`, `MCN`, `CAR`, `LSM`) for proton plans
- `Plan.machine` accepts a loaded `Machine` object; the GUI plan widget lists it as "<name> (from plan)", builds the biological model options and tissue checks from it and keeps it on Apply; steering and dose calculation use the loaded machine's base data, and dose engines raise if it does not match the steering information's machine name or radiation mode
- GUI: the plan widget's beam-count indicator became an editable spin box that fills the gantry angles with that many equally spaced angles (e.g. 8 beams -> 0, 45, ... 315 deg), and the couch angles now follow the gantry angles once the gantry edit is finished — a single couch angle is repeated for every beam, otherwise an added beam gets a couch angle of 0, and a removed one drops its angle, so the two fields always match in length
- GUI: a "Discard" button next to "Apply" in the plan panel resets the form, including the dose-engine settings, to the applied plan
- GUI: before calculating the dose influence, optimizing, recalculating the dose or saving the plan or workspace, the workflow panel asks what to do with plan changes that are not applied yet: apply them, continue with the applied plan, or cancel. Applying them before optimizing or recalculating the dose outdates the dose influence, so that step does not run
- GUI: an "Orientation" toggle in the visualization panel (on by default) shows a small figure of the patient in the viewer's corner, lying as the patient does in the displayed plane and cut like the slice (seen from the feet it shows a cross-section of the trunk with the nose anterior), with the patient direction (R/L, A/P, S/I) at each edge; it follows the CT's direction matrix, so rotated or oblique images get the right letters
- GUI: a "Beams" overlay in the visualization panel drawing each beam as a line from its source towards the isocenter, projected onto the displayed plane. All sources lie at the same distance from the isocenter, the largest circle around it that fits in the slice, so beams leaving the plane appear shorter. Beams that are not coplanar with the view are drawn as wedges whose source end widens when the source lies in front of the plane and narrows when it lies behind it, and whose label is marked ⊙ (coming out of the screen) or ⊗ (going into it); the out-of-plane angle is in the tooltip. A beam along the viewing direction is marked ⊙ or ⊗ at the isocenter. The geometry comes from the generated steering information while it matches the plan's gantry/couch angles and otherwise from the plan, so the beam arrangement can be checked before the stf is generated and follows the plan when its angles change. In the main window the overlay follows the plan panel's gantry/couch angles while they are edited, drawing changed beams dashed and marking their label with "*" until the plan is applied. Beams can be rotated by dragging their source marker: a dashed ellipse shows the gantry orbit and the label the angle in whole degrees; releasing enters the new gantry angle in the plan panel, to be applied or discarded with the other plan edits (the standalone viewer writes it to the plan directly), and Escape cancels the drag. A beam can be dragged in every view that does not see its orbit edge-on, so a couch-rotated beam is dragged e.g. in the sagittal view; otherwise the tooltip names the view to use
- GUI: a "Change all quantities…" selector above the objectives table sets one quantity on the objectives of all VOIs at once, while the per-objective Quantity column keeps individual overrides; a newly added objective takes the quantity all existing objectives share.
- GUI presentation modes: the new `GuiSettings` section (`pyRadPlan.settings.gui`, `PYRADPLAN_GUI_*` variables / `.env`) carries `ui_mode` (`"default"` or `"educational"`), switchable at runtime via *File → UI Mode* or the *Settings → GUI* dialog. The plan widget follows it (`PlanWidget.set_ui_mode`/`ui_mode`, `mode_changed` signal, `pyRadPlan.gui.widgets.UIMode`): the educational presentation restricts editing to radiation mode, beam angles, isocenter, bixel width / spot spacing, biological model, tissue parameters and dose-grid resolution, and shows the remaining advanced configuration greyed out; locked fields keep their values, so switching modes never changes the plan built on Apply
- GUI: the quality indicator panel of the analysis window ("Show DVH / QI") is now populated. Columns follow the computed metrics, the D_x/V_x reference values (V_x in the unit of the shown quantity, remembered per quantity) and the displayed reductions are selectable, and the table can be copied or exported as CSV. `QITableWidget.update()`, which shadowed `QWidget.update()`, is replaced by `set_qis()`
- `QICollection.from_masks`, `StructureQIs.compute_from` and `StructureQIs.from_voxels`: mask- and voxel-level entry points for quality indicators, mirroring `DVH.compute`, for callers holding plain arrays rather than a `StructureSet`. Also `format_metric_label`, `QICollection.metric_ids`, `QICollection.default_ref_doses` and `DEFAULT_REF_VOLS`
- `pyRadPlan.gui.analysis_viewer(cst=None, result=None)` launches the DVH/QI window standalone, falling back to the shared workspace; it previously raised `NotImplementedError`
- GUI: a "Stop" button next to "Refresh" in the workflow panel stops the running calculation. An optimization returns its last iterate; dose influence calculation, steering generation and imports are aborted at their next progress step (e.g. the next ray) via `ComputeCancelledError`, which progress steps of `ProgressReporter` now raise once a stop is requested through the active `ComputeControl`
- GUI: an interactive DVH plot in the analysis window. Hovering shows a data cursor listing every curve's volume at the mouse position. Clicking a curve or a QI table row highlights that structure in both. "Show in DVH" checkboxes next to the D_x and V_x inputs mark the table's D_x and V_x points on the curves, each kind separately; selecting such a cell or clicking its marker adds a solid line at the value and a dashed line at the parameter (e.g. D98: dashed at 98 %, solid at its dose). Dragging the dashed line moves the point along the curve, and double-clicking the plot picks a new point; after confirmation in a short dialog the point replaces the old metric or is added to the D_x / V_x inputs
- GUI: `pyRadPlanGUI` / `pyRadPlan.gui.gui()` show a splash screen right away, with a progress bar and a status line counting the steps (e.g. `Loading optimization… 7/15`), and the array backends while they are probed (e.g. `Detecting array backends: CuPy…`), while pyRadPlan's subpackages load and the main window is built, so slow starts (e.g. the first launch after a reboot, which can take close to a minute) give visible feedback
- Phantoms are base data: besides the shipped TG119, every `.mat` (matRad) or `.npz` file in `~/.pyradplan/phantoms` or in the `phantoms` folder of a shared base data folder is a phantom, named by its file name without the ending. `pyRadPlan.io.list_phantoms()` lists them with their source
- Shared base data folders: the `PYRADPLAN_BASE_DATA_PATH` setting (`pyRadPlan.settings.base_data_path`, also in a `.env` file or the GUI's Settings → Preferences) lists folders separated like `PATH` (`;` on Windows, `:` elsewhere), each laid out like the data directory (`phantoms/`, `machines/`, `rbe/`, `physics/stopping/`). Their files are found after the user's own, e.g. to give a course's installations the same preselected cases and machines. `pyRadPlan.core.shared_base_data_roots()` and `shared_base_data_dirs()` return the folders; the Base Data overview lists their files as "Shared"
- GUI: File → Open Example Phantom loads a phantom from all phantom folders without browsing for its file, also in the desktop installers. The list is read again whenever the menu opens, and "Open Phantom Folder" opens `~/.pyradplan/phantoms`
- `pyRadPlanGUI TG119`: the console script and `pyRadPlan.gui.gui()` accept the name of a phantom in place of a path. `pyRadPlan.io.phantom_path` and `available_phantoms` resolve the phantoms by name
- GUI: a Help menu with links to the documentation and the source repository, a "Third-party Licenses…" browser listing the installed packages with their license texts, and an "About pyRadPlan…" dialog showing the version, the BSD license note and the research-and-education / not-for-clinical-use disclaimer
- A per-user `.env` file at `<data_dir>/.env` (`~/.pyradplan/.env` by default, relocatable via `PYRADPLAN_DATA_DIR`) is read for all `PYRADPLAN_*` settings, the AI provider API keys and `KMP_DUPLICATE_LIB_OK`, so an installed desktop app can be configured without a writable working directory; a `.env` in the working directory keeps precedence, and real environment variables win over both
- Desktop installers: a Briefcase project under `packaging/briefcase` packages the GUI (CPU-only) as a Windows MSI, macOS DMG and Linux .deb, with a bundled smoke test and a `Desktop installers` GitHub Actions workflow that attaches the installers to a release
- Browser container: `packaging/container` runs the Qt GUI through Xpra's HTML5 client,
  with a Compose example and shared smoke test; GitHub and GitLab build and test the
  image and publish tagged releases to their container registries.
- Responsive layout, favicon and links to Group Website, LinkedIn and GitHub in documentation website

### Changed

- The TOPAS dose engine writes its date-stamped simulation directory to `<data_dir>/topas/` (`~/.pyradplan/topas/` by default) instead of into the installed package, which may be read-only; `simu_dir` can still be set explicitly
- The data folders shipped with pyRadPlan use snake_case: `pyRadPlan/data/RBEtables` is now `pyRadPlan/data/rbe`, `SPtables` is `physics/stopping` and `TOPAS` is `topas`. Code reading these folders through `importlib.resources` needs the new package names (e.g. `pyRadPlan.data.rbe`); table names in plans are unchanged
- The documentation tutorials are built from the jupytext example scripts in `examples/` and the documentation shows example outputs for releases only, from notebooks executed and committed during the release; examples are not executed in CI or on Read the Docs; example notebooks are no longer part of the repository
- The pencil beam dose engines and the ion stf generators no longer ignore densities outside the patient contours by default (`ignore_outside_densities=False`), so air outside the patient is traced for dose calculation and energy selection alike. Set it to `True` on both to restore the previous dose engine behaviour
- `StfGeneratorIMPT` defaults to a `longitudinal_spot_spacing` of 2 mm (was 3 mm); together with the energy layer thinning below, ion plans get different energy layers than before
- **Breaking:** the two VOI color fields are collapsed into one. `VOI.visible_color` (optional, `None` when unset) and `VOI.default_color` (the type-bound default) are replaced by a single non-optional `VOI.color` (alias `visibleColor`, so the matRad/camelCase serialization name is unchanged), defaulting to the VOI type's first entry in `DEFAULT_VOI_COLORS`. Consumers no longer need `voi.visible_color or voi.default_color`, and "did the user pick a color?" is now `"color" in voi.model_fields_set` rather than a `None` check; colors that `StructureSet.set_colors()` assigns stay out of `model_fields_set` and are kept when the structure set is revalidated. Passing `visible_color=` when creating a VOI still works but emits a `DeprecationWarning` (`None` selects the type default), `default_color=` is ignored with a `DeprecationWarning`, and reading `voi.visible_color` / `voi.default_color` raises `AttributeError`. The `visible_color` key in the npz and SimpleITK-sidecar VOI metadata is renamed to `color`; the former key is still read, so files written by earlier versions keep their colors
- GUI: changing a VOI's type in the VOI dialog gives it the new type's default color unless a color was picked for it, instead of always keeping the color of the former type
- All modules share one pint unit registry (`pyRadPlan.core._units.ureg`) instead of creating eleven; once the numerical stack is loaded each registry took about half a second to build, so `import pyRadPlan` is several seconds faster; units from different modules (e.g. quantities and quality indicators) can now be compared and converted into each other
- GUI: the viewer and the analysis window start on the RBE-weighted dose when the result has one, i.e. was computed with a biological model, and on the physical dose otherwise
- GUI: the viewer opens a newly loaded image at the isocenter slice (the center of mass of the targets while the isocenter is automatic) instead of the middle slice, follows the isocenter until a slice is picked, and keeps the current slice when a new result, e.g. of an optimization, is shown
- Optimizing RBE-weighted dose is considerably faster, on GPUs about four times per objective and gradient evaluation: the LQ inversion runs in the precision of the influence matrices instead of the double precision of the reference `alpha_x` / `beta_x`, and quantities only needed as dependencies of the optimized ones (e.g. the physical dose below the RBE-weighted dose) are no longer evaluated. The LQ inversion uses a form without cancellation at low effect, so single precision stays accurate there
- GUI: the DVH plot of the analysis window is drawn with pyqtgraph instead of matplotlib, like the other GUI plots: it zooms and pans with the mouse, and its context menu offers "View All" and export to PNG, SVG or CSV (replacing the matplotlib toolbar)
- The `gui` extra installs `pyside6-essentials` (the core Qt modules the GUI uses, ≥ 6.4 and < 6.12: PySide6 6.12.0 segfaults on Linux while tearing down the GUI's widgets, e.g. at exit) instead of the full `pyside6`, which leaves out about 450 MB of Qt add-on modules; an existing full `pyside6` installation keeps working
- GUI: the DVH plot and the plots of the optimization status window take their background, text, axis and grid colors from the Qt palette, so they follow the light or dark color scheme, also when it changes while the GUI runs
- GUI: quantities and biological models are listed by their name (`RTQuantity.name`, e.g. `RBExDose`; the new optional `BiologicalModel.name`, e.g. `Constant RBE`) instead of their identifier; an open dropdown additionally shows each identifier faintly in parentheses. The overlay-quantity and DVH/QI analysis selectors are split into a quantity dropdown and a second one choosing the full plan or a single beam, and saved result snapshots are listed per quantity with their tag, e.g. `dose (protons_30fx)`
- `import pyRadPlan` no longer imports its subpackages: the names it exports (e.g. `pyRadPlan.CT`, `pyRadPlan.calc_dose_influence`, `pyRadPlan.settings`) and its subpackages (e.g. `pyRadPlan.dose`) are imported on first access, so `import pyRadPlan` takes a fraction of a second instead of several seconds, and the GUI can show its splash before the numerical stack loads. The OpenBLAS check of `xp_utils.warn_on_unreliable_openblas()` accordingly runs when the array backends are first loaded rather than on `import pyRadPlan`
- CuPy, PyTorch and JAX are imported only when pyRadPlan selects or probes them (e.g. `choose_array_api_namespace()` with `prefer_gpu`) or when your own code imports them, instead of all three whenever pyRadPlan is imported. A session using one backend no longer pays for importing the others (several seconds, much more on a cold start). The probing for a GPU backend happens only with `settings.xp.prefer_gpu`. `xp_utils.cp`, `xp_utils.torch` and `xp_utils.jax` still give the module, or `None` if it is not installed; the new `xp_utils.BACKENDS`, `import_backend()`, `backend_installed()` and `observe_backend_imports()` expose the deferred loading, and Array API namespaces unknown to pyRadPlan keep working through the generic code paths
- `pyRadPlan.ai.agents` imports pydantic-ai only when an agent function is first used; the settings, `available_models` and `pop_last_run_usage` stay lightweight, so the GUI no longer loads pydantic-ai at startup
- Unit symbols in quality indicator metric ids (e.g. `V2keV / μm`), QI table labels and the AI QI summary always write the micro prefix as Greek mu (U+03BC), via the new `pyRadPlan.analysis.format_unit_symbol`. pint 0.26 switched from the micro sign (U+00B5) to Greek mu, so metric ids previously depended on the installed pint version
- GUI: the secondary ("Compare") quantity of the DVH/QI analysis window is drawn as dashed curves on the primary x axis, rescaled to the primary unit, only when the units are compatible; otherwise it gets a second x axis at the top instead of sharing a mislabelled axis. The QI table follows the primary quantity. DVHs are computed when a quantity is shown rather than for every quantity when the window opens
- Legacy optimization quantity conversion (`convert_dose_objectives`, default on) no longer overwrites every objective's quantity. With a biological model on the dij it converts physical-dose objectives to `rbe_x_dose` only when no objective already uses a biological quantity (`rbe_x_dose`, `effect`, ...), and keeps them on physical dose otherwise; objectives on other quantities such as LET are used literally. Either outcome is logged as a warning and shown in a dialog in the GUI. Set `prop_opt["convert_dose_objectives"] = False` to use every objective's quantity literally
- Every dose engine now records the biological model it used on the dij, so a constant RBE works through the common result assembly for photons as well; an engine that cannot compute a model's declared outputs (e.g. TOPAS or the photon SVD pencil beam for a variable-RBE model) warns and calculates physical dose only, or raises with `calc_bio_dose=True`
- `RBExDose` with a constant RBE scales the physical-dose vector instead of building a scaled copy of the influence matrix on every evaluation, and chains its derivative through the physical-dose quantity
- `ExactClassLookup` converts the reference tissue classes into the caller's namespace/device/dtype once instead of per bixel, and skips the redundant per-bixel match check (and its device synchronization) once the whole dose grid has been validated. It also rejects empty or inconsistent class declarations
- `calc_let` and `calc_bio_dose` of the particle engines accept `"auto"` (new default): supported biological influence matrices are computed whenever the evaluator declares them and LET whenever the machine provides it (pencil beam) or the model requires it (FRED); `False` switches the matrices off explicitly (LET-based models still receive the LET kernel in the pencil-beam engines), `calc_bio_dose=True` without an evaluator providing influence quantities raises. FRED sets `Dij.rbe` for constant-RBE models; the unused `calc_bio_dose` of the TOPAS engine was removed
- Documentation style update to adhere to the logo color scheme; the light theme meets the WCAG AA contrast standards

### Deprecated

- `use_given_wet_image` of the ion and VHEE stf generators; use `use_given_eq_density_cube`

### Fixed

- GUI: started without a console (e.g. with `pythonw`), dose calculations failed with `AttributeError: 'NoneType' object has no attribute 'write'` and the GUI froze after the error dialog: the console progress bar wrote to the missing `sys.stderr` and left tqdm's lock held. The GUI now discards console output when there is no console, and `ProgressReporter.track` draws no console bar without a `sys.stderr`
- No more `Requested GPU device is not available ... Falling back to CPU` warning on CPU-only installs (no cupy/torch/jax): when a GPU is merely preferred but no GPU-capable backend exists, numpy is the only choice and the fallback is logged at debug level. The warning is kept for a real mismatch, i.e. an explicitly set `preferred_gpu_array_backend` or a torch/jax/cupy namespace whose GPU is unavailable
- The pyRadPlan wheel no longer ships the repository's `test/`, `docs/`, `examples/` and `benchmark/` directories: package discovery is restricted to `pyRadPlan`
- GUI: editing a number field of the objectives table or the configuration dialogs, e.g. a reference dose or a penalty, gave a value ten times too large or more in locales with a decimal comma: the fields displayed a decimal point, which these locales read as a thousands separator, so overwriting the "60" of "60.0" with "45" set 450. The fields now display the decimal separator of the locale. The parameter fields of the objectives table are also no longer sized for their full ±1e9 range
- Ion machine files listing more focus sizes (`initFocus.SisFWHMAtIso`) than foci with beam optics, as the HIT base data with fluence spectra does, load again; the surplus sizes are ignored. Energy spectra given as a histogram (`energySpectrum.type = 'histogram'` with `energy_MeVpN` and `weight`) are read as well; the Monte Carlo engines use their weighted mean and spread
- FRED: ion energies are written per nucleon (`Tu`, `EuFWHM`), as the machines tabulate them; carbon was simulated with about a twelfth of its energy before. FRED is now available for oxygen plans (it was registered as `oxygen16`) and writes helium and oxygen inputs. Ion calculations with FRED are not validated yet (the oxygen test case's dose is about 20 times the reference) and warn about it; proton calculations agree with the reference
- GUI: the single spot spacing field of the plan widget wrote its value to both `bixel_width` and `longitudinal_spot_spacing` for ion plans, silently overriding the longitudinal spacing with the lateral one. The field ("Bixel width / spot spacing") now only sets `bixel_width`; a `longitudinal_spot_spacing` set in the plan is kept
- `PhotonPencilBeamSVDEngine` cut off penumbra dose in bixel-based calculations: the lateral cutoff now includes half the bixel diagonal, as for field-based ones
- Isocenter and beamlet placement ignore targets without objectives, falling back to all targets if none has any (`StructureSet.target_center_of_mass()`, `optimization_target_mask()`, `optimization_target_voxels()`)
- The target margin for beamlet placement no longer extends outside the patient
- `StfGeneratorIMPT` ignored `longitudinal_spot_spacing`; energy layers are now thinned to it
- Ion stf generators no longer add a bixel-width margin around the target
- Ion energy selection traced densities outside the patient, unlike the dose engine; they are now masked
- GUI: Recalculate Dose rejects changed beam angles or beam counts until the dose influence and optimization are rebuilt, preventing a result computed with the old geometry from appearing current beside the new beam preview.
- GUI: Discard restores beam angles, bixel/spot spacing and dose-grid spacing even when an imported plan leaves those fields implicit.
- GUI: the "Change all quantities…" control uses a menu button so keyboard navigation does not apply intermediate quantities or reset to the first entry; Enter confirms the selected quantity and Escape cancels.
- Importing a matRad `cst` with a single structure failed: the MATLAB reader squeezes the 1x6 cell into a flat row, which was then iterated column by column. A flat row is now recognised by the VOI name in its second column and treated as a single structure
- GUI: the DVH/QI analysis window is now top-level, so it gets its own taskbar button instead of being an owned child window that could not be reselected; it still closes together with the viewer that opened it
- Setting `allow_keyboard_cancel`, `cancel_key` or `allow_esc_cancel` on a solver after construction had no effect: `SolverBase.__init__` mirrored the settings onto its `KeyboardListener` once, and `solve()` then consulted the listener's stale copies, so the listener thread still started (and a disabled cancel key stayed live). The solver's current values are now applied to the listener immediately before it starts, and the listener logs when cancellation is requested but no non-blocking keyboard input is available instead of silently skipping it
- The proton LET optimization tutorial now disables legacy objective conversion, so its `let_dose` objective is evaluated as documented instead of being silently relabelled as physical dose.
- LET-based biological models produced NaN/Inf `alpha_dose` / `sqrt_beta_dose` entries for invalid or degenerate reference photon parameters (McNamara with `beta_x = 0`, every RBEmin/RBEmax model for `alpha_x = beta_x = 0`, and any negative, infinite or NaN `alpha_x` / `beta_x` — including Wedenberg's `beta_x`, which no model declares as positive), and `bio_influence_from_let` stored them in the sparse influence matrices. Dose engine setup now rejects reference coefficients that are not finite and non-negative for every model, then applies each model's stricter positivity declaration; voxels outside every structure evaluate to `alpha = beta = 0`; and the influence helper raises if a model still returns non-finite values
- Fragment spectra aggregating all isotopes of a charge (`A = NaN`) were dropped from the tabulated RBE models: ordinary equality never matches such an entry, so a spectrum of hydrogen plus aggregated carbon silently kept hydrogen only. Species are now matched by the documented aggregation convention (`match_fragment_species`), which `ChargedBeamFragmentSpectrum.get` uses as well
- The particle pencil-beam engine created the per-voxel `alpha_x` / `beta_x` arrays without the engine's device, so a non-default device failed when they were combined with the physical-dose and LET arrays
- Photon dose calculation dropped an accepted constant-RBE model: the dij carried neither `bio_model` nor `rbe`, so `rbe_x_dose` was unavailable
- `ParticlePencilBeamKernel` could not be rebuilt from its own `model_dump()` and rejected an existing `ChargedBeamFragmentSpectrum`: the matRad parser ran unconditionally (`KeyError: 'spectra'`), and absent optional kernel arrays were turned into 0-d NaN arrays
- FRED rejected LET-based models for machines without pencil-beam LET kernels although it scores LET itself, and accepted evaluators requiring further machine kernel inputs it cannot supply; both are now decided by engine-aware capability checks before a simulation starts. The input check is applied to the evaluator itself rather than to the model's intrinsic `output_quantities`, so an evaluator producing the additive influence quantities directly cannot bypass it
- The helium tutorial plotted outside the GUI fallback, so it requested `rbe_x_dose` from a plan without a biological model and used an undefined `view_slice` when the GUI is available. It now selects the Mairani helium model and plots inside the fallback branch
- Biological optimization: corrected the RBE-weighted-dose chain derivative without mutating the cached effect, added the linear LQ limit for `beta_x == 0`, made biological result assembly Array API-compatible, selected fragment spectra independently for every machine energy, and scaled total-course `sqrt_beta_dose` by the square root of the fraction count so that it remains consistent with the reported effect
- particle pencil-beam multi-Gaussian lateral model: kernels are interpolated along depth, so the weights/sigmas are `(n_components, n_voxels)`; the model is now evaluated in that orientation with array-API calls only, and 1-D `weight_multi` (single free weight) is supported
- `ParticlePencilBeamKernel` rejected multi-Gaussian kernels stored as `(n_components, n_depths)`; both orientations are accepted and the number of sigmas must be the number of weights plus one
- `ChargedBeamFocus.has_emittance` raised an `AttributeError` (checked non-existent fields)
- `ChargedBeamFocus.from_dict` handles 2-D focus tables (one focus per row); all foci of an energy are kept instead of the first list only
- particle pencil-beam lateral cutoff calibration no longer evaluates the biological model on a dummy bixel with hard-coded tissue parameters (failed for models without a (0.5, 0.05) tissue class)
- FRED: the energy spread was written to the plan as the machine's spectrum FWHM divided by 2.355 (i.e. a sigma), although FRED's `EFWHM` expects the FWHM itself, so the simulated energy spread was 2.355 times too narrow
- FRED: the −999 HU entry of the default HU lookup table had an RSP of 0.0011 instead of 0.001, inconsistent with its density and the −1024 HU entry
- FRED: rays without a `target_point_bev` (stfs not created by the stf generators) raised a `TypeError` when writing the plan; the target point is now derived from the ray position and source point without modifying the stf
- FRED: forward calculations with LET (`calc_let=True`, or a LET-based biological model) raised an `IndexError`, because the 3-D dose and LET cubes were indexed with flat voxel indices
- FRED: scorer-ij voxel indices (dij formats 21 and 31) are used in FRED's order, which already matches pyRadPlan's (z, y, x) C order; the x/y permutation in `read_sparse_dij_bin_v21` / `read_sparse_dij_bin_v31` and in `_finalize_dose` was removed
- Compatibility with pydantic 2.14: the custom validators and serializers of `Dij`, the steering information (`SteeringInformation`, `Ray`, `Beamlet`, `RangeShifter`), the scenario models and the photon machine passed their `ValidationInfo` / `SerializationInfo` on to pydantic's wrap handler, so creating scenario models from a dict and the matRad `.mat` round trip failed with pydantic 2.14
- The `sqrt_beta_dose` quantity, and with it the LQ `effect`, required a `sqrt_beta_dose` influence matrix on the dij. Like `alpha_dose`, it now falls back to `sqrt(beta_x) * physical_dose` from the dij's reference photon parameters, so the photon LQ effect can be optimized for any dij carrying `alphax` / `betax`. Both fallbacks are only used when these parameters are present, `rbe_x_dose` still uses a constant RBE when the dij has no LQ matrices, and the optimization evaluates only the quantities its objectives actually depend on
- `NonLinearFluencePlanningProblem` with `bypass_objective_jacobian = False` failed or assigned gradients to the wrong objectives when more than one quantity was resolved: objective indices were counted once per quantity instead of once per objective, the per-objective gradient rows were written with integer-array indexing the Array API does not support, and the LQ path of `rbe_x_dose` flattened all rows of its upstream gradient into one

## [0.5.0] - 2026-09-07

### Added

- Tests pinning the RTSTRUCT contour-to-mask fill rule on a grid small enough to read the expected masks off the page: the boundary tie-break, that a contour narrower than one voxel still produces voxels rather than vanishing, concave outlines, clipping at the grid edge, degenerate (zero-area) contours, and that several contours on one slice are combined. The conversion was additionally cross-checked against label maps exported from MITK Workbench for a 512x512x297 CT (3 differing voxels out of 17.6 million across four structures, two of them voxel-identical); that data is too large to vendor, so the miniature cases stand in for it
- `xp_utils.warn_on_unreliable_openblas()`, called on `pyRadPlan` import: emits a `RuntimeWarning` when NumPy is linked against an OpenBLAS older than 0.3.28, whose multithreaded GEMM can silently return corrupted, nondeterministic results (observed with the scipy-openblas 0.3.27 bundled in the NumPy 2.0 wheels)
- `xp_utils.stream_wait_event()`: enqueue a device-side ordering constraint on a stream via a recorded event instead of blocking the host (no-op on backends without stream support), and `xp_utils.is_host_device()`: check whether a device specification refers to a host (CPU) device via its DLPack device tuple
- `xp_utils.scatter()`: backend-agnostic indexed assignment (`arr[key] = values`), out-of-place on JAX (`.at[key].set`), in place everywhere else
- `xp_utils.jittable`: decorator wrapping a generic array-API kernel with jit-compiled execution paths — per-backend registered implementations (e.g. numba for NumPy, with a `NotImplemented` fallback protocol) and jit compilation of the generic code (`jax.jit`, `torch.compile`) for backends the kernel declares jit-capable. Which backends run jit-compiled paths is steered globally by the new `settings.xp.jit_backends`  (`PYRADPLAN_XP_JIT_BACKENDS`, default `"numpy,jax"`); failed compilations fall back to the generic code with a one-time warning
- Documentation: "Jit-compiled kernels" section under Dose calculation covering `xp_utils.jittable` and `settings.xp.jit_backends`, `[numba]` extra description updated to point to it, and a troubleshooting entry for the `torch.compile`/Triton warning; new `xp_utils` API entries (`scatter`, `jittable`, `JittableKernel`, `is_host_device`, `stream_wait_event`, `choose_device`, `is_on_gpu`, `openblas_has_gemm_race`, `warn_on_unreliable_openblas`) added to the API reference
- The ray tracer hot paths (plane alphas, alpha merge, index computation, radiological-depth segment selection) are extracted into jittable kernels in `raytracer._kernels`, with fused `numba` `prange` implementations for the NumPy backend in `raytracer._kernels_numba` (registered only when numba is installed, exact for index computation, boundary-tie-level differences for the float32 selection)
- `pyRadPlan.ai.modelhub` module: HuggingFace-based AI model handling. `load_model()` loads a model and its preprocessor from a local directory, an explicit `repo_id`, or a name — bare (resolved to `<hf_org>/<name>`) or a full `<org>/<repo>` id used as-is — with version dedup, offline support and logging. A pinned `revision` is reused from disk without touching the network; an unpinned request asks the Hub whether the local copy is current and falls back to it when the Hub is unreachable. Downloads are laid out as `<local_models_dir>/<org>/<repo>`, so a private fork never shares a directory with its upstream namesake. `list_local_models()` lists the models available on disk and in the HuggingFace cache (no network) as full `<org>/<repo>` ids, optionally filtered by `ModelTask` (`dose_calc`/`outcome`), read from `metadata.task` in a model's `model_config.json` and falling back to the repository-name prefix. Includes a `BasePreprocessor` contract, a `model_config.template.json` and a reference model folder under `test/data/ai_models/dummy_model`. Settings are the `modelhub_*` fields of the `ai` sub-configuration of `pyRadPlan.settings` (`settings.ai`), read from `PYRADPLAN_AI_MODELHUB_*` environment variables. `huggingface_hub`/`safetensors` are installed with pyRadPlan; only a `torch` build matching your platform must be installed separately.
- Security: loading a model resolved from the HuggingFace Hub executes the `model.py` and `preprocessor.py` it ships, so it requires an explicit opt-in — `trust_remote_code=True` or `PYRADPLAN_AI_MODELHUB_TRUST_REMOTE_CODE=1`; the setting defaults to `False`. A directory passed explicitly as `load_model(local_dir=...)` is exempt. Each model folder's code is imported under a package name unique to that folder, so several models can be loaded side by side and the classes they define stay picklable.
- `pyRadPlan.core.get_data_dir()` / `get_data_subdir()`: a single writable data root for pyRadPlan (default `~/.pyradplan`, relocatable via `PYRADPLAN_DATA_DIR`). Downloaded AI models default to `<data_dir>/ai_models`; the location is reserved for future downloaded datasets (patients, phantoms, machines).
- Global pydantic-settings configuration `pyRadPlan.settings` (`PyRadPlanSettings`), read from `PYRADPLAN_*` environment variables / a `.env` file, with sub-configurations under extended prefixes (currently `PYRADPLAN_XP_*`, `PYRADPLAN_AI_*`)
- GUI: the Settings menu offers quick links per sub-configuration ("XP (Backend)", "AI") opening a single-section editor, plus "Preferences" opening a tabbed editor for the full `PyRadPlanSettings` hierarchy (a General tab for top-level fields when present, one tab per sub-configuration); accepted edits update the runtime settings and the process environment
- `[profiling]` extra (`line_profiler`) for the line-profiling harnesses in `benchmark/`, plus a "Benchmarks and profiling" section in the installation guide describing how to run both
- `interpnd` accepts `bounds_error=True` to raise on query points outside the grid instead of silently clipping them; used by the photon SVD pencil-beam engine, where an out-of-grid query indicates a mis-sized convolution grid rather than intended extrapolation
- CI: `tests-backends` job exercising the optional array-API backends on their CPU builds
- Tests covering DLPack device parsing and detection (`test/core/xp_utils/helpers/test_device_parsing.py`)
- Regression test ensuring `trace_cubes` traverses the full cube at oblique beam angles on an anisotropic geometry (a cubic phantom cannot catch index-layout mix-ups)
- `PYRADPLAN_GUI_DISABLED` environment variable: reports the GUI as unavailable (`pyRadPlan.gui.GUI_AVAILABLE` is `False`) so scripts fall back to static plots, used when executing the examples for the documentation
- Documentation: the example scripts in `examples/` are rendered as notebooks in a new "Tutorials" section (myst-nb + jupytext). Notebooks are not executed during the docs build; outputs come from executed notebooks committed in `docs/tutorials/examples/`, refreshed locally with `python docs/execute_examples.py`
- Preferred array backends are now the `xp` sub-configuration of the settings (`settings.xp.prefer_gpu`, `settings.xp.preferred_cpu_array_backend`, `settings.xp.preferred_gpu_array_backend`; `None` auto-selects the best available GPU backend), configurable via `PYRADPLAN_XP_PREFER_GPU`, `PYRADPLAN_XP_PREFERRED_CPU_ARRAY_BACKEND` and `PYRADPLAN_XP_PREFERRED_GPU_ARRAY_BACKEND`
- GUI: File menu collecting all data I/O (load/import/export)
- GUI: resizable, collapsible main-window panels via splitters
- GUI: workflow staleness indicators that flag outdated dose influence / results
- GUI: objective count in the objectives widget header
- GUI: AI buttons to suggest VOI objectives and beam angles via a reusable AI task dialog
- GUI: when a result dose exists, the objectives AI button offers to adapt the current objectives using quality indicators computed from a selectable result dose
- `VOI.center_of_mass`, `VOI.principal_axes` and `VOI.shape_parameters` computed fields describing the structure's geometry (nominal scenario, world LPS coordinates)
- `ai.agents.generate_beam_angles` accepts an optional structure set; its per-VOI geometry (via new `cst_geometry_summary()`) is sent to the model, so beam directions can respect the patient anatomy (used by the GUI when a structure set is loaded)
- `ai.agents.generate_voi_objectives` accepts an optional `QICollection` (`qis=`) to adapt the existing objectives based on quality indicators from a previous optimization run instead of suggesting fresh ones
- GUI: persistent log console panel (bottom-left) fed by Python's logging system, with a level filter and colored warnings/errors — messages are visible even without a terminal
- GUI: "Log Panel" toggle in the View menu
- GUI: VOI list tooltips showing the structure's metadata (type, α_x, β_x, α/β, overlap priority)
- GUI: clicking a VOI name opens a popup to edit type, α_x, β_x and overlap priority (validated against the VOI model); toggling visibility remains on the checkbox
- GUI: VOI list can be grouped by overlap priority (one group per priority level) instead of by type via a new dropdown
- GUI: per-objective quantity selection in the objectives table (dropdown over the registered quantities)
- `ai.agents.available_models()` to discover usable models from configured API keys
- global variable GUI_AVAILABLE, checking for pyside6 and pyqtgraph
- pre-commit hook checking dependency license compliance via `licensecheck` (configured in `[tool.licensecheck]` in pyproject.toml); compatibility is derived from the project's own license instead of a hand-maintained allowlist
- VOI `objectives` are now validated into `Objective` instances (from names or dicts) instead of being stored as raw values
- IO: New extensible import/export framework in `pyRadPlan.io` with a layered design: `base/` (`BaseImporter`, `BaseExporter`) and per-format backends `matlab/`, `dicom/`, `npz/`, `pickle/` and `sitk_based/` (NIfTI/NRRD/MetaImage)
- IO: Top-level I/O API: `load_data(path)` (loads everything found into a dict: ct, cst, dose, ...) and `save_data(ct=..., cst=..., dose=..., file_name=..., format=...)` with a smart default format (`.mat`) and per-object file naming when no `file_name` is given
- IO: Per-format low-level handlers (`MatlabHandler`, `DicomHandler`, `NpzHandler`) exposing `load_ct`/`load_cst`/`load_dose`/`load_patient`/`load_data` and `save`; the individual `*Importer`/`*Exporter` classes live in the backend submodules (e.g. `pyRadPlan.io.dicom`)
- IO: DICOM import for CT series, RTSTRUCT, SEG and RTDOSE (orientation-aware, SimpleITK-backed), and DICOM export for CT series, RTSTRUCT, SEG and RTDOSE. Structures export as RTSTRUCT by default; pass `DicomExporter(path, structure_format="seg")` to export as SEG instead
- IO: NumPy `.npz` backend (`NpzImporter`/`NpzExporter`/`NpzHandler`) for fast single-file import/export of ct, cst and dose (VOIs stored as linear indices; geometry/metadata as JSON)
- IO: SimpleITK-based backends under `pyRadPlan.io.sitk_based` — NIfTI (`NiftiHandler`, `.nii`/`.nii.gz`), NRRD (`NrrdHandler`, `.nrrd`) and MetaImage (`MetaImageHandler`, `.mha`/`.mhd`) — sharing common base classes. A patient maps to a folder (`ct`, `dose`, and a label-map `cst` + JSON sidecar; NRRD/MetaImage also embed 3D-Slicer/`pyradplan_*` metadata). A single image file is read as a CT.
- IO: Pickle backend (`PickleHandler`, `.pkl`/`.pickle`) for fast, full-fidelity single-file import/export of ct, cst, dose and arbitrary extras. (Unpickling executes code; load only trusted files.)
- IO: `load_binary_patient(ct_file, structure_paths, selections=...)` imports a *foreign* folder: a CT from an arbitrarily named image file (values taken as HU) plus one binary mask file per structure (mixed formats allowed); masks on a different grid are nearest-neighbor resampled onto the CT. VOI names come from file stems, types from a name heuristic; per-file `selections` can rename/re-type/ignore masks. Helpers `list_image_files`, `masks_to_cst`, `mask_file_to_voi`, `read_ct_image` in `pyRadPlan.io.sitk_based`
- IO: `DicomImporter` can enumerate its source (`list_ct_series()`, `list_structure_sets()`, `list_doses()`) and load selectively (`load_ct(series_uid=...)`, `load_cst(struct_file=...)`, `load_dose(dose_file=...)`)
- GUI: "Load Folder" now routes to an import dialog: DICOM folders open a series/structure/dose selection dialog; folders of image files open a binary import dialog with a CT file field and an editable structure review table (name + TARGET/OAR/EXTERNAL/IGNORED type per mask)
- GUI: loading a single bare image file (NIfTI/NRRD/MetaImage) asks what it represents: CT as a new patient (clears the workspace), CT replacing only the current one (mismatched grids clear the dependent structures/dose influence/results after a warning), structure(s) added to the structure set (binary mask or multi-label label map incl. sidecar/embedded metadata; name clashes get a numeric suffix), or a dose added to the result collection under a chosen name (resampled onto the CT grid if needed). The dialog preselects the likely option from the pixel data (`infer_image_kind`: unsigned integers -> structures, negative values -> CT in HU, non-negative floats -> dose)
- IO: `image_file_to_vois(ct, path)` reads a structure image file into VOIs — a single binary mask becomes one VOI, a multi-label image becomes one VOI per label (using a JSON sidecar or embedded `pyradplan_*` metadata for names/types when present)
- `ParticleFredMCEngine.execution_timeout` (seconds, default `None` = wait indefinitely): aborts a FRED run that exceeds the timeout, killing the whole FRED process tree (e.g. when the GPU is occupied by another process)
- `OptInfo` TypedDict for retrieving objective history, iteration count, and solver result info from `fluence_optimization` via the keyword-only `opt_info` argument
- Objective function history tracking in `NonLinearFluencePlanningProblem`
- Solver configuration from dictionary in `get_solver`: `{"name": "ipopt", "options": {...}}` with attribute merging for dict-typed options
- `display` and `max_iter` properties on `PlanningProblem`, propagated to the solver by `PlanningProblem._initialize` for every problem subclass. Both are unset by default: a solver configured through `prop_opt["solver"]` keeps its own `max_iter`/`display`, and only a value assigned at the top level takes precedence over it. The forwarded knobs are listed in the `solver_properties` class variable; one the solver does not define is logged as ignored instead of being attached to it, so a non-iterative solver (direct inversion, an end-to-end model) is not given a meaningless `max_iter`
- `OptimizerIpopt.output_mode` (`"auto"`, `"native"`, `"logging"`) controlling where IPOPT's output goes. IPOPT writes its iteration table from C straight to the process' standard output descriptor, which Jupyter does not display; `"logging"` captures that descriptor and re-emits every line through Python's `logging` (including the convergence summary and the `EXIT:` line, which the iteration callback does not expose), `"native"` leaves it in place, and the default `"auto"` picks native in a terminal and logging in a notebook. `display=False` still silences IPOPT either way
- `native_output_to_logger` context manager in `pyRadPlan.util` routing output written to an OS file descriptor through a logger, for extension libraries (and child processes) that bypass `sys.stdout`. It declines to capture when a handler of the receiving logger writes to that same descriptor, which would feed the logger's own records back into the pipe and never terminate (`logging.lastResort` counts, so capturing descriptor 2 with no logging configured is refused too). A second capture of a descriptor already being captured is refused as well, since restoring on exit would otherwise leave the descriptor pointing at a dead pipe
- Iteration logging with objective value for `OptimizerSciPy`
- `warnings_to_logger` context manager routing `warnings.warn` through `logging`, including the warning category. Ignore filters set by the user or the stdlib keep applying; only warnings that would otherwise be dropped by the once-per-location default are caught. Because `warnings.catch_warnings` is not thread-safe before Python 3.14, a hook that another thread's `catch_warnings` restores after the block has ended passes warnings on to the function it replaced instead of swallowing them
- `detect_jupyter()` helper in `pyRadPlan.util._jupyter`, used to resolve `OptimizerIpopt.output_mode="auto"`
- Example `examples/utils_optimization.py` for solver and optimization settings
- Importers report progress: `BaseImporter` mixes in `ProgressReporter`, so an import can be followed through `observe_reports` (or a console `tqdm` bar) like a dose calculation. The DICOM importer reports one nested, determinate level per step — scanning the folder's headers, reading the CT slices (driven by ITK's own per-slice progress), converting each RTSTRUCT ROI / SEG segment, and reading the dose cube — and logs what it found and what it is loading
- GUI: importing a DICOM folder shows these steps in the progress bar and status line, and logs them to the output panel, instead of an untitled busy bar. Enumerating the folder now also runs in the worker thread, so picking a large folder no longer freezes the window before the import dialog appears
- `pyRadPlan.util.openmp`: detection of clashing OpenMP runtimes in the running process. Several wheels vendor their own copy of the Intel/LLVM runtime, which calls `abort()` (`OMP: Error #15`) when a second copy initializes — killing the interpreter with no catchable exception, and only at the first parallel region rather than at import. `blocked_by_openmp()` reports such a clash for a given package, built on `loaded_runtimes()`, `duplicate_loaded_runtimes()`, `runtimes_shipped_by()` (which inspects a package on disk without importing it) and `duplicate_runtimes_allowed()`. The latter also honours `KMP_DUPLICATE_LIB_OK` set only in pyRadPlan's `.env` file, copying it into `os.environ` (as pydantic-settings' own `.env` handling never does) since that is where the native OpenMP runtime actually reads it from

### Changed

- Lint: the ruff/pylint complexity thresholds are relaxed for scientific code (`max-args` 5 -> 10, `max-returns` 6 -> 12, `max-branches` 12 -> 20, `max-statements` 50 -> 80), so the rules flag genuine outliers instead of ordinary numerical code, where physics kernels take many parameters and backend dispatchers branch on dtype/backend/modality. The `PLR0913` per-file ignores for `raytracer/_kernels*.py` are no longer needed and were removed
- GUI: Save Workspace now offers only pickle so that all pipeline objects, fluence weights, result quantities, and saved snapshot tags survive reloading. MATLAB and NPZ are no longer offered for complete-workspace saves because those paths dropped workspace data; dedicated object and image exports remain available. Saving a workspace without a CT is rejected before opening the file dialog
- IPOPT is no longer registered as a solver when `ipyopt`'s vendored OpenMP runtime clashes with one already loaded in the process (e.g. PyTorch's), since starting a solve would abort the interpreter. `pyRadPlan.optimization.solvers.IPOPT_DISABLED_REASON` explains why, a warning is logged, and `PlanningProblem` falls back to the next available solver as it already did when `ipyopt` was not installed. Set `KMP_DUPLICATE_LIB_OK=TRUE` before starting Python to use IPOPT anyway (unsafe, per Intel's documentation); `OptimizerIpopt` also re-checks before each solve, so a package imported after the solver raises a `RuntimeError` instead of crashing the process
- Siddon ray tracing orders its per-axis plane-alpha streams with device-side event waits (`stream_wait_event`) instead of a host-blocking device synchronization, and the alpha-limit computation runs sequentially on the main stream (its arrays are too small for stream parallelism to pay off, and the streams required two further device synchronizations)
- Siddon ray tracing caches constant geometry arrays (voxel planes, resolution, cube dimensions) and the uploaded cube buffers per array backend/device/precision, instead of re-converting and re-uploading them on every trace call
- `trace_cubes` derives its BEV ray-matrix extent from the 8 cube corners (the maximum of an affine map over a box is attained at a corner) and evaluates the radiological-depth ray selection only on the valid segments through a single composed voxel-index-to-BEV affine map in working precision — previously every voxel coordinate was rotated per call in float64. Boundary-tie voxels of the selection may differ at the sub-micrometer level
- `trace_cubes` runs its radiological-depth segment selection and cube filling on the active compute backend and consumes the traced arrays directly on the device through a new private `_trace_rays_device` hook (overridden by the Siddon tracer to skip the host round trip and the conversion of the unused alphas/d12; the numpy output contract of the public `trace_rays` is unchanged). Only the finished depth cubes are transferred back, removing the host-bound numpy post-processing that dominated GPU runtimes. Cube filling now scatters into a flat device buffer via the new `xp_utils.scatter` helper; the out-of-range index recovery path is gone since the selection mask only ever marks bounds-validated indices
- The candidate ray matrix is computed with a loop-free interval-stabbing formulation (sort + searchsorted over per-row disc intervals) in Array API code, replacing both the per-ray Python loop and the optional numba kernel (`raytracer._numba_perf` is removed); results are identical, large ray sets reach the former numba speed, and GPU backends no longer launch per-ray kernels
- Siddon ray tracing gathers through a C-contiguous representation of the SimpleITK image while preserving its public Fortran-order voxel indices, avoiding the previous Fortran-order buffer rearrangement
- **Breaking:** the AI subpackages are nested under a common `pyRadPlan.ai` parent: `pyRadPlan.ai_agents` is now `pyRadPlan.ai.agents`, and `pyRadPlan.ai_models` is now `pyRadPlan.ai.modelhub`. No compatibility shims are provided; update imports to `from pyRadPlan.ai import agents` / `from pyRadPlan.ai.modelhub import load_model`. Importing `pyRadPlan.ai` pulls in neither optional dependency stack.
- All AI configuration is unified in a single `AiSettings` class, the `ai` sub-configuration of `pyRadPlan.settings` (`settings.ai`), with the two subsystems kept apart by the field-name prefix: the agents' `agents_model` / `agents_display_usage` (`PYRADPLAN_AI_AGENTS_MODEL`, `PYRADPLAN_AI_AGENTS_DISPLAY_USAGE`; the 0.4.1 names `PYRADPLAN_AI_MODEL` / `PYRADPLAN_AI_DISPLAY_USAGE` are still read as legacy aliases, the canonical name wins when both are set) and the model hub's `modelhub_*` fields (`PYRADPLAN_AI_MODELHUB_*`). The earlier `PYRADPLAN_AI_MODELS_*` and `PYRADPLAN_HUGGINGFACE_PATH` names are no longer read; one GUI settings section "AI" covers both subsystems.
- The AI agents now consult the runtime settings singleton (`settings.ai`) instead of re-reading the environment on every call, matching `settings.xp` and the model hub: set `PYRADPLAN_AI_*` variables before importing pyRadPlan (or in a `.env` file), or mutate `pyRadPlan.settings.ai` at runtime.
- `xp_utils.choose_device` now returns backend device objects (`torch.device`, `cupy.cuda.Device`, or `None` for NumPy/array-api-strict, which expose no device concept) instead of strings such as `"cpu"` or `"0"`. The returned objects round-trip back into `to_namespace(device=...)` and `from_numpy(device=...)`
- Optional compute backends are now declared as extras: `[torch]`, `[cupy]` and `[jax]`. For a specific CUDA build, prefer the vendor install commands documented in the installation guide
- Performance work is separated from the test suite: `[tool.pytest.ini_options]` sets `testpaths = ["test"]`, the line-profiling harness moved from `test/` to `benchmark/`, and benchmarks share a common `benchmark_*.py` prefix (profiling scripts use `profile_*.py`)
- GUI: objectives table is now scoped to the VOI selected above it (dropped redundant VOI columns)
- launch_viewer calls to multiple examples with fallback to plot_slice
- grids now have a 4D representation (x,y,z,t)
- VOIs now connect to grids (3D or 4D)
- VOIs validate from more formats formats (given the context)
- GUI: shared worker-thread, adaptive spin box and number-list helpers consolidated in `pyRadPlan.gui.widgets._base`
- GUI: viewer caches derived CT/quantity/mask arrays, optimization plots redraw rate-limited, and spin boxes commit on focus-out instead of per keystroke (performance)
- GUI: colors picked in the VOI list are written back to `voi.visible_color`, so custom colors survive list rebuilds (e.g. grouping changes)
- `ai.agents.generate_voi_objectives` no longer mutates the passed structure set; it returns an updated copy
- `pyRadPlanGUI` console script now uses a dedicated `pyRadPlan.gui.main()` CLI entry point; `gui()` no longer reads `sys.argv`
- `ViewingWidget.set_data/set_vois/set_masks` are restored as deprecated shims (populate the `WorkspaceManager` instead)
- GUI: visualization controls moved from the lower-left corner to the center column below the slice viewer, using the vertical slack under the square CT view; the log panel takes their former place
- docs: `pip install "pyRadPlan[gui]"` is now the recommended install command (README and installation guide); the plain install is documented as the headless variant
- IO: Refactored the `pyRadPlan.io` package around the new framework. `load_patient`, `load_tg119` and `validate_matrad_patient` remain available; the legacy `MatlabFileHandler` and top-level `matfile` module were removed (low-level `.mat` read/write lives in `pyRadPlan.io.matlab`)
- examples: `proton_mc_topas.py` replaced by `mc_topas.py` with added result viewer
- examples: `utils_matrad.py` uses `pyRadPlan.io` (`MatlabHandler`, `save_data`) instead of `pymatreader` / `scipy.io.savemat`
- Solver warnings and fallback messages use `logging` instead of `warnings.warn`
- `get_solver` raises `ValueError` for unknown solver names instead of silently continuing
- Solver `display` flag controls IPOPT `print_level` and SciPy iteration output
- **Breaking:** solvers report their result as a dictionary that always carries a normalized `num_iter`, so the iteration count no longer depends on solver-specific key names. `OptimizerIpopt` returned ipyopt's bare integer status code, violating the `tuple[Array, dict]` contract of `SolverBase.solve` and leaving `opt_info["num_iter"]` unset and `opt_info["result_info"]` a plain `int` for the default solver; it now returns a dictionary with `status`, `objective` and `num_iter`. Code that unpacked the second return value of `OptimizerIpopt.solve()` as an integer status must read `result_info["status"]` instead
- A solver requested explicitly via `pln.prop_opt["solver"]` that is not registered now raises `ValueError` instead of silently falling back to another solver, which would discard its configuration and change the optimization result. Only the default (`"ipopt"`) still falls back, with a warning naming the missing backend and the fallback's option names

### Deprecated

- `xp_utils.PREFER_GPU`, `xp_utils.PREFERRED_CPU_ARRAY_BACKEND` and `xp_utils.PREFERRED_GPU_ARRAY_BACKEND`: reads and writes still work but emit a `DeprecationWarning`; use `pyRadPlan.settings.xp` instead

### Fixed

- Photon SVD pencil-beam dose calculation crashed on the PyTorch backend (`test_photons_field_based`): the per-beamlet field masks were stored as the negatively strided view returned by `np.rot90`, and PyTorch accepts neither `torch.from_numpy` nor a DLPack import of such an array -- on Windows the DLPack path aborts the process rather than raising. The masks are now materialized once when the beam is set up, and `xp_utils.to_namespace`/`from_numpy` copy any negatively strided NumPy array before handing it to PyTorch
- Converting a PyTorch sparse tensor to a CuPy sparse matrix (`to_namespace(cp, ...)`) failed for every layout and source device: the GPU path passed a `copy=` keyword that `cupy.from_dlpack` does not accept, and the CPU path handed the cupyx constructors NumPy arrays, which they reject ("data, indices, and indptr should be 1-D"). The GPU path now hands the tensors over via DLPack unchanged and the CPU path uploads them with `cp.asarray`; covered by `test_torch_sparse_to_cupy_preserves_format` for COO/CSR/CSC from both a CPU and a CUDA source
- GUI: loading a new patient CT previously retained any pipeline objects absent from the import, leaving old structures, plans, or dose paired with the new patient. Imports containing a CT now replace the patient in one workspace update and explicitly restore or clear snapshot tags; imports without a CT still update the current patient
- Image import: label maps on a different grid previously had their physical geometry overwritten with the CT metadata. They are now resampled with nearest-neighbor interpolation and zero background, with warnings when resampling is needed and when a label becomes empty on the CT grid
- GUI: applying plan edits previously rebuilt the plan from only the visible fields, discarding solver settings and other unedited properties. Apply now preserves optimization settings, prescription, and unedited steering and sequencing parameters; steering and sequencing settings reset when the radiation modality changes
- GUI: "Recalculate Dose" always failed with an `AttributeError` and never produced a dose. It called `compute_result_ct_grid(weights)` on the return value of `calc_dose_forward`, which is a result dictionary on the CT grid rather than a `Dij`; had the call succeeded it would have applied the weights a second time, since the engine already folds them into the beamlets before calculating. The result dictionary is now used directly, and `calc_dose_forward` annotates and documents `dict` as its return type instead of `Dij`
- matRad: structure-set validation now normalizes NumPy object cell arrays before detecting the input format, restoring support for the array representation alongside equivalent Python lists
- AI: model discovery previously prepended the configured default whenever any provider had an API key, even if that default belonged to a provider without credentials. Defaults from recognized providers are now suggested only when their own provider's key is present
- `DVH.compute` rejected a float32 quantity with a pydantic `ValidationError` on `bin_edges`. `np.histogram` takes the bin dtype from the quantity, so the float32 cube the DICOM importer produces yielded float32 edges against a model field declared as float64; the histogram output is now cast explicitly. Widening float32 is exact, so no bin edge moves
- `DVH.get_dy` returned the same value (the last bin edge) for every volume percentage, so D2, D50 and D95 were all identical and above the maximum dose in the structure. It interpolated a fraction (`y / 100`) against a cumulative volume held in percent, and did so with `np.interp`, which requires an increasing x array while the cumulative DVH decreases. Dy is now the largest quantity value still covering at least y percent of the volume, matching the "at least" reading documented on `DVH.cumulative` and agreeing with the independent percentile that `QICollection`'s `DX` computes. It is deliberately not interpolated across the cumulative curve, because a uniformly irradiated region forms a plateau there and interpolation reports the dose at the wrong end of it. `get_dy` now also accepts an array of volume percentages. `QICollection` was never affected, as it computes `DX` from the voxels directly
- DICOM: an imported RTDOSE is now resampled onto the CT grid. RTDOSE is stored on its own grid (for a CIRS phantom export, 124x145x158 at 2 mm against a 512x512x297 CT at ~1 mm), and the cube was handed on unchanged. Since the viewer overlays the dose slice with the same index as the CT slice, the dose was drawn at the wrong scale in a corner of the image, and scrolling past the dose cube's extent raised an `IndexError` that left the viewer stuck. Dose outside the RTDOSE cube is zero rather than extrapolated, so no dose is invented where none was computed; a dose already on the CT grid (as in a matRad export) is passed through untouched. `DicomImporter.load_dose` takes an optional `ct` for the target grid, defaulting to the CT the importer loaded most recently
- DICOM RTSTRUCT import is roughly 20x faster (a 512x512x297 CT with four structures went from ~50 s to ~2 s): each contour was rasterized by testing *every* voxel of the slice against it (262144 point-in-polygon tests per contour on a 512x512 grid, 92% of import time). Contours are now filled by scanline, evaluating one intersection per edge per voxel row instead of testing every voxel against every edge, and only within the contour's bounding box; the world-to-voxel interpolators are also built once per structure set rather than twice per contour. The resulting masks are unchanged, voxel for voxel, on both reference datasets. `matplotlib` is no longer used for structure import
- `DoseWeightedLET` & `LETxDose` quantities: fix inverted physical unit fractions (`keV/µm` instead of `µm/keV`), properly compute `DoseWeightedLET` as quotient of `let_dose` and `physical_dose`, and implement quotient rule chain derivative.
- Radiological depth cubes could differ between identical runs at scattered boundary voxels: NumPy's bundled threaded OpenBLAS (scipy-openblas 0.3.27, observed on Zen) returns wrong, run-to-run varying elements for the tall-skinny `(N, 3) @ (3, 3)` matmuls used to rotate coordinates; when such an OpenBLAS (< 0.3.28) is detected, `trace_cubes` falls back to applying these affine transforms elementwise (BLAS keeps handling them otherwise)
- `xp_utils.elapsed_time` returned negated durations for torch CUDA events (event arguments were passed in reversed order)
- `Beam` derives unset `source_point_bev` / `source_point` from `sad` and the beam angles (matching the stf generators) instead of static defaults that were mutually inconsistent with `sad`; explicitly provided values are kept unchanged
- `RayTracerSiddon.trace_ray` rejected every input under the torch backend: `Tensor.size` is a method, so the shape guard compared a bound method and was always true (now uses `array_api_compat.size`)
- Siddon ray tracing preserves stored plane coordinates during alpha generation so boundary-plane intersections deduplicate exactly and copies read-only SimpleITK views before backend conversion
- Siddon ray tracing now runs with JAX namespaces that do not expose the previously hard-coded Array API specification version, and its voxel-index calculation no longer uses in-place updates
- `xp_utils.to_namespace` without an explicit `device` moved arrays to the GPU whenever the target backend had one, ignoring `settings.xp.prefer_gpu`; it now keeps the source array's device when the target namespace supports it and otherwise uses the namespace default, which honors the setting
- `xp_utils.choose_device` raised `RuntimeError` on CPU-only JAX installs when a GPU was preferred (`jax.devices("gpu")` raises instead of returning an empty list)
- Ray tracer: voxel indices past the end of the coordinate array are now treated as invalid instead of raising during radiological depth lookup
- `xp_utils.choose_device` raised `RuntimeError` instead of falling back to the CPU when a GPU was preferred (the default) but unavailable, breaking dose engines and the Siddon ray tracer on CPU-only PyTorch, CuPy and JAX installs
- `interp1d` rejected 1-D `y` with an `IndexError` on backends without a native `xp.interp` (array-api-strict, PyTorch), and mis-broadcast the out-of-bounds `left`/`right` values for 2-D `y`. The `left=None`/`right=None` defaults are again rank-agnostic and match `numpy.interp`; N-D query points are supported
- `_fft2`/`_ifft2` handed non-NumPy arrays to `scipy.fft`; the generic path now uses the array API `fft` extension
- Photon SVD pencil-beam engine: a NumPy scalar leaked into backend array expressions, and `np.exp`/`np.real` on backend arrays silently returned to NumPy; the primary-fluence grid also lost its explicit `float32` dtype
- Sparse conversion helpers: a CuPy index array was passed to `torch.sparse_coo_tensor` instead of the converted tensor, `_is_torch_sparse_tensor` raised `AttributeError` when PyTorch was absent, and a CuPy-to-CuPy conversion ignored the requested device index
- `xp_utils.synchronize` swallowed stream synchronization errors via a `return` inside `finally`
- `xp_utils.choose_device` raised `ValueError: CuPy does not support CPU` for the CuPy namespace when `prefer_gpu` was disabled; CuPy is GPU-only, so the namespace already implies a CUDA device
- Pencil-beam `calc_geo_dists` mixed the globally configured device into array constructors whose namespace came from the input data, so a device from one backend could reach another backend's `asarray`. The device is now taken from the input arrays
- Photon SVD pencil-beam engine: the per-ray custom fluence path (used by field-based dose calculation) was hard-wired to NumPy and `scipy.fft`, so it failed on every other backend; it also multiplied beamlet masks in place, mutating the stored masks
- examples: `pencilbeam_photon.py` forced the JAX backend on import, so it failed on any install without the optional `[jax]` extra
- Device detection no longer misclassifies devices: any device object whose `repr` merely contained "cpu" was treated as CPU (array-api-strict devices are now matched by type), an array whose device could not be determined was silently reported as CPU (it now warns), and JAX's global device id was used to index the per-platform device list, selecting the wrong GPU or raising `IndexError` on hosts with more than one platform
- `OptimizerSciPy.display` was declared but never assigned, so `prop_opt["solver"]` / `get_solver({"name": "scipy", "display": ...})` warned "property not found" and dropped it; it is now a real attribute that logs the objective value per iteration. SciPy's own `disp` option is not used, as it is deprecated (removal in SciPy 1.18) and already silent for L-BFGS-B
- `ai_agents`: importing the module no longer floods stderr with `BeartypeClawDecorWarning`s (pydantic-ai pulls in `key_value.aio`, whose beartype import hook trips over numpydantic's vendored nptyping); the package's `PY_KEY_VALUE_DISABLE_BEARTYPE` opt-out is now set before the import
- IO: `load_data` on a DICOM folder picked an arbitrary RTDOSE file (often a per-beam or LET cube); it now selects the plan-level physical dose via `DoseSummationType`/descriptor filtering
- IO: exporting a ct *and* a dose to a single-file SimpleITK target silently dropped the dose; it now raises (a single image file holds one image — use a directory for both)
- IO: `DicomHandler` ignored its `structure_format` argument (SEG export via the handler)
- IO: exported RTSTRUCT files now reference the CT series/slices (`RTReferencedStudy` → `RTReferencedSeries` → `ContourImageSequence`), so third-party viewers associate the structures with the CT instead of relying on the frame-of-reference UID alone
- IO: exported DICOM SEG files are now conformant `BINARY` segmentations (1-bit packed frames instead of 8-bit pixels)
- GUI: exporting a result quantity stored as a raw matRad array wrote it mis-oriented ((y,x,z) was not transposed to (z,y,x)); saving a single quantity now also honors the chosen image format instead of falling back to `.mat` for extension-less file names
- GUI: DKFZ logo pinned to the top-left of the banner in wide windows
- global variable GUI_AVAILABLE, checking for pyside6 and pyqtgraph
- GUI: "Save / Keep Result" silently skipped every snake_case quantity (e.g. `physical_dose`), so snapshots lost the dose
- GUI: re-optimizing no longer overwrites the fresh per-beam dose with the previous run's (`physical_dose_beam` matched the snapshot carry-forward prefix)
- GUI: closing the main window during a computation aborted the whole process (running QThread destroyed); now asks and stops the worker
- GUI: a failed AI objectives request wiped all existing objectives on the live structure set
- GUI: closing the AI task dialog while a request was running froze the GUI until the request finished
- GUI: the workflow "Import Dose" button was only enabled once a result existed; it now only requires a CT (like the File menu)
- GUI: plan widget crashed its workspace sync (silently) when `pln.prop_dose_calc["dose_grid"]` held a `Grid` instance or `None`
- GUI: the viewer kept the previous patient's VOIs/masks/images when the workspace was cleared or lost its structure set
- GUI: widget refresh failures are now shown in the main-window status bar instead of only being logged
- GUI: config forms show a generic JSON editor for unsupported field types instead of hiding them
- GUI: the plan widget's iso-center field stayed at "0 0 0" in "Auto." mode; it now previews the automatic isocenter (target center of mass), matching the viewer
- GUI: the optimization status window could open so far down that the Pause/Stop buttons were off-screen; it now opens centered over the main window, clamped to the screen
- GUI: loading patient data left the workspace without a plan while the plan widget looked applied; the form defaults are now auto-applied as the initial plan on data load (falling back to the "modified" highlight if they don't validate)
- Ipopt intermediate-callback guard admitted arities it then indexed past (`>= 3` vs. index 9)
- VHEE now has target points for matRad export
- Cleaned up in-repo deprecation warnings for forward compatibility (Pydantic V3, NumPy, Python)
- examples: crashing plot block in `pencilbeam_carbon.py` and broken `.mat` unpacking in `utils_matrad.py`, deprecated `plot_slice(ct=...)` calls, missing jupytext cell markers in `pencilbeam_vhee.py`, plus stale docstrings, engine names and file references
- `OptimizerIpopt` assembled each solve's options by mutating its stored `options` dictionary: `display=False` set `print_level` to 0 permanently, so re-enabling `display` left IPOPT silent and a user-chosen `print_level` was lost after one silenced solve; and `max_iter`/`max_cpu_time`/`acceptable_tol` given inside `options` were silently overwritten by the solver attributes. Options are now assembled per solve on a copy; the three attribute-backed keys are no longer seeded into `options`, and a value placed there for one of them is logged as ignored
- `KeyboardListener.finalize` incorrectly reporting "aborted by user" when convergence set the stop event
- IPOPT `max_iter` not being forwarded from `PlanningProblem`
- `OptimizerSciPy.abs_obj_tol` had no effect: SciPy fills the tolerance option its method understands from `minimize(tol=...)` with `setdefault`, so the `ftol`/`gtol` this solver seeded into `options` silently discarded it and every tolerance produced an identical run. Those two are no longer seeded, and `abs_obj_tol` defaults to `1e-5` for this solver — the tolerance it effectively ran with before — so making the knob work does not change existing results. A tolerance set explicitly in `options` still takes precedence for that tolerance, as it does in SciPy itself (a single objective tolerance cannot express independently tuned `ftol`/`gtol`/`xtol`); configuring both is reported so the one that loses is not silent
- `OptimizerSciPy.max_iter` had no effect with `method="TNC"`: SciPy's TNC takes its iteration cap as `maxfun` and reports `maxiter` as an unknown option, so the run was never capped. The option name is now chosen per method
- `OptimizerSciPy` assembled each solve's options by mutating its stored `options` dictionary, so a `maxiter` set through `prop_opt["solver"]` was overwritten by `max_iter` and lost from the dictionary. As for IPOPT, options are now assembled per solve on a copy and an iteration cap placed in `options` is logged as ignored
- `fluence_optimization` never cleared the optional keys of a caller-supplied `opt_info`, so reusing one across solves reported `obj_history` / `num_iter` from an earlier run when the current one did not fill them (including when it raised). The keys are dropped before the solve
- `opt_info["obj_history"]` was reported as an empty list — indistinguishable from a solve that never evaluated the objective — for a planning problem that does not record one. Problems declare this via the `records_obj_history` class variable, and the key is left unset (as `num_iter` already was) with a warning naming the problem
- `PlanningProblem.solve` appended to an existing `obj_history` instead of starting a new one, so a second solve on the same problem returned both runs concatenated. The list is now cleared in place at the start of each solve
- `native_output_to_logger` left the captured descriptor pointing at a pipe with no reader, and leaked that pipe plus the saved descriptor, when setting up the capture failed part-way (e.g. the draining thread could not start). The next write to the descriptor would then block once the pipe filled. The descriptor is restored and everything opened is closed before the failure propagates
- stf: Fixed target exit WET using entry-voxel density instead of exit-voxel density (could cause duplicate energy selection in the STF generator in edge cases); added a unique(Energies) safeguard per ray.

## [0.4.1] - 2026-06-16

### Added

- multiple corresponding units for given quantities in the GUI
- AI agents now log token usage and estimated cost (USD) after each run; toggle via `AiSettings.display_usage` (`PYRADPLAN_AI_DISPLAY_USAGE`)
- `get_objectives_union()` exposing all registered objectives as a discriminated union, used to give the AI agent the exact objective schema

### Fixed

- missing keys in init_beam not being skipped
- hotfix for deprecated numpy.matrix in to_namespace()

## [0.4.0] - 2026-05-17

### Added

- `pyRadPlan.ai_agents` module: LLM-powered treatment planning helpers built on `pydantic-ai`
- `generate_beam_angles(pln, treatment_site)` — queries an LLM to suggest gantry and couch angles for a given treatment site and radiation mode, and writes them into `pln.prop_stf`
- `generate_voi_objectives(pln, cst, treatment_site)` — queries an LLM to propose optimization objectives for each VOI in a `StructureSet` and attaches validated objective instances directly to the VOIs
- `AiSettings` — pydantic-settings class for global configuration; reads the default model from the `PYRADPLAN_AI_MODEL` environment variable (default: `claude-sonnet-4-5`); any provider supported by pydantic-ai can be selected via the model string
- New example `examples/utils_ai_agents.py` demonstrating an end-to-end proton prostate plan with AI-generated beam angles and objectives
- AGENTS.md and CLAUDE.md for AI-assisted development
- GPU-accelerated dose calculation via Array API using CuPy and PyTorch backends (alongside NumPy/`array_api_strict`), including memory management, streaming, and per-beam cleanup
- `to_namespace()` helper to convert arrays (and scipy sparse matrices) between Array API namespaces, with explicit `device=` and `keep_sparse_compat` options
- `choose_device()` to select a sensible default device for a given namespace, with multi-GPU index support (`gpu:N` / `cuda:N`)
- DLPack-based device handling (`get_device_info`, `is_on_gpu`, `DLPACK_CPU`/`DLPACK_CUDA` constants) for seamless backend interop
- GPU lifecycle helpers: `free_gpu_memory()`, `create_stream()`, `get_current_stream()`, `synchronize()`, `record_event()`, `elapsed_time()`
- `from_numpy()` / `to_numpy()` helpers with device targeting
- Backend availability checks and a preferred-backend wishlist (`cupy_available`, `pytorch_gpu_available`, `jax_available`, `jax_gpu_available`, `numba_cuda_available`, `PREFERRED_GPU_ARRAY_BACKEND`)
- Native CUDA kernel implementation for geometric distance calculation: `_calc_geo_dists_cupy_kernel` (CuPy `ElementwiseKernel`), `_calc_geo_dists_cupy_raw_kernel` (CuPy `RawKernel`), and `_calc_geo_dists_torch_kernel`, replacing the previous Numba CUDA path
- Array API conform N-D interpolation `interpnd()` on rectilinear grids (generic 2D/3D fallback, with dedicated `RegularGridInterpolator` paths for NumPy/SciPy, JAX, and CuPy)
- Improved `interp1d`: fast paths using `xp.interp` for NumPy/JAX/CuPy, JAX `jit` and PyTorch `torch.compile` backends (with `torch.jit.script` fallback if Triton is not installed), support for lists/tuples/dicts of arrays with optional stacking
- Array API compatibility for beam initialization and ray geometry computation (`get_gantry_rotation_matrix`, `get_couch_rotation_matrix`)
- More efficient sparse matrix conversion using direct CSR/CSC construction, avoiding unnecessary deep copies
- Kernel-data caching and `ParticlePencilBeamKernel.to_namespace()` to move kernel arrays onto the active backend/device
- Device propagation through fluence optimization (`NonLinearFluencePlanningProblem`, `OptimizerIpopt`, scipy solver, `SolverBase.device`)
- New example `examples/utils_backends.py` demonstrating how to query backends and run dose calculation on different array backends
- Benchmarks `benchmark/benchmark_interp1d.py` and `benchmark/benchmark_interpnd.py` for interpolation across backends
- quantity resolver that checks for presence of quantities and instantiates the required ones
- biological RBE calculation from alpha and beta kernels
- biological based optimization
- alpha and beta parameters to dij with function `get_reference_lq_params` to get them for a given ct and cst
- quantity resolver that checks for presence of quantities and instantiates the required ones
- a TOPAS monte carlo interface. Implemented are protons and ions with basic physical and let based scoring. Material conversions are water and a pre defined schneider converter. The interface is structure into input files so that different beam models or scorers can be added easily. The interface also as template files that are used to create the simulation files. Which also give a nice overwiev on the structure of the simulation files.
- jinja2 as project dependency
- Documentation: extended user guide
- Documentation: extended installation instructions
- First implementation of an interactive result viewer widget (`gui` extra) for visualizing dose/quantity distributions slice-by-slice with scroll/zoom, VOI contour overlay, isoline rendering, and colormap selection
- DVH viewer and DVH comparison tools in the GUI analysis widget
- Quality indicator (QI) panel in the GUI analysis widget
- `visible` and `visible_color` fields on `VOI` for storing per-structure display properties
- `DEFAULT_VOI_COLORS` palette (per VOI type: TARGET, OAR, EXTERNAL, HELPER) exported from `pyRadPlan.cst`
- `StructureSet.set_colors()` method that auto-assigns colors from the predefined palette, skipping colors already in use, preserving any explicitly set `visible_color`
- `visible_color` field validator on `VOI` accepting named color strings, float 0–1 arrays, and int 0–255 tuples

### Changed

- Pencil beam dose calculation now applies the lateral cutoff mask before computation rather than after, and keeps Dij assembly on the CPU (size limited) while the rest of the calculation runs on GPU
- Per-beam dose/LET/effect computation in `Dij.compute_beam_dose()` now slices intensities by beam (faster matmul) instead of multiplying by a beam mask, and is fully Array API namespace aware
- Siddon raytracer now picks up the engine's device and allocates plane/coordinate arrays directly on that device
- SVD photon pencil beam engine refactored to use Array API arrays for ray-position aggregation and kernel weighting (still calls SciPy interpolators on host arrays)
- resampling in BLD now uses interpolation to return mask on the grid provided by the dose engine
- in SVDPB field_grid is now built before the resampling of the beamlet mask to guarantee matching grids
- `_draw_contours()` in `plot_slice` now uses `voi.visible_color` instead of a colormap cycle, so contour colors are consistent with the GUI viewer
- GUI optional dependency changed from `PyQt5` to `pyside6>=6.0.1` and `pyqtgraph>=0.12.0`
- Proton pencil-beam example updated to use the new dose viewer widget

### Fixed

- `resample_image` now falls back to linear interpolation when BSpline is requested but the image has fewer than 4 voxels in any dimension, preventing intermittent NaN values from the BSpline prefilter on small grids
- CuPy issue in LPS coordinate handling (gantry/couch rotation matrices now built via `xp.stack` with the correct device/dtype)
- SVD pencil beam engine updated to match changes in the base pencil beam engine
- Device handling and type checks in optimization solvers (IPOPT and SciPy) so the optimization runs on the same device as the quantities
- Preliminary workaround for CUDA / cuBLAS DLL conflicts when PyTorch and CuPy are imported in the same environment
- `free_gpu_memory()` now skips NumPy/`array_api_strict` namespaces silently
- `Beam.validate_nparray_dtype` handles non-list array inputs via `to_numpy()` so non-NumPy arrays validate correctly on import
- `to_namespace()` raises `TypeError` for scalar / list / tuple inputs instead of failing on the sparse-array check
- `StructureSet` now calls `set_colors()` during validation so every VOI always has a color assigned
- property .size raising an error in dij.py when torch is used. Switching to array_api_compat.size()

## [0.3.5] - 2026-05-12

### Changed

- transmission mask in beam limiting devices now uses edge smoothing to account for finite grid size

### Fixed

- Bugfix in FRED MC engine, where temporary files were not deleted

## [0.3.4] - 2026-05-05

### Added

- dose engines now have private flags `_dij_guarantee_canonical` and `_dij_guarantee_nonzero` to guarantee sparse dij structure before finalization
- Issue and Pull/Merge Request templates
- default pre-commit hooks for line endings, case conflicts, merge conflicts, etc. Also added codespell, CITATION.cff verifyer and toml check
- `plot_slice()` and `plot_multiple_slices()` now accept a generic `image_volume` (CT, dict, or `sitk.Image`) instead of only a `CT` via the `ct` argument
- `plot_slice()` gained `image_window` and `window_mode` (`"minmax"` or `"centerwidth"`) options for grayscale windowing, replacing the previous `ct_window`
- `overlay_unit` in `plot_slice()` now also accepts a `pint.Quantity`
- Jennifer Josephine Hardt added as author (CITATION.cff and pyproject.toml)
- Added an `extrapolate` option to `resample_image` to choose the extrapolator. Default is to use a nearest neighbor extrapolator, but individual values can beprovided as well.

### Changed

- New version of photons_Generic.mat basedata file can now be provided, allowing a "version" field alongside "meta" and "data" files within the machine struct. Version 2 requires correct kernel normalization (without implying a spacing in the convolution integral). photons_Generic.mat has been updated to version 2 with correct kernel normalization.
- Photon dose calculation now does not rely on hardcoded convolution resolution integral normalization of machine kernels. Assumes that old kernels use hardcoded factor of 4 for 0.5 mm resolution (1/0.5^2).
- Sparse structure now uses one shared index structure across dijs if possible
- `plot_slice()` internally refactored into modular helpers (input validation, axis resolution, image/contour/overlay drawing, scale bar, finalization) for readability and reuse
- Slice titles now follow the format `Slice ID = N at X mm` (or `Slice ID = N` when no image volume is provided)
- `plot_slice()`/`plot_multiple_slices()` parameter `ct` renamed to `image_volume` and `ct_window` renamed to `image_window`

### Deprecated

- `ct` and `ct_window` arguments to `plot_slice()`/`plot_multiple_slices()` still work as aliases for `image_volume` and `image_window` but emit a `DeprecationWarning`

### Fixed

- CI Release Workflow now tests correctly on release commits without an [Unreleased] section in the Changelog.
- CI Release Workflow now fetches tags correctly and supplies the correct release body from the tag message

## [0.3.3] - 2026-04-14

### Added

- Automatic Release workflow on GitHub reading CHANGELOG.md and tag message
- Benchmark Folder with initial Raytracer benchmark that can be run with pytest-benchmark

### Changed

- Changelog now follows thee Keep A Changelog conventions

### Fixed

- Fixed raytracer issue where certain geometrical configurations could lead to individual rays starting with invalid indices, inserting misplaced NaN's into the radiological depth cube.

## [0.3.2] - 2026-04-07

### Added

- Mimicking objective for dose-mimicking optimization (`SquaredMimicking`)
- Prototype for field-based dose calculation using Beam Limiting Device & FieldShape hierarchy
- CITATION.cff with authors and ORCIDs

### Fixed

- Raytracer candidate matrix now uses lateral cutoff by default (overridable)
- Fixed binary mask interpolation in VOI
- Fixed import of empty voxel index lists from matRad
- Fixed crash when optimization problem has no objectives
- Fixed export of `None` values and type check in `dij`/grids
- Fixed missing x-divergence of ray in FRED MC engine
- Fixed single-field STF generator to properly inherit from IMRT generator

## [0.3.1] - 2026-01-28

### Added

- Performant and Array API compatible candidate ray matrix setup alternative for cube raytracing
- Convenience plotting function to display multiple slices (`plot_distributions`)

### Changed

- `numba` is no longer a mandatory dependency

### Fixed

- Fix readthedocs YAML to correct Python version
- Small code quality fixes

## [0.3.0] - 2026-01-12

### Added

- Partial Array API compatibility with GPU support for CuPy and Torch (drops Python 3.9)
- FRED interface (Monte Carlo tool)
- VHEE planning with a generic (unfocused) beam and a focused beam
- `dij.compute_result_ct_grid()` now returns quantities per beam
- `create_body_segmentation()` method for the CST object
- Option to cancel solver at any iteration via keyboard input
- Comprehensive Sphinx documentation
- Various examples conforming to jupytext norm

### Changed

- Increased memory efficiency in dose calculation
- Tuned initial Scipy solver parameters
- Refactored cst, ct, machine, and stf test data
- Added Python version matrix to CI tests

### Fixed

- Fixed overlap priorities when similar levels exist
- Fixed `np.floating` deprecation
- Fixed pydantic >= 2.11 compatibility
- Fixed issues with single bixel calculations in raytracer
- Elevated minimum required version of numpydantic

## [0.2.8] - 2025-06-28

### Added

- `DVHCollection` and `DVH` for plan analysis
- Maps to associate bixel/beamlet indices with beams/rays in stf

### Changed

- Performance improvements for raytracer and dij filling

### Fixed

- Ray tracer recovery in case of numerical issues
- CT validates given x/y/z vectors correctly
- Fixed validation of VOIs with single voxels imported from matRad

## [0.2.7] - 2025-06-27

## [0.2.6] - 2025-06-26

## [0.2.5] - 2025-06-20

## [0.2.4] - 2025-05-22

## [0.2.3] - 2025-05-09

### Added

- Slice visualization function
- LET calculation for protons

### Changed

- Scenarios are now pydantic models
- Docstring and code quality improvements

### Fixed

- Performance fix for raytracer
- Fixed issues with ray validation
- Various validation fixes

## [0.2.2] - 2025-02-27

### Added

- matRad-compatible data structures with stable validation and serialization using pydantic
- Native reimplementation of matRad's pencil beam dose calculation for photons, protons & ions
- Generic machine data
- Native optimization framework using scipy or IPOPT (via ipyopt)

## [0.2.1] - 2025-02-20

## [0.2.0] - 2025-02-13

## [0.1.0] - 2025-02-05

## [0.0.2] - 2025-01-10

## [0.0.1] - 2025-01-10

[Unreleased]: https://github.com/e0404/pyRadPlan/compare/v0.10.2...HEAD
[0.10.2]: https://github.com/e0404/pyRadPlan/compare/v0.10.1...v0.10.2
[0.10.1]: https://github.com/e0404/pyRadPlan/compare/v0.10.0...v0.10.1
[0.10.0]: https://github.com/e0404/pyRadPlan/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/e0404/pyRadPlan/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/e0404/pyRadPlan/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/e0404/pyRadPlan/compare/v0.6.1...v0.7.0
[0.6.1]: https://github.com/e0404/pyRadPlan/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/e0404/pyRadPlan/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/e0404/pyRadPlan/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/e0404/pyRadPlan/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/e0404/pyRadPlan/compare/v0.3.5...v0.4.0
[0.3.5]: https://github.com/e0404/pyRadPlan/compare/v0.3.4...v0.3.5
[0.3.4]: https://github.com/e0404/pyRadPlan/compare/v0.3.3...v0.3.4
[0.3.3]: https://github.com/e0404/pyRadPlan/compare/v0.3.2...v0.3.3
[0.3.2]: https://github.com/e0404/pyRadPlan/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/e0404/pyRadPlan/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/e0404/pyRadPlan/compare/v0.2.8...v0.3.0
[0.2.8]: https://github.com/e0404/pyRadPlan/compare/v0.2.7...v0.2.8
[0.2.7]: https://github.com/e0404/pyRadPlan/compare/v0.2.6...v0.2.7
[0.2.6]: https://github.com/e0404/pyRadPlan/compare/v0.2.5...v0.2.6
[0.2.5]: https://github.com/e0404/pyRadPlan/compare/v0.2.4...v0.2.5
[0.2.4]: https://github.com/e0404/pyRadPlan/compare/v0.2.3...v0.2.4
[0.2.3]: https://github.com/e0404/pyRadPlan/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/e0404/pyRadPlan/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/e0404/pyRadPlan/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/e0404/pyRadPlan/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/e0404/pyRadPlan/compare/v0.0.2...v0.1.0
[0.0.2]: https://github.com/e0404/pyRadPlan/compare/v0.0.1...v0.0.2
[0.0.1]: https://github.com/e0404/pyRadPlan/releases/tag/v0.0.1
