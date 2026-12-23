/**
 * The dose grid options of the import and export dialogs (v1 amendment 39). The texts are those
 * of the Qt dialogs (`pyRadPlan.app._io.OWN_GRID_HINT` / `ADOPT_DOSE_GRID_HINT`,
 * `SaveResultDialog`), the Voxelplan rule that of `VoxelplanImportDialog._update_adopt`. The
 * session state has no grid per result, so the Save Result checkbox is always offered (Qt
 * disables it, with "All results are stored on the CT grid, so they are written there", when no
 * result is off the CT grid).
 */

export const OWN_GRID_LABEL = "Keep dose on its own grid";
export const OWN_GRID_HINT =
  "Keep the dose on the grid it was calculated on, which is smaller than the CT grid, instead " +
  "of resampling it onto the CT grid. A dose whose axes are rotated against the CT is " +
  "resampled onto the CT grid.";

export const ADOPT_GRID_LABEL = "Use the grid of the dose for the dose calculation";
export const ADOPT_GRID_HINT =
  "Make the dose grid of the plan that of the dose, so that a recalculation lands on the same " +
  "voxels and can be compared with it voxel by voxel. If the grid does not cover the " +
  "structures with objectives, only its voxel size is taken. Replaces the dose grid of the " +
  "plan and outdates its dose influence matrix.";

export const EXPORT_DOSE_GRID_LABEL = "Export doses on the dose grid";
export const EXPORT_DOSE_GRID_HINT =
  "Write the quantities on the grid they were calculated on, which is smaller than the CT grid. " +
  "Unticked, they are resampled onto the CT grid. A quantity stored on the CT grid is written " +
  "there either way.";

/** The grid options of a DICOM import: what the selection carries for the checkboxes. */
export function dicomGridOptions(input: { loadDose: boolean; ownGrid: boolean; adopt: boolean }) {
  const adoptEnabled = input.loadDose && input.ownGrid;
  return {
    ownGridEnabled: input.loadDose,
    adoptEnabled,
    own_grid: input.ownGrid,
    adopt_dose_grid: adoptEnabled && input.adopt,
  };
}

/**
 * The adopt checkbox of a Voxelplan import. It is offered with a dose on its own grid and without
 * the matrix of a `.dij` (which lies on the CT grid), and ticked at first while a plan is imported
 * with a dose, until `choice` (what the user clicked, `null` before) decides.
 */
export function voxelplanAdopt(input: { withDose: boolean; ownGrid: boolean; dij: boolean; plan: boolean; choice: boolean | null }) {
  const enabled = input.withDose && input.ownGrid && !input.dij;
  const checked = input.choice ?? (enabled && input.plan);
  return { enabled, checked, adopt_dose_grid: enabled && checked };
}
