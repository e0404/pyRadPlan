import { showDialog } from "../../store/dialogStore";
import { ModalDialog } from "../forms/ModalDialog";
import { ABOUT } from "./notice";

/** Qt `QuickstartDialog`: the first workflow in a few steps (texts from `about.json`). */
export function QuickstartDialog(props: { onClose: () => void; isTop?: () => boolean }) {
  return (
    <ModalDialog
      title="Quickstart"
      testId="quickstart-dialog"
      width={600}
      className="quickstart-dialog"
      onClose={props.onClose}
      isTop={props.isTop}
      buttons={
        <button className="btn primary" onClick={props.onClose} autoFocus data-testid="quickstart-close">
          Close
        </button>
      }
    >
      <p>{ABOUT.quickstart_intro}</p>
      <p className="quickstart-note" data-testid="quickstart-web-note">
        <b>Web version:</b> DICOM import and other folder-based formats are not available here yet. Only native
        formats (e.g. MATLAB <code>.mat</code> files and the bundled example phantoms) can be loaded.
      </p>
      <ol>
        {ABOUT.quickstart_steps.map((step) => (
          <li key={step}>{step}</li>
        ))}
      </ol>
    </ModalDialog>
  );
}

export function openQuickstartDialog(): Promise<void> {
  return showDialog<void>(({ close, isTop }) => <QuickstartDialog onClose={() => close()} isTop={isTop} />);
}
