import { useEffect, useMemo, useRef, useState } from "react";
import type { ResultGroup, StructureInfo, Volume } from "../../api/protocol";
import type { GammaAnalysis } from "../../api/protocol/viewer";
import { formatPick } from "../../renderer/analysis";
import { DEFAULT_VIEW, PLANES, panBy, sliceLayout, zoomAt, type Plane, type ViewState } from "../../renderer/geometry";
import { DEFAULT_SETTINGS as RENDER_DEFAULTS, SliceRenderer } from "../../renderer/sliceRenderer";
import { keyLabel } from "../../results/resultGroups";
import { useApp } from "../../store/appStore";
import { hasMethod } from "../../store/revisions";
import { Colorbar } from "../Colorbar";
import { QuantitySelector } from "../QuantitySelector";
import { PLANE_LABEL } from "../SliceViewer";
import { niceTicks } from "../viewerModel";
import {
  ALL_REGION,
  DEFAULT_SETTINGS,
  DIFF_COLORMAP,
  GAMMA_COLORMAP,
  GAMMA_OPACITY,
  GAMMA_RANGE,
  busiestSlice,
  changedSettings,
  displayGamma,
  doseDifference,
  gammaColor,
  normDoseStep,
  referenceMaxLabel,
  regionCells,
  regionId,
  requestParams,
  sortRegions,
  statusLines,
  symmetricWindow,
  type GammaSettings,
} from "./gammaModel";
import { plotColors, rgba } from "./plotTheme";

const NONE_LABEL = "— None —";

async function request<T>(method: string, params: Record<string, unknown>): Promise<T> {
  const { backend, session } = useApp.getState();
  if (!backend || !session) throw new Error("Backend not connected");
  return (await backend.request(method as never, params as never, session)) as T;
}

function fullKeys(groups: readonly ResultGroup[]): string[] {
  return groups.flatMap((g) => g.components.filter((c) => c.kind === "full").map((c) => c.key));
}

function NumberField(props: {
  value: number;
  onChange: (v: number) => void;
  min: number;
  max: number;
  step: number;
  suffix?: string;
  prefix?: string;
  modified: boolean;
  disabled?: boolean;
  title: string;
  testId: string;
}) {
  // The text being typed: only values in range are passed on, the rest is clamped on blur
  // (as Qt's spin box), so clearing the field to type a new number does not clamp it.
  const [draft, setDraft] = useState<string | null>(null);
  const parse = (text: string) => (text.trim() === "" ? NaN : Number(text));
  return (
    <span className="row" style={{ gap: 4, alignItems: "center" }} title={props.title}>
      {props.prefix && <span>{props.prefix}</span>}
      <input
        type="number"
        className={props.modified ? "gamma-modified" : ""}
        style={{ width: 72 }}
        value={draft ?? props.value}
        min={props.min}
        max={props.max}
        step={props.step}
        disabled={props.disabled}
        data-testid={props.testId}
        onChange={(e) => {
          setDraft(e.target.value);
          const v = parse(e.target.value);
          if (Number.isFinite(v) && v >= props.min && v <= props.max) props.onChange(v);
        }}
        onBlur={() => {
          const v = parse(draft ?? "");
          if (Number.isFinite(v)) props.onChange(Math.min(props.max, Math.max(props.min, v)));
          setDraft(null);
        }}
      />
      {props.suffix && <span>{props.suffix}</span>}
    </span>
  );
}

/** Gamma histogram of one region: bars in the gamma colours, dashed line at γ = 1. */
function GammaHistogram(props: { edges: number[]; percent: number[] | null; title: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const { edges, percent, title } = props;

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const draw = () => {
      const dpr = window.devicePixelRatio || 1;
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      canvas.width = Math.max(1, Math.round(w * dpr));
      canvas.height = Math.max(1, Math.round(h * dpr));
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      const theme = plotColors();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = rgba(theme.figure);
      ctx.fillRect(0, 0, w, h);
      const left = 44;
      const right = w - 10;
      const top = 22;
      const bottom = h - 30;
      if (right <= left || bottom <= top) return;
      ctx.fillStyle = rgba(theme.axes);
      ctx.fillRect(left, top, right - left, bottom - top);
      ctx.font = "11px system-ui, sans-serif";
      ctx.fillStyle = rgba(theme.foreground);
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(title, (left + right) / 2, 4);

      const xMax = edges.length ? edges[edges.length - 1] : 2;
      const yMax = Math.max(1, ...(percent ?? [0])) * 1.05;
      const px = (x: number) => left + (x / xMax) * (right - left);
      const py = (y: number) => bottom - (y / yMax) * (bottom - top);

      ctx.strokeStyle = rgba(theme.grid);
      ctx.lineWidth = 1;
      ctx.textBaseline = "middle";
      ctx.textAlign = "right";
      for (const t of niceTicks(0, yMax, Math.max(3, Math.floor((bottom - top) / 35)))) {
        if (t > yMax) continue;
        ctx.beginPath();
        ctx.moveTo(left, Math.round(py(t)) + 0.5);
        ctx.lineTo(right, Math.round(py(t)) + 0.5);
        ctx.stroke();
        ctx.fillText(String(+t.toPrecision(3)), left - 4, py(t));
      }
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      for (const t of niceTicks(0, xMax, Math.max(3, Math.floor((right - left) / 50)))) {
        ctx.beginPath();
        ctx.moveTo(Math.round(px(t)) + 0.5, top);
        ctx.lineTo(Math.round(px(t)) + 0.5, bottom);
        ctx.stroke();
        ctx.fillText(String(+t.toPrecision(3)), px(t), bottom + 3);
      }
      ctx.fillText("γ", (left + right) / 2, bottom + 16);
      ctx.save();
      ctx.translate(10, (top + bottom) / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.textBaseline = "middle";
      ctx.fillText("Voxels [%]", 0, 0);
      ctx.restore();

      if (percent) {
        ctx.strokeStyle = "#555";
        for (let b = 0; b < percent.length; b++) {
          const x0 = px(edges[b]);
          const x1 = px(edges[b + 1]);
          const y = py(percent[b]);
          const [r, g, bl] = gammaColor((edges[b] + edges[b + 1]) / 2 / xMax);
          ctx.fillStyle = `rgb(${r}, ${g}, ${bl})`;
          ctx.fillRect(x0, y, x1 - x0, bottom - y);
          if (percent[b] > 0) ctx.strokeRect(x0 + 0.5, y + 0.5, x1 - x0, bottom - y);
        }
        ctx.strokeStyle = rgba(theme.foreground);
        ctx.lineWidth = 1.5;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.moveTo(px(1), top);
        ctx.lineTo(px(1), bottom);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.strokeStyle = rgba(theme.foreground);
      ctx.lineWidth = 1;
      ctx.strokeRect(left + 0.5, top + 0.5, right - left, bottom - top);
    };
    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(canvas);
    return () => ro.disconnect();
  }, [edges, percent, title]);

  return <canvas ref={ref} className="dvh-canvas" data-testid="gamma-histogram" />;
}

/** Qt `GammaWidget`: gamma index of two quantities over the CT, histogram and pass rates. */
export function GammaTab(props: { groups: ResultGroup[]; structures: readonly StructureInfo[]; initialQuantity: string | null; hidden: boolean }) {
  const { groups, structures } = props;
  const ct = useApp((s) => s.ct);
  const maskSet = useApp((s) => s.maskSet);
  const convention = useApp((s) => s.viewer.convention);
  const resultRevision = useApp((s) => s.state?.revisions?.workspace.result);
  const cstRevision = useApp((s) => s.state?.revisions?.workspace.cst ?? s.state?.structures.length ?? 0);

  const keys = useMemo(() => fullKeys(groups), [groups]);
  const [settings, setSettings] = useState<GammaSettings>(() => {
    const reference = props.initialQuantity && keys.includes(props.initialQuantity) ? props.initialQuantity : (keys[0] ?? null);
    return { ...DEFAULT_SETTINGS, reference, evaluated: keys.find((k) => k !== reference) ?? null };
  });
  const [computed, setComputed] = useState<GammaSettings | null>(null);
  const [result, setResult] = useState<GammaAnalysis | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [mode, setMode] = useState<"gamma" | "difference">("gamma");
  const [region, setRegion] = useState("all");
  const [shown, setShown] = useState<Set<number>>(() => new Set(structures.map((s) => s.index)));
  const [volumes, setVolumes] = useState<Record<string, Volume>>({});
  const [generation, setGeneration] = useState(0);
  const [plane, setPlane] = useState<Plane>("axial");
  const [slices, setSlices] = useState<Record<Plane, number | null>>({ axial: null, sagittal: null, coronal: null });
  const [view, setView] = useState<ViewState>(DEFAULT_VIEW);
  const [readout, setReadout] = useState<string[] | null>(null);
  const [glError, setGlError] = useState<string | null>(null);
  const centred = useRef(false);
  const epoch = useRef(0);
  const stamp = useRef<string | null>(null);
  const requested = useRef(new Set<string>());
  const customEdited = useRef(false);
  const knownStructures = useRef(new Set(structures.map((s) => s.index)));

  const glRef = useRef<HTMLCanvasElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const boxRef = useRef<HTMLDivElement>(null);
  const rendererRef = useRef<SliceRenderer | null>(null);

  const set = (patch: Partial<GammaSettings>) => setSettings((s) => ({ ...s, ...patch }));
  const changed = result ? changedSettings(settings, computed) : new Set<keyof GammaSettings>();
  const stale = changed.size > 0;
  const label = (key: string | null) => (key ? keyLabel(groups, key) : "");

  // Late responses must not touch the state of a closed tab.
  useEffect(
    () => () => {
      epoch.current++;
      requested.current.clear();
    },
    [],
  );

  // A new result or new structures in the workspace outdate the shown gamma map, its statistics
  // and the cached volumes.
  useEffect(() => {
    const next = `${resultRevision}|${cstRevision}`;
    const first = stamp.current === null;
    if (stamp.current === next) return;
    stamp.current = next;
    if (first) return;
    epoch.current++;
    requested.current.clear();
    setResult(null);
    setComputed(null);
    setVolumes({});
    setBusy(false);
    setGeneration(epoch.current);
    centred.current = false;
  }, [resultRevision, cstRevision]);

  const structureKey = structures.map((s) => s.index).join(",");
  useEffect(() => {
    const before = knownStructures.current;
    const now = new Set(structures.map((s) => s.index));
    knownStructures.current = now;
    setShown((prev) => {
      const next = new Set<number>();
      for (const i of now) if (prev.has(i) || !before.has(i)) next.add(i);
      return next.size === prev.size && [...next].every((i) => prev.has(i)) ? prev : next;
    });
  }, [structureKey]);

  // Keep the selection valid when quantities appear or vanish.
  useEffect(() => {
    setSettings((s) => {
      const reference = s.reference && keys.includes(s.reference) ? s.reference : (keys[0] ?? null);
      const evaluated = s.evaluated && keys.includes(s.evaluated) ? s.evaluated : (keys.find((k) => k !== reference) ?? null);
      return reference === s.reference && evaluated === s.evaluated ? s : { ...s, reference, evaluated };
    });
  }, [keys.join("|")]);

  // While a result is shown its computed pair is displayed; the volumes of that pair are kept next
  // to those of the selection (at most four cubes) and every other cube is dropped.
  const shownReference = result ? result.reference : settings.reference;
  const shownEvaluated = result ? result.evaluated : settings.evaluated;
  const wantedKey = JSON.stringify([...new Set([settings.reference, settings.evaluated, shownReference, shownEvaluated].filter(Boolean))]);

  useEffect(() => {
    const wanted = new Set<string>(JSON.parse(wantedKey));
    for (const key of requested.current) if (!wanted.has(key)) requested.current.delete(key);
    setVolumes((m) => (Object.keys(m).every((k) => wanted.has(k)) ? m : Object.fromEntries(Object.entries(m).filter(([k]) => wanted.has(k)))));
    const mine = epoch.current;
    for (const key of wanted) {
      if (requested.current.has(key)) continue;
      requested.current.add(key);
      // The gamma map and the difference are shown over the CT voxels, as the gamma analysis runs there.
      request<Volume>("view.volume", { name: key, grid: "ct" })
        .then((v) => {
          if (epoch.current !== mine || !requested.current.has(key)) return;
          setVolumes((m) => ({ ...m, [key]: v }));
        })
        .catch((err: unknown) => {
          if (epoch.current !== mine) return;
          requested.current.delete(key);
          setError(err instanceof Error ? err.message : String(err));
        });
    }
  }, [wantedKey, generation]);

  const refVolume = settings.reference ? volumes[settings.reference] : undefined;
  const peak = refVolume?.range[1] ?? null;
  const unit = refVolume?.unit ?? "";
  const shownRefVolume = shownReference ? volumes[shownReference] : undefined;
  const shownEvVolume = shownEvaluated ? volumes[shownEvaluated] : undefined;
  const shownUnit = shownRefVolume?.unit ?? "";

  // Renderer.
  useEffect(() => {
    if (!glRef.current || !overlayRef.current) return;
    try {
      const r = new SliceRenderer(glRef.current, overlayRef.current);
      rendererRef.current = r;
      const box = boxRef.current!;
      const ro = new ResizeObserver(() => r.resize(box.clientWidth, box.clientHeight));
      ro.observe(box);
      r.resize(box.clientWidth, box.clientHeight);
      return () => {
        ro.disconnect();
        r.dispose();
        rendererRef.current = null;
      };
    } catch (err) {
      setGlError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  useEffect(() => {
    const r = rendererRef.current;
    if (!r) return;
    r.setGeometry(ct ? ct.grid : null);
    r.setCT(ct ? ct.data.data : null);
  }, [ct]);

  useEffect(() => {
    rendererRef.current?.setMasks(maskSet ? maskSet.masks : []);
  }, [maskSet, ct]);

  const gammaDisplay = useMemo(() => (result ? displayGamma(result.gamma.data.data as Float32Array) : null), [result]);
  const difference = useMemo(
    () =>
      shownRefVolume && shownEvVolume && shownRefVolume.data.data.length === shownEvVolume.data.data.length
        ? doseDifference(shownRefVolume.data.data, shownEvVolume.data.data)
        : null,
    [shownRefVolume, shownEvVolume],
  );
  const differenceDisplay = useMemo(() => (difference ? displayGamma(difference) : null), [difference]);
  const overlay = mode === "gamma" ? gammaDisplay : differenceDisplay;
  const window: [number, number] = mode === "gamma" ? GAMMA_RANGE : difference ? symmetricWindow(difference) : [-1, 1];

  useEffect(() => {
    rendererRef.current?.setQuantity(overlay);
  }, [overlay, ct]);

  const layout = ct ? sliceLayout(ct.grid, plane, convention) : null;
  const slice = layout ? Math.min(layout.count - 1, Math.max(0, slices[plane] ?? Math.floor(layout.count / 2))) : 0;

  useEffect(() => {
    rendererRef.current?.update({
      ...RENDER_DEFAULTS,
      plane,
      slice,
      convention,
      quantityWindow: window,
      quantityColormap: mode === "gamma" ? GAMMA_COLORMAP : DIFF_COLORMAP,
      opacity: GAMMA_OPACITY,
      showQuantity: overlay !== null,
      showContours: true,
      visibleStructures: shown,
      showOrientation: true,
      view,
    });
  }, [plane, slice, convention, window[0], window[1], mode, overlay, shown, view]);

  // A hidden tab has no size; resize when it is shown.
  useEffect(() => {
    const box = boxRef.current;
    if (!props.hidden && box) rendererRef.current?.resize(box.clientWidth, box.clientHeight);
  }, [props.hidden]);

  const recenter = () => {
    if (!ct) return;
    const best = result ? busiestSlice(result.gamma.data.data, ct.grid, plane, convention) : null;
    const count = sliceLayout(ct.grid, plane, convention).count;
    setSlices((s) => ({ ...s, [plane]: best ?? Math.floor(count / 2) }));
    setView(DEFAULT_VIEW);
  };

  const compute = async () => {
    const params = requestParams(settings);
    if (!params) {
      setError("Select a reference and an evaluated quantity.");
      return;
    }
    setBusy(true);
    setError(null);
    const snapshot = { ...settings };
    const mine = epoch.current;
    try {
      const r = await request<GammaAnalysis>("analysis.gamma", params as unknown as Record<string, unknown>);
      if (epoch.current !== mine) return;
      setResult(r);
      setComputed(snapshot);
      if (!centred.current && ct) {
        centred.current = true;
        const next: Record<Plane, number | null> = { ...slices };
        for (const p of PLANES) next[p] = busiestSlice(r.gamma.data.data, ct.grid, p, convention) ?? next[p];
        setSlices(next);
      }
    } catch (err) {
      if (epoch.current === mine) setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (epoch.current === mine) setBusy(false);
    }
  };

  // Wheel: slices; Ctrl+wheel: zoom (non-passive listener to stop page scrolling).
  const wheelState = useRef({ layout, slice, plane, view });
  wheelState.current = { layout, slice, plane, view };
  useEffect(() => {
    const box = boxRef.current;
    if (!box) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const { layout: lay, slice: cur, plane: p, view: v } = wheelState.current;
      const r = rendererRef.current;
      if (!lay || !r) return;
      if (e.ctrlKey) {
        const rect = box.getBoundingClientRect();
        const [w, h] = r.size;
        setView(zoomAt(lay, w, h, v, Math.exp(-e.deltaY * 0.0015), e.clientX - rect.left, e.clientY - rect.top));
      } else {
        setSlices((s) => ({ ...s, [p]: Math.min(lay.count - 1, Math.max(0, cur + (e.deltaY > 0 ? -1 : 1))) }));
      }
    };
    box.addEventListener("wheel", onWheel, { passive: false });
    return () => box.removeEventListener("wheel", onWheel);
  }, []);

  const onPointerDown = (e: React.PointerEvent) => {
    const r = rendererRef.current;
    if (!r || !layout || e.button !== 0) return;
    const target = e.currentTarget;
    target.setPointerCapture(e.pointerId);
    let lastX = e.clientX;
    let lastY = e.clientY;
    const move = (ev: PointerEvent) => {
      const [w, h] = r.size;
      setView((v) => panBy(layout, w, h, v, ev.clientX - lastX, ev.clientY - lastY));
      lastX = ev.clientX;
      lastY = ev.clientY;
    };
    const up = (ev: PointerEvent) => {
      target.releasePointerCapture(ev.pointerId);
      target.removeEventListener("pointermove", move as EventListener);
      target.removeEventListener("pointerup", up as EventListener);
    };
    target.addEventListener("pointermove", move as EventListener);
    target.addEventListener("pointerup", up as EventListener);
  };

  const hover = (clientX: number, clientY: number) => {
    const r = rendererRef.current;
    const box = boxRef.current;
    if (!r || !ct || !box) return;
    const rect = box.getBoundingClientRect();
    const pick = r.pick(clientX - rect.left, clientY - rect.top);
    if (!pick) {
      setReadout(null);
      r.update({ cursor: null });
      return;
    }
    r.update({ cursor: pick.uv });
    const [nz, ny, nx] = ct.grid.shape;
    const li = (pick.index[2] * ny + pick.index[1]) * nx + pick.index[0];
    const at = (data: ArrayLike<number> | undefined) => {
      const v = data && li < nz * ny * nx ? data[li] : undefined;
      return v === undefined || Number.isNaN(v) ? null : v;
    };
    const lines = [
      ...(result ? [{ label: "γ", unit: "", value: at(result.gamma.data.data) }] : []),
      ...(difference ? [{ label: "Δ (eval − ref)", unit: shownUnit, value: at(difference) }] : []),
      ...(shownRefVolume ? [{ label: `${label(shownReference)} (ref)`, unit: shownRefVolume.unit, value: at(shownRefVolume.data.data) }] : []),
      ...(shownEvVolume ? [{ label: `${label(shownEvaluated)} (eval)`, unit: shownEvVolume.unit, value: at(shownEvVolume.data.data) }] : []),
    ];
    setReadout(formatPick(pick.index, pick.position, pick.ct, lines));
  };

  const regions = sortRegions<{ index: number | null; name: string; color: readonly number[] | null }>(
    result ? result.regions : [{ index: null, name: ALL_REGION, color: null }, ...structures.map((s) => ({ index: s.index, name: s.name, color: s.color }))],
  );
  const selected = result?.regions.find((r) => regionId(r.index) === region) ?? result?.regions[0];
  const histogramTitle = !result
    ? ""
    : !selected?.voxels
      ? `${selected?.name ?? ALL_REGION}: no evaluated voxels`
      : `${selected.name}: pass rate ${regionCells(selected)[0]} (last bin ≥ ${+result.histogram_edges[result.histogram_edges.length - 2].toFixed(2)})`;
  const colorbarLabel = mode === "gamma" ? "passed voxels < 1" : `Δ ${label(shownReference)} (eval − ref)${shownUnit ? ` [${shownUnit}]` : ""}`;
  const mod = (key: keyof GammaSettings) => changed.has(key);
  const available = hasMethod("analysis.gamma");

  return (
    <div className="analysis-body" style={props.hidden ? { display: "none" } : undefined} data-testid="gamma-tab">
      <div className="analysis-controls gamma-controls">
        <fieldset className="qt-group" style={{ flex: 2, minWidth: 260 }}>
          <legend>Distributions</legend>
          <div className="form-grid" style={{ gridTemplateColumns: "auto minmax(0, 1fr)" }}>
            <label>Reference:</label>
            <span className={mod("reference") ? "gamma-modified" : ""}>
              <QuantitySelector
                groups={groups}
                value={settings.reference}
                onChange={(k) => set({ reference: k })}
                testId="gamma-reference"
                title="Reference distribution; its voxels are evaluated"
              />
            </span>
            <label>Evaluated:</label>
            <span className={mod("evaluated") ? "gamma-modified" : ""}>
              <QuantitySelector
                groups={groups}
                value={settings.evaluated}
                onChange={(k) => set({ evaluated: k })}
                noneLabel={NONE_LABEL}
                testId="gamma-evaluated"
                title="Evaluated distribution, searched within the DTA around each reference voxel"
              />
            </span>
          </div>
        </fieldset>
        <fieldset className="qt-group" style={{ flex: 2, minWidth: 260 }}>
          <legend>Criteria</legend>
          <div className="form-grid" style={{ gridTemplateColumns: "auto minmax(0, 1fr)" }}>
            <label>DTA:</label>
            <NumberField value={settings.dta} onChange={(v) => set({ dta: v })} min={0.5} max={50} step={0.5} suffix="mm" modified={mod("dta")} title="Distance to agreement" testId="gamma-dta" />
            <label>Dose difference:</label>
            <NumberField value={settings.doseDiff} onChange={(v) => set({ doseDiff: v })} min={0.5} max={100} step={0.5} suffix="%" modified={mod("doseDiff")} title="Dose difference criterion" testId="gamma-dose-diff" />
            <label>Dose threshold:</label>
            <NumberField
              value={settings.threshold}
              onChange={(v) => set({ threshold: v })}
              min={0}
              max={100}
              step={0.5}
              suffix="%"
              modified={mod("threshold")}
              title="Only reference voxels above this percentage of the normalization dose are evaluated"
              testId="gamma-threshold"
            />
            <label>Normalization:</label>
            <select
              className={mod("normalization") ? "gamma-modified" : ""}
              value={settings.normalization}
              onChange={(e) => set({ normalization: e.target.value as GammaSettings["normalization"] })}
              title="Dose difference relative to the normalization dose (global) or to the reference dose in each voxel (local)"
              data-testid="gamma-normalization"
            >
              <option value="global">Global</option>
              <option value="local">Local</option>
            </select>
            <label>Relative to:</label>
            <span className="row" style={{ gap: 4 }} title={"Dose that the global dose difference and the threshold are relative to:\nthe maximum of the reference, or a dose you enter, e.g. the prescription."}>
              <select
                className={mod("normMode") ? "gamma-modified" : ""}
                value={settings.normMode}
                onChange={(e) => {
                  const normMode = e.target.value as GammaSettings["normMode"];
                  set(normMode === "custom" && !customEdited.current && peak ? { normMode, normDose: +peak.toFixed(3) } : { normMode });
                }}
                data-testid="gamma-norm-mode"
              >
                <option value="max">{referenceMaxLabel(peak, unit)}</option>
                <option value="custom">Custom dose</option>
              </select>
              <NumberField
                value={settings.normDose}
                onChange={(v) => {
                  customEdited.current = true;
                  set({ normDose: v });
                }}
                min={normDoseStep(peak)}
                max={1e6}
                step={normDoseStep(peak)}
                suffix={unit}
                modified={mod("normDose")}
                disabled={settings.normMode !== "custom"}
                title="Normalization dose"
                testId="gamma-norm-dose"
              />
            </span>
            <label>Search step:</label>
            <NumberField
              value={settings.interpFraction}
              onChange={(v) => set({ interpFraction: Math.round(v) })}
              min={1}
              max={50}
              step={1}
              prefix="DTA /"
              modified={mod("interpFraction")}
              title={
                "Largest step of the sub-voxel search around each voxel. Finer steps find the minimum more\n" +
                "exactly but take longer: DTA / 10 (pymedphys' and the desktop GUI's default) takes about\n" +
                "ten times as long as DTA / 3, which is why the browser starts with DTA / 3."
              }
              testId="gamma-interp"
            />
          </div>
        </fieldset>
        <fieldset className="qt-group" style={{ flex: 1, minWidth: 180 }}>
          <legend>Result</legend>
          <button
            className={`btn ${stale ? "primary" : ""}`}
            onClick={() => void compute()}
            disabled={busy || !available || !settings.reference || !settings.evaluated}
            title={available ? "Compute the gamma index of the selected distributions" : "The backend does not offer the gamma analysis"}
            data-testid="gamma-compute"
          >
            {busy ? "Computing…" : stale ? "Compute *" : "Compute"}
          </button>
          <div className="gamma-pass-rate" data-testid="gamma-pass-rate">
            {result ? regionCells(result.regions[0])[0] : "–"}
          </div>
          <div className="gamma-status" data-testid="gamma-status">
            {(busy ? ["Computing the gamma index…"] : statusLines(result, stale, error)).map((line) => (
              <div key={line}>{line}</div>
            ))}
          </div>
        </fieldset>
      </div>
      <div className="gamma-main">
        <div className="viewer gamma-viewer">
          <div className="viewer-controls">
            <label>Show:</label>
            <select value={mode} onChange={(e) => setMode(e.target.value as typeof mode)} data-testid="gamma-view">
              <option value="gamma">Gamma index</option>
              <option value="difference" title="Evaluated minus reference: red where the evaluated dose is higher, blue where it is lower">
                Dose difference
              </option>
            </select>
            <span style={{ flex: 1 }} />
            <button className="btn small" onClick={recenter} title="Reset zoom and pan, and go to the slice with the most evaluated voxels" data-testid="gamma-recenter">
              Recenter
            </button>
          </div>
          <div className="viewer-main">
            <div
              ref={boxRef}
              className="viewer-canvas"
              tabIndex={0}
              onPointerDown={onPointerDown}
              onPointerMove={(e) => hover(e.clientX, e.clientY)}
              onPointerLeave={() => {
                setReadout(null);
                rendererRef.current?.update({ cursor: null });
              }}
              onDoubleClick={() => setView(DEFAULT_VIEW)}
              data-testid="gamma-canvas"
            >
              <canvas ref={glRef} />
              <canvas ref={overlayRef} />
              {readout && <div className="viewer-info">{readout.join("\n")}</div>}
              {(!ct || glError) && <div className="viewer-empty">{glError ? `Viewer unavailable: ${glError}` : "No CT loaded"}</div>}
            </div>
            {overlay && <Colorbar colormap={mode === "gamma" ? GAMMA_COLORMAP : DIFF_COLORMAP} range={window} label={colorbarLabel} />}
          </div>
          <div className="viewer-controls">
            <select value={plane} onChange={(e) => setPlane(e.target.value as Plane)} data-testid="gamma-plane">
              {PLANES.map((p) => (
                <option key={p} value={p}>
                  {PLANE_LABEL[p]}
                </option>
              ))}
            </select>
            <input
              type="range"
              style={{ flex: 1 }}
              min={0}
              max={Math.max(0, (layout?.count ?? 1) - 1)}
              value={slice}
              disabled={!layout}
              onChange={(e) => setSlices((s) => ({ ...s, [plane]: Number(e.target.value) }))}
              data-testid="gamma-slice"
            />
            <span style={{ whiteSpace: "nowrap" }}>{layout ? `${slice} / ${layout.count - 1}` : "-"}</span>
          </div>
        </div>
        <div className="gamma-side">
          <div className="analysis-plot">
            <GammaHistogram edges={result?.histogram_edges ?? []} percent={selected && selected.voxels ? selected.histogram : null} title={histogramTitle} />
          </div>
          <div className="analysis-table">
            <div className="table-wrap">
              <table className="qt qi-table" data-testid="gamma-table">
                <thead>
                  <tr>
                    <th title="Select a row to show its histogram; check a structure to draw its contour">Region</th>
                    <th>Pass rate [%]</th>
                    <th>Mean γ</th>
                    <th>Max γ</th>
                    <th>Voxels</th>
                  </tr>
                </thead>
                <tbody>
                  {regions.map((r) => {
                    const id = regionId(r.index);
                    const cells = result ? regionCells(r as GammaAnalysis["regions"][number]) : ["–", "–", "–", "–"];
                    const isSelected = id === regionId(selected?.index ?? null) || (!result && id === region);
                    return (
                      <tr key={id} onClick={() => setRegion(id)} data-testid={`gamma-row-${r.name}`}>
                        <td className={isSelected ? "selected" : ""}>
                          {r.index !== null && (
                            <input
                              type="checkbox"
                              checked={shown.has(r.index)}
                              onClick={(e) => e.stopPropagation()}
                              onChange={(e) => {
                                const next = new Set(shown);
                                if (e.target.checked) next.add(r.index!);
                                else next.delete(r.index!);
                                setShown(next);
                              }}
                              title="Draw the contour"
                            />
                          )}
                          {r.color && <span className="swatch" style={{ background: `rgb(${r.color.join(",")})`, margin: "0 4px" }} />}
                          {r.name}
                        </td>
                        {cells.map((c, i) => (
                          <td key={i} className={`num ${isSelected ? "selected" : ""}`}>
                            {c}
                          </td>
                        ))}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
