% Reference values of the photon spectra and virtual source models of matRad, stored in
% reference.mat and compared by test/machines/test_matrad_beam_model_reference.py.
%
% Written with matRad dev f50bc745 (e0404/matRad#959, #960) in MATLAB R2025b; Octave 10.3 gives
% the same values to 3e-14.
%
% call: makeReference(matRadPath, legacyMachineFile, outputFile)
%   matRadPath:         matRad folder
%   legacyMachineFile:  photons_Generic.mat before #959 (SCD 500 mm, no spectra or source models)
%   outputFile:         file to write
function makeReference(matRadPath, legacyMachineFile, outputFile)
run(fullfile(matRadPath, 'matRad_rc.m'));
load(fullfile(matRadPath, 'matRad', 'basedata', 'photons_Generic.mat'));
edges = linspace(0.05, 6.5, 61);
ref = struct();
ref.energyEdges = edges;
% machine spectra
ids = {'total', 'primary', 'extraFocal', 'electronContamination'};
ref.angles = [0 2 5 10 14];
for i = 1:numel(ids)
    ref.spectra.(ids{i}) = queries(matRad_FluenceSpectrum.fromMachine(machine, ids{i}), edges, ref.angles);
end
s = matRad_FluenceSpectrum.fromMachine(machine, 'total');
b = s.getReferenceSpectrum(edges, @(r) 1 + 0.001 * r);
ref.weightedReference = b.fluence;
ref.filterThickness = s.filterThickness(ref.angles);
% Ali-Rogers presets and nominal energies
names = matRad_PhotonSpectrumAliRogers.presetNames();
ref.presetNames = names;
ref.presetEdges = linspace(0.05, 26, 61);
for i = 1:numel(names)
    s = matRad_PhotonSpectrumAliRogers.fromPreset(names{i});
    ref.presets.(names{i}) = queries(s, ref.presetEdges, [0 3 7]);
end
ref.nominalEnergies = [4 5 6 8.3 10 15 18 21 25];
for k = 1:2
    f = {'flat', 'fff'};
    for i = 1:numel(ref.nominalEnergies)
        s = matRad_PhotonSpectrumAliRogers.fromNominalEnergy(ref.nominalEnergies(i), k == 1);
        q = queries(s, ref.presetEdges, [0 3 7]);
        ref.nominal.(f{k})(i, :) = [q.meanEnergy q.referenceMeanEnergy];
    end
end
% Fippel, HVL softening, energy spread, histogram with softening, inversion
fip = struct('type', 'fippel', 'minEnergy', 0.25, 'maxEnergy', 6.5, 'l', 0.183, 'b', 1.3, 'offAxisSoftening', struct('type', 'hvl'));
s = matRad_FluenceSpectrum.create(fip);
ref.fippelStruct = struct(s);
ref.fippel = queries(s, edges, ref.angles);
ref.softeningFactor = s.softeningFactor(ref.angles);
par = machine.data.spectra.total;
par.energySpread = 3;
par.offAxisSoftening.material = 'tungsten';
par.offAxisSoftening.massThickness = -0.02 * par.offAxisSoftening.massThickness;
ref.spreadStruct = par;
ref.spread = queries(matRad_FluenceSpectrum.create(par), edges, ref.angles);
s = matRad_FluenceSpectrum.create(machine.data.spectra.total);
b = s.getBinnedSpectrum(0, edges);
h = struct('type', 'histogram', 'energyEdges', edges, 'fluence', b.fluence, 'offAxisSoftening', machine.data.spectra.total.offAxisSoftening);
ref.softHistogram = queries(matRad_FluenceSpectrum.create(h), edges, ref.angles);
h.represents = 'referenceAverage';
ref.inverted = queries(matRad_FluenceSpectrum.create(h), edges, ref.angles);
materials = {'water', 'aluminium', 'tungsten'};
ref.muEnergies = [0.02 0.05 0.0695 0.07 0.1 0.3 0.511 1 2 4 6 10 18 25];
for i = 1:3
    ref.mu.(materials{i}) = matRad_FluenceSpectrum.massAttenuation(materials{i}, ref.muEnergies);
end
% source models
ref.points = [0 0; 10 0; 47.5 -30; 50 0; 0 100; 100 120; 190 0; 260 10];
ref.distances = [460 800 1000 1100];
ref.depths = [0 15 100 250];
ref.tacke = sourceQueries(matRad_VirtualSourceModel.fromMachine(machine, 'tacke'), machine, ref);
ref.twoSource = sourceQueries(matRad_VirtualSourceModel.fromMachine(machine, 'twoSource'), machine, ref);
two = matRad_VirtualSourceModel.fromMachine(machine, 'twoSource');
tacke = matRad_VirtualSourceModel.fromMachine(machine, 'tacke');
ref.fieldSizes = [5 10 33 100 260 500];
ref.tacke.outputCorrection = tacke.getOutputCorrection(ref.fieldSizes);
ref.fields = [-50 50 -50 50; -10 10 -10 10; -5 30 -120 80; -200 200 -200 200];
for i = 1:size(ref.fields, 1)
    ap = matRad_VirtualSourceModel.rectangularFieldApertures(machine, ref.fields(i, 1:2), ref.fields(i, 3:4));
    for j = 1:numel(ref.distances)
        ref.twoSource.photonFluence(:, :, j, i) = two.getPhotonFluence(ref.points(:, 1), ref.points(:, 2), ref.distances(j), ap);
        for k = 1:2
            ref.twoSource.visibleMass(:, k, j, i) = two.getVisibleSourceMass(k, ref.points(:, 1), ref.points(:, 2), ref.distances(j), ap);
        end
    end
end
ref.intensityRadii = [0 1 20 99 272 340 350 400];
ref.twoSource.intensity = two.getSourceIntensity(1, ref.intensityRadii);
p = struct(two);
p.photonSources(1).intensity = struct('form', 'horn', 'coefficients', [0.05 -0.02 0.001], 'cutoffRadius', 280);
p.photonSources(1).fwhm = [1 2];
p.outputCorrection = struct('jawX', [20 100 400], 'jawY', [30 200], 'factor', [0.98 0.99; 1 1.01; 1.02 1.03]);
horn = matRad_VirtualSourceModel.create(p, machine);
ref.horn = sourceQueries(horn, machine, ref);
ref.horn.intensity = horn.getSourceIntensity(1, ref.intensityRadii);
ref.horn.jawX = [10 20 60 250 500];
ref.horn.jawY = [100 30 115 200 10];
ref.horn.outputCorrection = horn.getOutputCorrection(ref.horn.jawX, ref.horn.jawY);
% model inferred from the pencil beam data of the previous Generic machine
old = load(legacyMachineFile);
[m, msg] = matRad_VirtualSourceModel.fromMachine(old.machine, 'tacke');
ref.legacy = sourceQueries(m, old.machine, ref);
ref.legacy.focalSpotFWHM = m.focalSpotFWHM;
ref.legacy.message = msg;
% inferred with the head geometry of the new one
m2 = machine;
m2.data = rmfield(m2.data, 'sourceModels');
m2.meta.headGeometry.mlcEdgeBlurFWHM = [2 0];
m = matRad_VirtualSourceModel.fromMachine(m2, 'tacke');
ref.inferredSpotWithHeadGeometry = m.focalSpotFWHM;
save('-v7', outputFile, 'ref');
end

function q = queries(s, edges, angles)
for i = 1:numel(angles)
    b = s.getBinnedSpectrum(angles(i), edges);
    q.fluence(i, :) = b.fluence;
    q.meanEnergy(1, i) = s.meanEnergy(angles(i));
end
b = s.getReferenceSpectrum(edges);
q.referenceFluence = b.fluence;
q.referenceMeanEnergy = s.meanEnergy('reference');
b = s.getBinnedSpectrum(0);
q.nativeEdges = b.energyEdges;
q.nativeFluence = b.fluence;
end

function q = sourceQueries(m, machine, ref)
planes = matRad_VirtualSourceModel.beamletCollimatorPlanes(machine);
for j = 1:numel(ref.distances)
    q.fluence(:, j) = m.getFluence(ref.points(:, 1), ref.points(:, 2), ref.distances(j));
    q.edgePenumbra(j, :) = m.getEdgePenumbraFWHM(planes, ref.distances(j));
    q.beamletEdge(j, :) = m.getBeamletEdgeFWHM(machine, ref.distances(j));
end
q.profile = m.getFluenceProfile(1000, 5);
q.termaSoftening = m.getTermaSofteningFactor(ref.angles, ref.depths);
q.sourceFWHM = m.getSourceFWHM();
b = m.getBinnedSpectrum(5, ref.energyEdges);
q.spectrumAt5 = b.fluence;
end
