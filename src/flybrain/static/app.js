const $ = (id) => document.getElementById(id);
function setText(id, text) { if ($(id).textContent !== text) $(id).textContent = text; }
const ACTIVE_JOB_STATES = new Set(["queued", "submitting", "starting", "running", "downloading", "validating"]);
const state = {
  runId: null,
  socket: null,
  capabilities: null,
  latest: null,
  spikes: [],
  spikeClasses: new Map(),
  paused: false,
  neuropilLayout: [],
  scheduledEvents: [],
  offlineJobId: null,
  offlinePollTimer: null,
  replay: {
    jobId: null,
    frames: [],
    cursor: 0,
    nextCursor: 0,
    totalFrames: 0,
    pageIndex: 0,
    playing: false,
    timer: null,
    requestVersion: 0,
  },
};

function toast(message, error = false) {
  const node = $("toast");
  node.textContent = message;
  node.className = `show${error ? " error" : ""}`;
  clearTimeout(node.timer);
  node.timer = setTimeout(() => { node.className = ""; }, 3600);
}

async function request(url, options = {}) {
  const response = await fetch(url, {headers: {"Content-Type": "application/json"}, ...options});
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload.detail || `Request failed (${response.status})`);
  return payload;
}

function setRunState(value) {
  arena3d.sourceState = value;
  const chip = $("stateChip");
  chip.className = `chip ${value}`;
  chip.querySelector("b").textContent = value[0].toUpperCase() + value.slice(1);
  const active = ["initializing", "running", "paused", "stopping"].includes(value);
  const policy = state.capabilities?.runtime_policies?.[$("runtimePolicy").value];
  const flight = $("locomotion").value === "flight";
  $("startButton").disabled = active || !policy?.available || !$("circuit").value || (flight && !policy?.flight?.available);
  for (const id of ["locomotion", "runtimePolicy", "circuit", "backend", "duration", "seed"]) $(id).disabled = active;
  $("pauseButton").disabled = !active || value === "initializing" || value === "stopping";
  $("stopButton").disabled = !active || value === "stopping";
  $("researchPlay").disabled = active || !state.researchReady;
  $("pauseButton").textContent = value === "paused" ? "Resume" : "Pause";
  $("recordingValue").textContent = value === "running" ? "RECORDING" : value.toUpperCase();
  document.querySelector(".bottom-left").classList.toggle("recording", value === "running");
}

async function loadCapabilities() {
  try {
    const [caps, layout] = await Promise.all([request("/api/capabilities"), request("/api/neuropil-layout").then((layout) => {
      state.neuropilLayout = layout.regions || [];
      renderRegions(state.latest?.brain?.region_proxy_activity || {});
      return layout;
    })]);
    state.capabilities = caps;
    state.spikeClasses.clear();
    for (const [key, kind] of [["visual_threat", "lc4"], ["visual_walking", "lc4"], ["descending_steering", "dna"], ["descending_forward", "dnp"], ["descending_flight_initiation", "dnp"], ["descending_flight_power", "dna"]]) {
      for (const neuron of caps.modalities?.[key]?.neurons || []) state.spikeClasses.set(String(neuron.flywire_id), kind);
    }
    state.neuropilLayout = layout.regions || [];
    configureRunPolicy();
    const cythonAvailable = caps.neural_backends.cython.available;
    $("backend").querySelector('[value="cython"]').disabled = !cythonAvailable;
    $("backend").value = "numpy";
    const kaggle = $("offlineBackend").querySelector('[value="kaggle_genn"]');
    const persistent = $("offlineBackend").querySelector('[value="persistent_genn"]');
    const kaggleCapability = caps.neural_backends.kaggle_genn;
    const persistentCapability = caps.neural_backends.persistent_genn;
    kaggle.disabled = !(kaggleCapability?.available && kaggleCapability?.verified);
    persistent.disabled = !(persistentCapability?.available && persistentCapability?.verified);
    kaggle.title = kaggleCapability?.reason || "Kaggle qualification is unavailable";
    persistent.title = persistentCapability?.reason || "Persistent qualification is unavailable";
    if ($("offlineBackend").selectedOptions[0]?.disabled) $("offlineBackend").value = "brian2_numpy";
    configureOfflineForm();
    if (!state.replay.jobId) setRunState("idle");
    renderRegions(state.latest?.brain?.region_proxy_activity || {});
    renderDescending(state.latest?.brain?.rates_hz || {});
    await recoverLatestJob();
    await recoverActiveRun();
  } catch (error) {
    $("availability").textContent = error.message;
    toast(error.message, true);
  }
}

function configureRunPolicy() {
  const flight = $("locomotion").value === "flight";
  if (flight) $("runtimePolicy").value = "scientific_unbounded";
  const science = $("runtimePolicy").value === "scientific_unbounded";
  const policy = state.capabilities?.runtime_policies?.[$("runtimePolicy").value];
  const circuit = $("circuit");
  const previous = circuit.value;
  circuit.replaceChildren();
  const versions = flight ? (policy?.flight?.available ? policy.flight.circuits : []) : science ? (policy?.circuits || []) : (policy?.selected_circuit ? [policy.selected_circuit] : []);
  for (const version of versions) circuit.add(new Option(version === "fafb-v783-complete" ? "Complete FAFB · 138,639 neurons" : `${version.replace("fafb-v783-", "")} neurons`, version));
  if (versions.includes(previous)) circuit.value = previous;
  if (!versions.length) circuit.add(new Option("No available circuit", ""));
  $("availability").className = "notice";
  $("availability").textContent = flight ? (policy?.flight?.reason || "Flight assets unavailable") : science ? "Local CPU experiment. NumPy starts without compilation; Cython can take minutes to compile. Simulation time advances after each completed neural and physics window. Gait remains a FlyGym proxy." : (policy?.reason || "Real-time qualification unavailable.");
  setRunState(state.runId ? $("stateChip").querySelector("b").textContent.toLowerCase() : "idle");
}

function stimulusPayload() {
  return {
    odor_type: "vinegar",
    odor_x_mm: Number($("odorX").value),
    odor_y_mm: 0,
    odor_radius_mm: 12,
    odor_intensity: Number($("odor").value),
    odor_diffusion: 0.8,
    odor_decay: 0.01,
    threat_size_deg: Number($("threatSize").value),
    threat_speed_mm_s: Number($("threatSpeed").value),
    threat_trajectory: $("trajectory").value,
    temperature_c: Number($("temperature").value),
  };
}

function runPayload() {
  return {
    locomotion: $("locomotion").value,
    duration_s: Number($("duration").value),
    seed: Number($("seed").value),
    circuit_version: $("circuit").value,
    backend: $("backend").value,
    recording_policy: "required",
    control_window_ms: 50,
    display_fps: 10,
    stimulus: stimulusPayload(),
    runtime_policy: $("runtimePolicy").value,
    motor_timescale_s: .15,
    background_policy: "exclude_outputs",
  };
}

async function startRun() {
  try {
    stopReplay();
    state.replay.requestVersion += 1;
    $("replayControls").hidden = true;
    $("controlsTitle").textContent = "Local experiment";
    document.querySelector(".chart-panel .kicker").textContent = "Live circuit";
    document.querySelector(".chart-panel h2").textContent = "Live spikes";
    configureRunPolicy();
    const result = await request("/api/runs", {method: "POST", body: JSON.stringify(runPayload())});
    state.runId = result.run_id;
    state.spikes = [];
    state.rasterSampled = false;
    state.latest = null;
    $("runClock").textContent = "00:00.00";
    arena3d.frame = null;
    arena3d.previousArrival = 0;
    arena3d.lastArrival = 0;
    arena3d.updateHz = 0;
    $("viewStatus").textContent = "Waiting for the first measured pose";
    $("gaitValue").textContent = "PENDING";
    for (const id of ["forwardValue", "turnValue", "poseValue", "loomValue", "motionValue", "odorValue", "dnpValue", "dnaValue"]) $(id).textContent = "—";
    $("forwardBar").style.width = "0%";
    $("turnBar").style.width = "0%";
    appendSpikes([], 0);
    renderRegions({});
    showRunProgress({state:result.state,progress:{stage:"Starting worker"},wall_elapsed_s:0});
    setRunState(result.state);
    connectSocket();
    addEvent(0, `Run ${result.run_id} created; scientific recording required.`);
  } catch (error) { toast(error.message, true); }
}

function showRunProgress(snapshot) {
  const progress = snapshot.progress || {};
  const final = snapshot.final?.performance;
  const frames = final?.frames_recorded ?? progress.frames_captured ?? 0;
  const spikes = final?.spikes_recorded ?? progress.spikes_captured ?? 0;
  const stage = snapshot.state === "initializing" ? `${progress.stage || "Starting"} · first simulation frame pending` : snapshot.state === "paused" ? "Paused · recording retained" : snapshot.state === "running" ? "Simulating neural circuit and body" : `Run ${snapshot.state}`;
  setText("runProgress", stage);
  $("wallProgress").textContent = `Elapsed: ${Math.floor(snapshot.wall_elapsed_s || 0)} s`;
  $("frameProgress").textContent = `Frames captured: ${Number(frames).toLocaleString()}`;
  $("spikeProgress").textContent = `Spikes ${final ? "saved" : "captured"}: ${Number(spikes).toLocaleString()}`;
}

async function recoverActiveRun() {
  const result = await request("/api/runs");
  const active = (result.runs || []).find((run) => ["initializing","running","paused","stopping"].includes(run.state));
  if (!active) return;
  stopReplay();
  state.replay.requestVersion += 1;
  $("replayControls").hidden = true;
  state.runId = active.run_id;
  const config = active.config || {};
  $("locomotion").value = config.locomotion || "walk";
  configureRunPolicy();
  for (const [id, field] of [["duration","duration_s"],["seed","seed"],["circuit","circuit_version"],["backend","backend"],["runtimePolicy","runtime_policy"]]) {
    if (config[field] !== undefined) $(id).value = config[field];
  }
  if (config.duration_s !== undefined) $("durationOut").value = config.duration_s;
  const environment = active.latest?.environment || config.stimulus || {};
  for (const [id, output, field] of [["odor","odorOut","odor_intensity"],["temperature","tempOut","temperature_c"],["threatSize","threatSizeOut","threat_size_deg"],["threatSpeed","threatSpeedOut","threat_speed_mm_s"],["odorX","odorXOut","odor_x_mm"]]) {
    if (environment[field] !== undefined) { $(id).value = environment[field]; $(output).value = environment[field]; }
  }
  if (environment.threat_trajectory) $("trajectory").value = environment.threat_trajectory;
  state.latest = null;
  setRunState(active.state);
  showRunProgress(active);
  if (active.latest) renderTelemetry(active.latest);
  connectSocket();
}

function connectSocket() {
  if (state.socket) state.socket.close();
  const protocol = location.protocol === "https:" ? "wss" : "ws";
  const socket = new WebSocket(`${protocol}://${location.host}/ws/runs/${state.runId}`);
  state.socket = socket;
  socket.onmessage = ({data}) => {
    const snapshot = JSON.parse(data);
    setRunState(snapshot.state);
    showRunProgress(snapshot);
    if (snapshot.latest && (snapshot.latest.run_id !== state.latest?.run_id || snapshot.latest.time_s !== state.latest?.time_s)) renderTelemetry(snapshot.latest);
    if (snapshot.final) {
      const message = snapshot.final.message || `Run ${snapshot.state}; data saved to ${snapshot.final.run_dir || "the run folder"}.`;
      toast(message, snapshot.state === "error");
      addEvent(state.latest?.time_s || 0, message);
    }
  };
  socket.onerror = () => toast("Live telemetry connection was interrupted.", true);
}

async function lifecycle(action) {
  if (!state.runId) return;
  try { await request(`/api/runs/${state.runId}/${action}`, {method: "POST", body: "{}"}); }
  catch (error) { toast(error.message, true); }
}

function addEvent(time, text) {
  const node = document.createElement("p");
  const stamp = document.createElement("time");
  stamp.textContent = `${Number(time).toFixed(2)}s`;
  node.append(stamp, document.createTextNode(String(text)));
  $("events").prepend(node);
  while ($("events").children.length > 6) $("events").lastChild.remove();
}

function renderTelemetry(frame) {
  state.latest = frame;
  const {sensory, motor, body, brain} = frame;
  $("runClock").textContent = formatTime(frame.time_s);
  $("speedMetric").textContent = `${Number(frame.simulation_speed).toFixed(2)}×`;
  $("memoryMetric").textContent = `${Math.round(frame.memory_mb)} MB`;
  $("writerMetric").textContent = `${frame.writer_backlog} rows`;
  $("gaitValue").textContent = motor.gait.toUpperCase();
  const flight = body.geometry_model?.startsWith("flybody-");
  const forward = flight ? motor.flight_power : motor.forward;
  const turn = Math.max(-1, Math.min(1, flight ? motor.flight_asymmetry : motor.turn));
  document.querySelector(".command-readout span").textContent = flight ? "Wing power" : "Forward";
  document.querySelector(".bipolar span").textContent = flight ? "Wing asymmetry" : "Turn";
  $("forwardValue").textContent = forward.toFixed(2);
  $("turnValue").textContent = turn.toFixed(2);
  $("forwardBar").style.width = `${Math.max(0, forward) * 100}%`;
  $("turnBar").style.left = `${turn < 0 ? 50 + turn * 50 : 50}%`;
  $("turnBar").style.width = `${Math.abs(turn) * 50}%`;
  $("poseValue").textContent = `${body.x_mm.toFixed(1)}, ${body.y_mm.toFixed(1)}, ${body.z_mm.toFixed(1)} mm · ${(body.heading_rad * 180 / Math.PI).toFixed(0)}°`;
  $("loomValue").textContent = sensory.looming_expansion.toFixed(3);
  $("motionValue").textContent = sensory.visual_motion.toFixed(3);
  $("odorValue").textContent = `${sensory.odor_left.toFixed(3)} / ${sensory.odor_right.toFixed(3)}`;
  $("temperatureValue").textContent = `${sensory.temperature_c.toFixed(1)} °C`;
  renderDescending(brain.rates_hz || {});
  renderArena(frame);
  renderRegions(brain.region_proxy_activity || {});
  appendSpikes(brain.spikes || [], frame.time_s);
  (frame.events || []).forEach((event) => {
    const key = JSON.stringify(event);
    if (key !== state.lastEvent) {
      addEvent(event.time_s || frame.time_s, event.type.replaceAll("_", " "));
      state.lastEvent = key;
    }
  });
}

function renderReplayFrame(frame) {
  arena3d.sourceState = state.replay.playing ? "replay" : "paused";
  $("runClock").textContent = formatTime(frame.time_s);
  $("recordingValue").textContent = "REPLAY";
  const research = state.replay.jobId === "research";
  $("offlineModeTag").textContent = research ? "Full brain · walking validation failed" : `${frame.mode} · recorded replay`;
  const brain = frame.brain || {spikes: [], rates_hz: {}, region_activity: {}};
  state.rasterSampled = state.rasterSampled || Boolean(brain.preview_sampled);
  const spikes = (brain.spikes || []).map((item) => ({
    time_s: Number(item.timestep) * 0.0001,
    neuron_id: String(item.flywire_id),
  }));
  appendSpikes(spikes, frame.time_s);
  if (frame.body && frame.motor && frame.environment && frame.sensory) {
    renderTelemetry({
      ...frame,
      brain: {spikes: [], rates_hz: brain.rates_hz || {}, region_proxy_activity: brain.region_activity || {}},
      simulation_speed: 0,
      render_fps: 0,
      memory_mb: 0,
      writer_backlog: 0,
      events: [],
    });
  } else {
    renderRegions(brain.region_activity || {});
    renderDescending(brain.rates_hz || {});
    renderNeuralOnlyArena(frame.time_s);
  }
  $("stateChip").className = "chip replay";
  $("stateChip").querySelector("b").textContent = "Replay";
  $("speedMetric").textContent = "Recorded";
  if (research) {
    const performance = state.researchRecording?.performance || {};
    $("memoryMetric").textContent = `${Math.round(Number(performance.host_memory_gb || 0) * 1024)} MB recorded`;
    $("controlsTitle").textContent = "New local experiment";
    $("availability").textContent = "Viewing a saved full-brain GPU experiment. These controls configure a new local run; they do not change the recording.";
    document.querySelector(".chart-panel .kicker").textContent = "Full brain · recorded";
    document.querySelector(".chart-panel h2").textContent = "Recorded spikes";
  }
  $("replaySeek").value = frame.time_s;
  $("replayTime").value = formatTime(frame.time_s);
  $("frameProgress").textContent = `Frame ${Number(frame.frame_index) + 1} / ${state.replay.totalFrames}`;
  $("spikeProgress").textContent = `${Number(brain.cumulative_spike_count ?? brain.recorded_spike_count ?? 0).toLocaleString()} recorded spikes${brain.cumulative_spike_count === undefined ? " in this frame" : " through this frame"}`;
  $("wallProgress").textContent = "Saved GPU experiment · recorded playback";
  setText("runProgress", research ? "Full brain: neural activity recorded; DNp09 walking neurons silent, so the fly stands." : "Playing recorded simulation frames.");
}

function renderDescending(rates) {
  const mods = state.capabilities?.modalities || {};
  const flight = state.latest?.body?.geometry_model?.startsWith("flybody-");
  const dnp = (flight ? mods.descending_flight_initiation : mods.descending_forward)?.neurons || [];
  const dna = (flight ? mods.descending_flight_power : mods.descending_steering)?.neurons || [];
  $("dnpValue").previousElementSibling.textContent = flight ? "DNp01 mean" : "DNp09 mean";
  $("dnpValue").nextElementSibling.textContent = flight ? "escape initiation proxy" : "walking initiation";
  $("dnaValue").previousElementSibling.textContent = flight ? "DNg02 Δ R−L" : "DNa02 Δ R−L";
  $("dnaValue").nextElementSibling.textContent = flight ? "wing amplitude steering proxy" : "steering";
  const mean = dnp.length ? dnp.reduce((sum, neuron) => sum + Number(rates[neuron.flywire_id] || rates[String(neuron.flywire_id)] || 0), 0) / dnp.length : 0;
  const sideMean = (side) => {
    const cells = dna.filter((neuron) => neuron.side === side);
    return cells.length ? cells.reduce((sum, neuron) => sum + Number(rates[neuron.flywire_id] || rates[String(neuron.flywire_id)] || 0), 0) / cells.length : 0;
  };
  $("dnpValue").textContent = `${mean.toFixed(1)} Hz`;
  $("dnaValue").textContent = `${(sideMean("right") - sideMean("left")).toFixed(1)} Hz`;
}

function formatTime(seconds) {
  const minutes = Math.floor(seconds / 60).toString().padStart(2, "0");
  const rest = (seconds % 60).toFixed(2).padStart(5, "0");
  return `${minutes}:${rest}`;
}

const arena3d = new FlyArena3D($("arenaCanvas"), $("viewStatus"), $("fpsMetric"));
arena3d.previewEnvironment = {...stimulusPayload(), threat_x_mm: 30, threat_y_mm: 0};
for (const [id, name] of [["viewOblique", "oblique"], ["viewTop", "top"], ["viewOverview", "overview"]]) {
  $(id).addEventListener("click", () => arena3d.preset(name));
}
function renderArena(frame) { arena3d.update(frame); }
function renderNeuralOnlyArena(time) {
  $("viewStatus").textContent = `${formatTime(time)} · neural recording has no body poses`;
}

function renderRegions(regions) {
  const root = $("neuropilMap");
  root.replaceChildren();
  if (!Object.keys(regions).length) {
    const note = document.createElement("p");
    note.className = "fineprint";
    note.textContent = "Waiting for recorded neural activity. Regional values appear when an annotated simulation frame arrives.";
    root.append(note);
    return;
  }
  const values = state.neuropilLayout.map((region) => Number(regions[region.id] || 0));
  const maximum = Math.max(1, ...values);
  const normalized = $("regionScale").value === "normalized";
  state.neuropilLayout.forEach((region, index) => {
    const value = values[index];
    const intensity = normalized ? value / maximum : Math.min(1, value / 150);
    const node = document.createElement("div");
    node.className = "region";
    node.style.gridColumn = String(region.x + 1);
    node.style.gridRow = String(region.y + 1);
    node.style.setProperty("--a", (0.05 + 0.75 * intensity).toFixed(2));
    node.setAttribute("aria-label", `${region.label} ${region.side}, ${value.toFixed(1)} weighted hertz`);
    const label = document.createElement("b");
    label.textContent = region.side === "midline" ? region.label : `${region.label}·${region.side[0].toUpperCase()}`;
    const number = document.createElement("span");
    number.textContent = value.toFixed(1);
    node.append(label, number);
    root.append(node);
  });
}

function spikeClass(id) {
  return state.spikeClasses.get(String(id)) || "other";
}

function appendSpikes(spikes, now) {
  spikes.forEach((spike) => state.spikes.push({time: Number(spike.time_s), id: String(spike.neuron_id), kind: spikeClass(spike.neuron_id)}));
  state.spikes = state.spikes.filter((spike) => spike.time >= now - 5 && spike.time <= now);
  if(state.spikes.length > 10000) { state.spikes = state.spikes.slice(-10000); state.rasterSampled = true; }
  $("spikeCount").textContent = state.rasterSampled ? `${state.spikes.length} displayed · sampled raster` : `${state.spikes.length} spikes / 5 s`;
  const canvas = $("rasterCanvas");
  const ctx = canvas.getContext("2d");
  const {width: w, height: h} = canvas;
  ctx.clearRect(0, 0, w, h); ctx.fillStyle = "#07110e"; ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = "rgba(255,255,255,.06)";
  for (let x = 0; x < w; x += w / 5) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
  const colors = {dnp: "#79f0b0", dna: "#ff8c70", lc4: "#6fd4d0", other: "#668078"};
  for (const spike of state.spikes) {
    const x = w - (now - spike.time) / 5 * w;
    let y = 10;
    try { y = 8 + Number(BigInt(spike.id) % BigInt(h - 16)); } catch {}
    ctx.fillStyle = colors[spike.kind]; ctx.fillRect(x, y, 2, spike.kind === "other" ? 2 : 4);
  }
}

let liveTimer;
async function patchEnvironment(field, value) {
  arena3d.previewEnvironment = {...stimulusPayload(), threat_x_mm: 30, threat_y_mm: 0};
  if (!state.runId || !["running", "paused"].includes($("stateChip").classList[1])) return;
  clearTimeout(liveTimer);
  liveTimer = setTimeout(async () => {
    try {
      await request(`/api/runs/${state.runId}/environment`, {method: "PATCH", body: JSON.stringify({[field]: value})});
      addEvent(state.latest?.time_s || 0, `${field} changed to ${value}`);
    } catch (error) { toast(error.message, true); }
  }, 180);
}

function configureOfflineForm() {
  const backend = $("offlineBackend").value;
  const local = backend === "brian2_numpy";
  const duration = $("offlineDuration");
  duration.replaceChildren();
  const options = local ? [[5, "5 ms"], [10, "10 ms"], [25, "25 ms"], [50, "50 ms"]] : [[10, "10 s"], [60, "60 s"], [300, "300 s"]];
  options.forEach(([value, label]) => duration.add(new Option(label, String(value))));
  $("offlineMode").disabled = local;
  if (local) $("offlineMode").value = "neural";
  $("scheduleBuilder").disabled = local;
  $("addEventButton").disabled = local;
  $("offlineDescription").textContent = local
    ? "Runs the historical millisecond Brian2 whole-brain neural smoke test. It is not embodied and is replayed only after local output validation."
    : "Runs a complete-brain batch. Output remains unavailable until identity, recurrence, graph, timestamps, and row counts pass local validation.";
}

function parseEventValue(field, text) {
  if (field === "threat_trajectory") {
    if (!["crossing", "approach", "orbit"].includes(text)) throw new Error("Trajectory must be crossing, approach, or orbit.");
    return text;
  }
  const value = Number(text);
  if (!Number.isFinite(value)) throw new Error("The scheduled value must be a finite number.");
  return value;
}

function renderScheduledEvents() {
  const root = $("scheduledEvents");
  root.replaceChildren();
  if (!state.scheduledEvents.length) {
    const empty = document.createElement("li");
    empty.className = "empty";
    empty.textContent = "No timed changes. The initial environment remains constant.";
    root.append(empty);
    return;
  }
  state.scheduledEvents.forEach((event, index) => {
    const row = document.createElement("li");
    const label = document.createElement("span");
    const [field, value] = Object.entries(event.patch)[0];
    label.textContent = `${event.time_s.toFixed(2)} s · ${field} → ${value}`;
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "Remove";
    remove.setAttribute("aria-label", `Remove change at ${event.time_s.toFixed(2)} seconds`);
    remove.addEventListener("click", () => { state.scheduledEvents.splice(index, 1); renderScheduledEvents(); });
    row.append(label, remove);
    root.append(row);
  });
}

function addScheduledEvent() {
  const error = $("scheduleError");
  error.textContent = "";
  try {
    const time = Number($("eventTime").value);
    const duration = Number($("offlineDuration").value);
    if (!Number.isFinite(time) || time < 0 || time >= duration) throw new Error("The change time must be inside the selected experiment duration.");
    const field = $("eventField").value;
    const value = parseEventValue(field, $("eventValue").value.trim());
    state.scheduledEvents.push({time_s: time, patch: {[field]: value}});
    state.scheduledEvents.sort((a, b) => a.time_s - b.time_s);
    renderScheduledEvents();
  } catch (caught) {
    error.textContent = caught.message;
    $("eventValue").setAttribute("aria-invalid", "true");
    $("eventValue").setAttribute("aria-describedby", "scheduleError");
    $("eventValue").focus();
  }
}

function offlinePayload() {
  const backend = $("offlineBackend").value;
  const local = backend === "brian2_numpy";
  return {
    backend,
    mode: local ? "neural" : $("offlineMode").value,
    seed: Number($("seed").value),
    ...(local ? {duration_ms: Number($("offlineDuration").value)} : {
      duration_s: Number($("offlineDuration").value),
      stimulus: stimulusPayload(),
      stimulus_events: state.scheduledEvents,
    }),
  };
}

function setOfflineBusy(busy) {
  const button = $("offlineButton");
  button.disabled = busy;
  button.setAttribute("aria-busy", String(busy));
  button.textContent = busy ? "Batch experiment running" : "Start batch experiment";
}

async function startOffline(event) {
  event?.preventDefault();
  try {
    setOfflineBusy(true);
    const result = await request("/api/offline-jobs", {method: "POST", body: JSON.stringify(offlinePayload())});
    state.offlineJobId = result.job_id;
    state.spikes = [];
    $("replayControls").hidden = true;
    updateJobStatus({state: result.state, details: {execution_stage: "queued", progress: {kind: "indeterminate"}}});
    pollOffline(result.job_id);
  } catch (error) {
    setOfflineBusy(false);
    $("offlineStatus").textContent = error.message;
    toast(error.message, true);
  }
}

function updateJobStatus(job) {
  const details = job.details || {};
  const stage = details.execution_stage || job.state;
  $("offlineStage").textContent = stage.replaceAll("-", " ");
  $("offlineStatus").textContent = details.message || `${job.state} · ${details.mode || "scientific batch"}`;
  const progress = details.progress;
  const track = $("offlineProgressTrack");
  const bar = $("offlineProgress");
  track.classList.remove("indeterminate");
  if (typeof progress === "number") {
    const percent = Math.max(0, Math.min(100, progress * 100));
    bar.style.width = `${percent}%`;
    track.setAttribute("aria-valuenow", percent.toFixed(0));
  } else if (progress?.kind === "determinate" && Number(progress.target_s) > 0) {
    const percent = Math.max(0, Math.min(100, Number(progress.simulated_s || 0) / Number(progress.target_s) * 100));
    bar.style.width = `${percent}%`;
    track.setAttribute("aria-valuenow", percent.toFixed(0));
  } else {
    bar.style.width = "35%";
    track.classList.add("indeterminate");
    track.removeAttribute("aria-valuenow");
  }
}

async function pollOffline(id) {
  clearTimeout(state.offlinePollTimer);
  try {
    const job = await request(`/api/offline-jobs/${id}`);
    updateJobStatus(job);
    if (ACTIVE_JOB_STATES.has(job.state)) {
      state.offlinePollTimer = setTimeout(() => pollOffline(id), 1500);
      return;
    }
    setOfflineBusy(false);
    if (job.state === "completed") {
      toast("Batch experiment validated. Recorded replay is ready.");
      await prepareReplay(id, job.details);
    } else {
      toast(`Batch experiment ${job.state}.`, true);
    }
  } catch (error) {
    setOfflineBusy(false);
    $("offlineStatus").textContent = error.message;
    toast(error.message, true);
  }
}

async function recoverLatestJob() {
  try {
    const result = await request("/api/offline-jobs");
    const latest = result.jobs?.[0];
    if (!latest) return;
    state.offlineJobId = latest.job_id;
    updateJobStatus(latest);
    if (ACTIVE_JOB_STATES.has(latest.state)) {
      setOfflineBusy(true);
      pollOffline(latest.job_id);
    } else if (latest.state === "completed") {
      await prepareReplay(latest.job_id, latest.details);
    }
  } catch (error) {
    $("offlineStatus").textContent = `Job recovery unavailable: ${error.message}`;
  }
}

async function prepareReplay(jobId, details, apiBase = null) {
  state.replay.jobId = jobId;
  state.replay.apiBase = apiBase || `/api/offline-jobs/${jobId}/frames`;
  state.spikes = [];
  state.rasterSampled = false;
  state.replay.frames = [];
  state.replay.cursor = 0;
  state.replay.pageIndex = 0;
  const duration = Number(details?.request?.scientific?.duration_s || details?.request?.scientific?.duration_ms / 1000 || details?.duration_s || 0);
  $("replaySeek").max = String(Math.max(0.05, duration));
  $("replaySeek").value = "0";
  $("replayControls").hidden = false;
  $("replayToggle").disabled = true;
  await loadReplayPage({seekS: 0});
}

async function loadReplayPage({cursor = 0, seekS = null} = {}) {
  const version = ++state.replay.requestVersion;
  const query = new URLSearchParams({cursor: String(cursor), limit: "20"});
  if (seekS !== null) query.set("seek_s", String(seekS));
  setText("runProgress", "Loading recorded simulation frames…");
  $("replayToggle").disabled = true;
  let page;
  try { page = await request(`${state.replay.apiBase}?${query}`); }
  catch (error) { stopReplay(); setText("runProgress", `Recording could not load: ${error.message}`); throw error; }
  finally { if (version === state.replay.requestVersion) $("replayToggle").disabled = false; }
  if (version !== state.replay.requestVersion) return;
  state.replay.frames = page.frames || [];
  state.replay.cursor = page.cursor;
  state.replay.nextCursor = page.next_cursor;
  state.replay.totalFrames = page.total_frames;
  state.replay.pageIndex = 0;
  if (state.replay.frames.length) renderReplayFrame(state.replay.frames[0]);
}

function stopReplay() {
  state.replay.playing = false;
  arena3d.sourceState = "paused";
  clearTimeout(state.replay.timer);
  $("replayToggle").textContent = "Play replay";
  $("replayToggle").setAttribute("aria-pressed", "false");
}

async function advanceReplay() {
  if (!state.replay.playing) return;
  state.replay.pageIndex += 1;
  if (state.replay.pageIndex >= state.replay.frames.length) {
    if (state.replay.nextCursor >= state.replay.totalFrames) { stopReplay(); arena3d.sourceState = "completed"; return; }
    try { await loadReplayPage({cursor: state.replay.nextCursor}); }
    catch (error) { toast(error.message, true); return; }
  } else {
    renderReplayFrame(state.replay.frames[state.replay.pageIndex]);
  }
  if (!state.replay.playing) return;
  const speed = Number($("replaySpeed").value);
  state.replay.timer = setTimeout(advanceReplay, 50 / speed);
}

function toggleReplay() {
  if (!state.replay.playing && state.replay.nextCursor >= state.replay.totalFrames && state.replay.pageIndex >= state.replay.frames.length) {
    loadReplayPage({seekS:0}).then(toggleReplay).catch((error) => toast(error.message,true)); return;
  }
  state.replay.playing = !state.replay.playing;
  arena3d.sourceState = state.replay.playing ? "replay" : "paused";
  $("replayToggle").textContent = state.replay.playing ? "Pause replay" : "Play replay";
  $("replayToggle").setAttribute("aria-pressed", String(state.replay.playing));
  clearTimeout(state.replay.timer);
  if (state.replay.playing) advanceReplay();
}

let seekTimer;
function seekReplay() {
  stopReplay();
  state.spikes = [];
  state.rasterSampled = false;
  clearTimeout(seekTimer);
  const seconds = Number($("replaySeek").value);
  $("replayTime").value = formatTime(seconds);
  seekTimer = setTimeout(() => loadReplayPage({seekS: seconds}).catch((error) => toast(error.message, true)), 120);
}

function wireControls() {
  $("locomotion").addEventListener("change", configureRunPolicy);
  $("resetButton").disabled = false;
  $("startButton").addEventListener("click", startRun);
  $("runtimePolicy").addEventListener("change", configureRunPolicy);
  $("stopButton").addEventListener("click", () => lifecycle("stop"));
  $("pauseButton").addEventListener("click", () => lifecycle($("stateChip").classList.contains("paused") ? "resume" : "pause"));
  $("resetButton").addEventListener("click", () => {
    document.querySelectorAll("input[type=range]").forEach((input) => { input.value = input.defaultValue; input.dispatchEvent(new Event("input")); });
    $("seed").value = 7;
  });
  const bindings = [
    ["duration", "durationOut", null], ["odor", "odorOut", "odor_intensity"], ["temperature", "tempOut", "temperature_c"],
    ["threatSize", "threatSizeOut", "threat_size_deg"], ["threatSpeed", "threatSpeedOut", "threat_speed_mm_s"], ["odorX", "odorXOut", "odor_x_mm"],
  ];
  bindings.forEach(([inputId, outputId, field]) => $(inputId).addEventListener("input", () => {
    const value = Number($(inputId).value);
    $(outputId).value = ["odor", "temperature"].includes(inputId) ? value.toFixed(inputId === "odor" ? 2 : 1) : value;
    if (field) patchEnvironment(field, value);
  }));
  $("trajectory").addEventListener("change", () => patchEnvironment("threat_trajectory", $("trajectory").value));
  $("regionScale").addEventListener("change", () => renderRegions(state.latest?.brain?.region_proxy_activity || {}));
  $("offlineBackend").addEventListener("change", configureOfflineForm);
  $("offlineForm").addEventListener("submit", startOffline);
  $("addEventButton").addEventListener("click", addScheduledEvent);
  $("replayToggle").addEventListener("click", toggleReplay);
  $("replaySeek").addEventListener("input", seekReplay);
}

wireControls();
async function loadResearchRecording() {
  try {
    const recording = await request("/api/research-recording");
    state.researchReady = recording.state === "ready";
    state.researchRecording = recording;
    $("researchStatus").textContent = recording.message || "GPU experiment is running; recording will appear here.";
    $("researchPlay").disabled = !state.researchReady || ["initializing","running","paused","stopping"].includes($("stateChip").classList[1]);
    if(["running","awaiting"].includes(recording.state)) setTimeout(loadResearchRecording,10000);
  } catch (e) { $("researchStatus").textContent = `GPU recording unavailable: ${e.message}`; }
}
$("researchPlay").addEventListener("click", async () => {
  $("researchPlay").disabled = true;
  try {
    stopReplay();
    await prepareReplay("research",state.researchRecording,"/api/research-recording/frames");
    $("offlineModeTag").textContent = "Full brain · unqualified research recording";
    $("offlineStatus").textContent = "Recorded on Kaggle GPU. Integrity checked; behavior remains unqualified. Raster displays a subset; all spikes are saved.";
    if(!state.replay.playing) toggleReplay();
  } catch(e) { toast(e.message,true); }
  finally { $("researchPlay").disabled = !state.researchReady; }
});
loadResearchRecording();
renderScheduledEvents();
setRunState("idle");
loadCapabilities();
