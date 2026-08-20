const $ = (id) => document.getElementById(id);
const state = {
  runId: null,
  socket: null,
  capabilities: null,
  latest: null,
  spikes: [],
  paused: false,
  startWall: 0,
};

function toast(message, error = false) {
  const node = $("toast");
  node.textContent = message;
  node.className = `show${error ? " error" : ""}`;
  clearTimeout(node.timer);
  node.timer = setTimeout(() => node.className = "", 3600);
}

async function request(url, options = {}) {
  const response = await fetch(url, {
    headers: {"Content-Type": "application/json"},
    ...options,
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload.detail || `Request failed (${response.status})`);
  return payload;
}

function setRunState(value) {
  const chip = $("stateChip");
  chip.className = `chip ${value}`;
  chip.querySelector("b").textContent = value[0].toUpperCase() + value.slice(1);
  const active = ["initializing", "running", "paused", "stopping"].includes(value);
  $("startButton").disabled = active || !state.capabilities?.selected_circuit;
  $("pauseButton").disabled = !active || value === "initializing" || value === "stopping";
  $("stopButton").disabled = !active;
  $("pauseButton").textContent = value === "paused" ? "Resume" : "Pause";
  $("recordingValue").textContent = value === "running" ? "RECORDING" : value.toUpperCase();
  document.querySelector(".bottom-left").classList.toggle("recording", value === "running");
}

async function loadCapabilities() {
  try {
    const caps = await request("/api/capabilities");
    state.capabilities = caps;
    const notice = $("availability");
    const circuit = $("circuit");
    circuit.innerHTML = "";
    if (caps.selected_circuit) {
      circuit.add(new Option(caps.selected_circuit.replace("fafb-v783-", "") + " neurons · qualified", caps.selected_circuit));
      notice.className = "notice good";
      const backendLabel = caps.neural_backends.cython.available
        ? caps.neural_backends.cython.label
        : caps.neural_backends.numpy.label;
      notice.textContent = `${caps.selected_circuit} passed the five-minute loop gate. ${backendLabel}; ${caps.memory.soft_limit_gb} GB soft limit.`;
      $("startButton").disabled = false;
    } else {
      circuit.add(new Option("No qualified circuit", ""));
      notice.className = "notice";
      notice.textContent = caps.warnings.find(x => x.includes("five-minute")) || "Live mode is awaiting its laptop benchmark.";
      $("startButton").disabled = true;
    }
    const cythonAvailable = caps.neural_backends.cython.available;
    $("backend").querySelector('[value="cython"]').disabled = !cythonAvailable;
    $("backend").value = cythonAvailable ? "cython" : "numpy";
  } catch (error) {
    $("availability").textContent = error.message;
    toast(error.message, true);
  }
}

function runPayload() {
  return {
    duration_s: Number($("duration").value),
    seed: Number($("seed").value),
    circuit_version: $("circuit").value,
    backend: $("backend").value,
    recording_policy: "required",
    control_window_ms: 50,
    display_fps: 10,
    stimulus: {
      odor_type: "vinegar",
      odor_x_mm: Number($("odorX").value),
      odor_y_mm: 0,
      odor_radius_mm: 12,
      odor_intensity: Number($("odor").value),
      odor_diffusion: .8,
      odor_decay: .01,
      threat_size_deg: Number($("threatSize").value),
      threat_speed_mm_s: Number($("threatSpeed").value),
      threat_trajectory: $("trajectory").value,
      temperature_c: Number($("temperature").value),
    },
  };
}

async function startRun() {
  try {
    const result = await request("/api/runs", {method: "POST", body: JSON.stringify(runPayload())});
    state.runId = result.run_id;
    state.spikes = [];
    state.startWall = performance.now();
    setRunState(result.state);
    connectSocket();
    addEvent(0, `Run ${result.run_id} created; scientific recording required.`);
  } catch (error) { toast(error.message, true); }
}

function connectSocket() {
  if (state.socket) state.socket.close();
  const protocol = location.protocol === "https:" ? "wss" : "ws";
  const socket = new WebSocket(`${protocol}://${location.host}/ws/runs/${state.runId}`);
  state.socket = socket;
  socket.onmessage = ({data}) => {
    const snapshot = JSON.parse(data);
    setRunState(snapshot.state);
    if (snapshot.latest) renderTelemetry(snapshot.latest);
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
  node.innerHTML = `<time>${Number(time).toFixed(2)}s</time>${escapeText(text)}`;
  $("events").prepend(node);
  while ($("events").children.length > 6) $("events").lastChild.remove();
}

function escapeText(text) {
  const div = document.createElement("div"); div.textContent = String(text); return div.innerHTML;
}

function renderTelemetry(frame) {
  state.latest = frame;
  const sensory = frame.sensory, motor = frame.motor, body = frame.body, brain = frame.brain;
  $("runClock").textContent = formatTime(frame.time_s);
  $("speedMetric").textContent = `${frame.simulation_speed.toFixed(2)}×`;
  $("fpsMetric").textContent = `${frame.render_fps.toFixed(1)} fps`;
  $("memoryMetric").textContent = `${Math.round(frame.memory_mb)} MB`;
  $("writerMetric").textContent = `${frame.writer_backlog} rows`;
  $("gaitValue").textContent = motor.gait.toUpperCase();
  $("forwardValue").textContent = motor.forward.toFixed(2);
  $("turnValue").textContent = motor.turn.toFixed(2);
  $("forwardBar").style.width = `${Math.max(0, motor.forward) * 100}%`;
  const turn = Math.max(-1, Math.min(1, motor.turn));
  $("turnBar").style.left = `${turn < 0 ? 50 + turn * 50 : 50}%`;
  $("turnBar").style.width = `${Math.abs(turn) * 50}%`;
  $("poseValue").textContent = `${body.x_mm.toFixed(1)}, ${body.y_mm.toFixed(1)} mm · ${(body.heading_rad * 180 / Math.PI).toFixed(0)}°`;
  $("loomValue").textContent = sensory.looming_expansion.toFixed(3);
  $("motionValue").textContent = sensory.visual_motion.toFixed(3);
  $("odorValue").textContent = `${sensory.odor_left.toFixed(3)} / ${sensory.odor_right.toFixed(3)}`;
  $("temperatureValue").textContent = `${sensory.temperature_c.toFixed(1)} °C`;
  renderDescending(brain.rates_hz || {});
  renderArena(frame);
  renderRegions(brain.region_proxy_activity || {});
  appendSpikes(brain.spikes || [], frame.time_s);
  (frame.events || []).forEach(event => {
    const key = JSON.stringify(event);
    if (key !== state.lastEvent) { addEvent(event.time_s || frame.time_s, event.type.replaceAll("_", " ")); state.lastEvent = key; }
  });
}

function renderDescending(rates) {
  const mods = state.capabilities?.modalities || {};
  const dnp = mods.descending_forward?.neurons || [];
  const dna = mods.descending_steering?.neurons || [];
  const mean = dnp.length ? dnp.reduce((a, n) => a + Number(rates[n.flywire_id] || 0), 0) / dnp.length : 0;
  const sideMean = side => {
    const cells = dna.filter(n => n.side === side);
    return cells.length ? cells.reduce((a, n) => a + Number(rates[n.flywire_id] || 0), 0) / cells.length : 0;
  };
  $("dnpValue").textContent = `${mean.toFixed(1)} Hz`;
  $("dnaValue").textContent = `${(sideMean("right") - sideMean("left")).toFixed(1)} Hz`;
}

function formatTime(seconds) {
  const minutes = Math.floor(seconds / 60).toString().padStart(2, "0");
  const rest = (seconds % 60).toFixed(2).padStart(5, "0");
  return `${minutes}:${rest}`;
}

function renderArena(frame) {
  const canvas = $("arenaCanvas"), ctx = canvas.getContext("2d");
  const {width:w,height:h} = canvas; const body = frame.body, env = frame.environment;
  ctx.clearRect(0,0,w,h);
  const grad = ctx.createLinearGradient(0,0,0,h); grad.addColorStop(0,"#0b1714"); grad.addColorStop(1,"#050b09"); ctx.fillStyle=grad; ctx.fillRect(0,0,w,h);
  ctx.strokeStyle="rgba(151,194,177,.07)"; ctx.lineWidth=1;
  for(let x=0;x<w;x+=40){ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,h);ctx.stroke()} for(let y=0;y<h;y+=40){ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(w,y);ctx.stroke()}
  const scale=7, cx=w/2, cy=h/2;
  const map=(x,y)=>[cx+(x-body.x_mm)*scale,cy-(y-body.y_mm)*scale];
  const [ox,oy]=map(env.odor_x_mm,env.odor_y_mm); const radius=env.odor_radius_mm*scale;
  const odor=ctx.createRadialGradient(ox,oy,2,ox,oy,radius); odor.addColorStop(0,`rgba(111,212,208,${.2*env.odor_intensity})`); odor.addColorStop(1,"rgba(111,212,208,0)"); ctx.fillStyle=odor;ctx.fillRect(ox-radius,oy-radius,radius*2,radius*2);
  ctx.fillStyle="#6fd4d0";ctx.beginPath();ctx.arc(ox,oy,3,0,Math.PI*2);ctx.fill();
  const [tx,ty]=map(env.threat_x_mm,env.threat_y_mm); ctx.fillStyle="#ff8c70";ctx.shadowColor="#ff8c70";ctx.shadowBlur=12;ctx.beginPath();ctx.arc(tx,ty,Math.max(4,env.threat_size_deg*.35),0,Math.PI*2);ctx.fill();ctx.shadowBlur=0;
  ctx.save();ctx.translate(cx,cy);ctx.rotate(-body.heading_rad);ctx.strokeStyle="#79f0b0";ctx.fillStyle="#172f27";ctx.lineWidth=2;
  for(const side of [-1,1]) for(const offset of [-10,0,10]){ctx.beginPath();ctx.moveTo(offset,side*4);ctx.lineTo(offset-6,side*14);ctx.lineTo(offset+3,side*20);ctx.stroke()}
  ctx.beginPath();ctx.ellipse(0,0,17,7,0,0,Math.PI*2);ctx.fill();ctx.stroke();ctx.beginPath();ctx.arc(15,0,5,0,Math.PI*2);ctx.fill();ctx.stroke();ctx.fillStyle="#79f0b0";ctx.beginPath();ctx.moveTo(22,0);ctx.lineTo(13,-4);ctx.lineTo(13,4);ctx.fill();ctx.restore();
  ctx.fillStyle="rgba(232,242,237,.5)";ctx.font="10px ui-monospace";ctx.fillText("ODOR",ox+7,oy-7);ctx.fillText("THREAT",tx+8,ty-8);
}

function renderRegions(regions) {
  const root=$("neuropilMap"); const entries=Object.entries(regions).sort((a,b)=>b[1]-a[1]).slice(0,20);
  root.innerHTML=""; const max=Math.max(1,...entries.map(x=>x[1]));
  entries.forEach(([name,value])=>{const node=document.createElement("div");node.className="region";node.style.setProperty("--a",(.08+.72*value/max).toFixed(2));node.innerHTML=`<b>${escapeText(name)}</b><span>${Number(value).toFixed(1)}</span>`;root.appendChild(node)});
  if(!entries.length){["LO_L","LO_R","GNG","SMP_L","SMP_R","AL_L","AL_R","LH_L","LH_R","WED"].forEach(name=>{const node=document.createElement("div");node.className="region";node.style.setProperty("--a",".03");node.innerHTML=`<b>${name}</b><span>0.0</span>`;root.appendChild(node)})}
}

function spikeClass(id) {
  const mods=state.capabilities?.modalities||{};
  const inPop=(key)=>(mods[key]?.neurons||[]).some(n=>String(n.flywire_id)===String(id));
  return inPop("descending_forward")?"dnp":inPop("descending_steering")?"dna":inPop("visual_threat")?"lc4":"other";
}

function appendSpikes(spikes, now) {
  spikes.forEach(s=>state.spikes.push({time:Number(s.time_s),id:String(s.neuron_id),kind:spikeClass(s.neuron_id)}));
  state.spikes=state.spikes.filter(s=>s.time>=now-5);
  $("spikeCount").textContent=`${state.spikes.length} spikes / 5 s`;
  const canvas=$("rasterCanvas"),ctx=canvas.getContext("2d"),w=canvas.width,h=canvas.height;ctx.clearRect(0,0,w,h);ctx.fillStyle="#07110e";ctx.fillRect(0,0,w,h);
  ctx.strokeStyle="rgba(255,255,255,.06)"; for(let x=0;x<w;x+=w/5){ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,h);ctx.stroke()}
  const colors={dnp:"#79f0b0",dna:"#ff8c70",lc4:"#6fd4d0",other:"#668078"};
  for(const s of state.spikes){const x=w-(now-s.time)/5*w;let y=10;try{y=8+Number(BigInt(s.id)%BigInt(h-16))}catch{}ctx.fillStyle=colors[s.kind];ctx.fillRect(x,y,2,s.kind==="other"?2:4)}
}

let liveTimer;
async function patchEnvironment(field, value) {
  if (!state.runId || !["running","paused"].includes($("stateChip").classList[1])) return;
  clearTimeout(liveTimer);
  liveTimer=setTimeout(async()=>{try{await request(`/api/runs/${state.runId}/environment`,{method:"PATCH",body:JSON.stringify({[field]:value})});addEvent(state.latest?.time_s||0,`${field} changed to ${value}`)}catch(error){toast(error.message,true)}},180);
}

function wireControls() {
  $("startButton").onclick=startRun; $("stopButton").onclick=()=>lifecycle("stop"); $("pauseButton").onclick=()=>lifecycle($("stateChip").classList.contains("paused")?"resume":"pause");
  $("resetButton").onclick=()=>{document.querySelectorAll("input[type=range]").forEach(x=>{x.value=x.defaultValue;x.dispatchEvent(new Event("input"))});$("seed").value=7;};
  const bindings=[
    ["duration","durationOut",null], ["odor","odorOut","odor_intensity"], ["temperature","tempOut","temperature_c"], ["threatSize","threatSizeOut","threat_size_deg"], ["threatSpeed","threatSpeedOut","threat_speed_mm_s"], ["odorX","odorXOut","odor_x_mm"]
  ];
  bindings.forEach(([input,out,field])=>$(input).addEventListener("input",()=>{const n=Number($(input).value);$(out).value=["odor","temperature"].includes(input)?n.toFixed(input==="odor"?2:1):n;if(field)patchEnvironment(field,n)}));
  $("trajectory").addEventListener("change",()=>patchEnvironment("threat_trajectory",$("trajectory").value));
  $("offlineButton").onclick=startOffline;
}

async function startOffline(){try{const result=await request("/api/offline-jobs",{method:"POST",body:JSON.stringify({duration_ms:Number($("offlineDuration").value),seed:Number($("seed").value)})});$("offlineStatus").textContent="Loading complete v783 brain…";pollOffline(result.job_id)}catch(error){toast(error.message,true)}}
async function pollOffline(id){try{const job=await request(`/api/offline-jobs/${id}`);const d=job.details||{};$("offlineProgress").style.width=`${(d.progress||0)*100}%`;$("offlineStatus").textContent=d.message||`${job.state} · ${d.wall_seconds?d.wall_seconds.toFixed(1)+" s":"offline neural experiment"}`;if(["initializing","running"].includes(job.state))setTimeout(()=>pollOffline(id),1000);else toast(`Offline job ${job.state}.`,job.state==="error")}catch(error){toast(error.message,true)}}

wireControls(); renderRegions({}); setRunState("idle"); loadCapabilities();
