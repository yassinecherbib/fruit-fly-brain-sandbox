/* Render the pinned MuJoCo meshes and recorded world poses. No motor animation. */
class FlyArena3D {
  constructor(canvas, status, fps) {
    this.canvas = canvas; this.status = status; this.fps = fps;
    this.yaw = -.85; this.pitch = .52; this.distance = 11; this.follow = true;
    this.target = [0, 0, .8]; this.frame = null; this.lastArrival = 0;
    this.draws = 0; this.fpsStart = performance.now(); this.previousArrival = 0;
    this.gl = canvas.getContext("webgl", {antialias: true, alpha: false, preserveDrawingBuffer: true});
    if (!this.gl) { status.textContent = "3D unavailable: enable browser graphics acceleration."; return; }
    this.initialize();
    let pointer = null;
    canvas.addEventListener("pointerdown", (e) => { pointer = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
    canvas.addEventListener("pointermove", (e) => {
      if (!pointer) return;
      this.yaw -= (e.clientX - pointer[0]) * .008;
      this.pitch = Math.max(.06, Math.min(1.55, this.pitch + (e.clientY - pointer[1]) * .006));
      pointer = [e.clientX, e.clientY];
    });
    canvas.addEventListener("pointerup", () => { pointer = null; });
    canvas.addEventListener("pointercancel", () => { pointer = null; });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault(); this.distance = Math.max(4, Math.min(100, this.distance * Math.exp(e.deltaY * .001)));
    }, {passive: false});
    canvas.addEventListener("keydown", (e) => {
      const actions = {ArrowLeft: () => this.yaw -= .12, ArrowRight: () => this.yaw += .12,
        ArrowUp: () => this.pitch = Math.min(1.55, this.pitch + .1), ArrowDown: () => this.pitch = Math.max(.06, this.pitch - .1),
        "+": () => this.distance = Math.max(4, this.distance * .9), "-": () => this.distance = Math.min(100, this.distance * 1.1)};
      if (actions[e.key]) { e.preventDefault(); actions[e.key](); }
    });
    canvas.addEventListener("webglcontextlost", (e) => { e.preventDefault(); this.lost = true; status.textContent = "Graphics paused. Reload to restore the 3D view."; });
    this.load();
  }

  initialize() {
    const gl = this.gl;
    const shader = (type, source) => {
      const s = gl.createShader(type); gl.shaderSource(s, source); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const program = gl.createProgram();
    gl.attachShader(program, shader(gl.VERTEX_SHADER, `
      attribute vec3 position; attribute vec3 normal;
      uniform mat4 model; uniform mat4 view; uniform mat4 projection;
      varying vec3 n; varying vec3 world;
      void main() { vec4 p = model * vec4(position, 1.); world = p.xyz;
        n = mat3(model) * normal; gl_Position = projection * view * p; }`));
    gl.attachShader(program, shader(gl.FRAGMENT_SHADER, `
      precision mediump float; varying vec3 n; varying vec3 world; uniform vec4 color;
      void main() { vec3 N = normalize(n); float light = .42 + .58 * max(0., dot(N, normalize(vec3(-.3, -.5, 1.))));
        vec3 rgb = color.rgb * light; float fog = smoothstep(35., 110., length(world.xy));
        gl_FragColor = vec4(mix(rgb, vec3(.027,.063,.055),fog),color.a); }`));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    gl.useProgram(program); this.program = program;
    this.uniform = Object.fromEntries(["model", "view", "projection", "color"].map(k => [k, gl.getUniformLocation(program, k)]));
    this.position = gl.getAttribLocation(program, "position"); this.normal = gl.getAttribLocation(program, "normal");
    gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    this.identity = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
    const grid = [];
    for (let v = -100; v <= 100; v += 2) grid.push(v,-100,0, v,100,0, -100,v,0, 100,v,0);
    this.grid = this.mesh(grid, [], gl.LINES);
    const verts = [], faces = [];
    for (let row = 0; row <= 16; row++) for (let col = 0; col <= 24; col++) {
      const p = row/16*Math.PI, a = col/24*2*Math.PI;
      verts.push(Math.sin(p)*Math.cos(a), Math.sin(p)*Math.sin(a), Math.cos(p));
      if (row < 16 && col < 24) { const i = row*25+col; faces.push(i,i+25,i+1, i+1,i+25,i+26); }
    }
    this.sphere = this.mesh(verts, faces);
    const disk = [0,0,0], indices = [];
    for (let i = 0; i <= 64; i++) { disk.push(Math.cos(i/64*2*Math.PI),Math.sin(i/64*2*Math.PI),0); if(i < 64) indices.push(0,i+1,i+2); }
    this.disk = this.mesh(disk, indices);
  }

  mesh(vertices, faces, mode = this.gl.TRIANGLES) {
    const gl = this.gl;
    const wide = faces.some(index => index > 65535);
    let expanded = false;
    if (wide && !gl.getExtension("OES_element_index_uint")) {
      vertices = faces.flatMap(index => vertices.slice(index*3,index*3+3)); faces = []; expanded = true;
    }
    const v = new Float32Array(vertices), normals = new Float32Array(v.length);
    const indices = faces.length ? (wide ? new Uint32Array(faces) : new Uint16Array(faces)) : null;
    if (indices) for (let i = 0; i < indices.length; i += 3) {
      const a = indices[i]*3, b = indices[i+1]*3, c = indices[i+2]*3;
      const u = [v[b]-v[a],v[b+1]-v[a+1],v[b+2]-v[a+2]], w = [v[c]-v[a],v[c+1]-v[a+1],v[c+2]-v[a+2]];
      const n = [u[1]*w[2]-u[2]*w[1],u[2]*w[0]-u[0]*w[2],u[0]*w[1]-u[1]*w[0]];
      for (const j of [a,b,c]) for (let k = 0; k < 3; k++) normals[j+k] += n[k];
    }
    if (expanded) for (let i = 0; i < v.length; i += 9) {
      const u=[v[i+3]-v[i],v[i+4]-v[i+1],v[i+5]-v[i+2]], w=[v[i+6]-v[i],v[i+7]-v[i+1],v[i+8]-v[i+2]];
      const n=[u[1]*w[2]-u[2]*w[1],u[2]*w[0]-u[0]*w[2],u[0]*w[1]-u[1]*w[0]];
      for (const j of [i,i+3,i+6]) normals.set(n,j);
    }
    for (let i = 0; i < normals.length; i += 3) {
      const length = Math.hypot(...normals.subarray(i,i+3));
      if(length) for(let k=0;k<3;k++) normals[i+k] /= length; else normals[i+2] = 1;
    }
    const buffer = (data, kind) => { const b = gl.createBuffer(); gl.bindBuffer(kind,b); gl.bufferData(kind,data,gl.STATIC_DRAW); return b; };
    return {vertices: buffer(v,gl.ARRAY_BUFFER), normals: buffer(normals,gl.ARRAY_BUFFER),
      indices: indices ? buffer(indices,gl.ELEMENT_ARRAY_BUFFER) : null, indexType: wide ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT, count: indices ? indices.length : v.length/3, mode};
  }

  async load(modelId = "flygym-2.1-mujoco-geometry-v1") {
    const requestId = this.modelRequest = (this.modelRequest || 0) + 1;
    this.desiredModel = modelId;
    try {
      this.loadingModel = modelId;
      const flight = modelId === "flybody-d015e9b-flight-geometry-v1";
      if (!flight && modelId !== "flygym-2.1-mujoco-geometry-v1") throw new Error("Unknown geometry identity");
      const response = await fetch(flight ? "/api/flight-model" : "/static/fly-model.json"); if(!response.ok) throw new Error("Mesh download failed");
      const model = await response.json();
      if (model.version !== modelId) throw new Error("Geometry identity mismatch");
      if (this.desiredModel !== modelId || this.modelRequest !== requestId) return;
      if (this.meshes) for (const mesh of Object.values(this.meshes)) {
        this.gl.deleteBuffer(mesh.vertices); this.gl.deleteBuffer(mesh.normals);
        if (mesh.indices) this.gl.deleteBuffer(mesh.indices);
      }
      this.model = model;
      this.meshes = Object.fromEntries(Object.entries(model.meshes).map(([key,m]) => [key,this.mesh(m.vertices.flat(),m.faces.flat())]));
      this.initialBody = model.initial_body; this.status.textContent = flight ? "Ready · real flybody wing geometry" : "Ready · real FlyGym geometry";
      this.loadingModel = null;
      for(const id of ["viewOblique", "viewTop", "viewOverview"]) document.getElementById(id).disabled = false;
      this.fpsStart = performance.now(); this.draws = 0;
      if (!this.animating) { this.animating = true; this.tick(performance.now()); }
    } catch (e) {
      if (this.modelRequest !== requestId) return;
      this.loadingModel = null; this.status.textContent = `3D view could not load: ${e.message}. Reload to retry.`;
    }
  }

  update(frame) {
    this.frame = frame; this.previousArrival = this.lastArrival; this.lastArrival = performance.now();
    const modelId = frame.body?.geometry_model || "flygym-2.1-mujoco-geometry-v1";
    if (this.desiredModel !== modelId) {
      this.desiredModel = modelId;
      this.modelRequest = (this.modelRequest || 0) + 1;
      this.loadingModel = null;
    }
    if (this.model?.version !== modelId && this.loadingModel !== modelId) this.load(modelId);
    if(this.previousArrival) this.updateHz = 1000 / Math.max(1,this.lastArrival-this.previousArrival);
  }

  preset(name) {
    if(name === "top") { this.pitch = 1.55; this.distance = 16; }
    if(name === "oblique") { this.pitch = .52; this.yaw = -.85; this.distance = 11; }
    if(name === "overview") { this.pitch = .85; this.distance = 65; }
  }

  transform(x,y,z,s=1) { return new Float32Array([s,0,0,0, 0,s,0,0, 0,0,s,0, x,y,z,1]); }

  draw(mesh, matrix, color) {
    const gl = this.gl;
    gl.uniformMatrix4fv(this.uniform.model,false,matrix); gl.uniform4fv(this.uniform.color,color);
    gl.bindBuffer(gl.ARRAY_BUFFER,mesh.vertices); gl.vertexAttribPointer(this.position,3,gl.FLOAT,false,0,0); gl.enableVertexAttribArray(this.position);
    gl.bindBuffer(gl.ARRAY_BUFFER,mesh.normals); gl.vertexAttribPointer(this.normal,3,gl.FLOAT,false,0,0); gl.enableVertexAttribArray(this.normal);
    if(mesh.indices) { gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,mesh.indices); gl.drawElements(mesh.mode,mesh.count,mesh.indexType,0); }
    else gl.drawArrays(mesh.mode,0,mesh.count);
  }

  tick(now) {
    if(this.lost) return;
    const gl = this.gl, canvas = this.canvas;
    const pixelRatio = Math.min(1.5,devicePixelRatio || 1), rect = canvas.getBoundingClientRect();
    const width = Math.round(rect.width*pixelRatio), height = Math.round(rect.height*pixelRatio);
    if(canvas.width !== width || canvas.height !== height) { canvas.width=width; canvas.height=height; }
    gl.viewport(0,0,width,height); gl.clearColor(.027,.063,.055,1); gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    const body = this.frame?.body || this.initialBody, env = this.frame?.environment || this.previewEnvironment;
    if(this.follow && body) this.target = [body.x_mm,body.y_mm,body.z_mm];
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch), cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
    const eye = this.target.map((v,i) => v + this.distance * [cp*cy,cp*sy,sp][i]);
    const z = [cp*cy,cp*sy,sp], x = [-sy,cy,0], y = [-sp*cy,-sp*sy,cp];
    const dot = (a,b) => a.reduce((s,v,i)=>s+v*b[i],0);
    const view = new Float32Array([x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0, -dot(x,eye),-dot(y,eye),-dot(z,eye),1]);
    const f = 1/Math.tan(.55), near=.05, far=250, aspect=width/Math.max(1,height);
    const projection = new Float32Array([f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)/(near-far),-1, 0,0,2*far*near/(near-far),0]);
    gl.uniformMatrix4fv(this.uniform.view,false,view); gl.uniformMatrix4fv(this.uniform.projection,false,projection);
    this.draw(this.disk,this.transform(0,0,-.02,120),[.034,.085,.069,1]);
    this.draw(this.grid,this.identity,[.11,.20,.16,1]);
    if(env) {
      gl.depthMask(false);
      for(let ring=4;ring>0;ring--) this.draw(this.disk,this.transform(env.odor_x_mm,env.odor_y_mm,.02,env.odor_radius_mm*ring/4),[.43,.83,.82,.055*env.odor_intensity]);
      gl.depthMask(true);
      this.draw(this.sphere,this.transform(env.odor_x_mm,env.odor_y_mm,.2,.2),[.43,.83,.82,1]);
      const radius = Math.max(.25,Math.min(3,.25+env.threat_size_deg/30));
      this.draw(this.sphere,this.transform(env.threat_x_mm,env.threat_y_mm,2,radius),[1,.55,.44,1]);
    }
    const poses = body?.geometry_poses;
    if(poses?.length === this.model.geoms.length && (body.geometry_model || "flygym-2.1-mujoco-geometry-v1") === this.model.version) {
      this.model.geoms.forEach((geom,i) => {
        const p=poses[i], r=p.slice(3);
        const matrix=new Float32Array([r[0],r[3],r[6],0, r[1],r[4],r[7],0, r[2],r[5],r[8],0, p[0],p[1],p[2],1]);
        const color=geom.color.map((v,i)=>i<3 ? .15+v*.65 : 1);
        this.draw(this.meshes[geom.mesh],matrix,color);
      });
    }
    this.draws++;
    if(now-this.fpsStart>1000) {
      this.fps.textContent=`${(this.draws*1000/(now-this.fpsStart)).toFixed(0)} fps`;
      this.fpsStart=now; this.draws=0;
      if(this.frame) {
        const age=(now-this.lastArrival)/1000;
        this.status.textContent=!poses?.length ? "Recorded frame has no 3D pose" :
          env?.threat_caught ? "Threat contact · recorded stimulus event" :
          ["completed","stopped","paused","error"].includes(this.sourceState) ? `${this.sourceState} · last measured pose` :
          age>2 ? `Waiting for simulation · ${age.toFixed(0)} s since update` :
          `${body.geometry_model?.startsWith("flybody-") ? "Measured flight physics pose · stability unqualified" : this.frame.motor?.gait === "stand" ? "Standing · no walking command" : "Measured walking pose"} · ${(this.updateHz || 0).toFixed(1)} updates/s`;
      }
    }
    requestAnimationFrame(t=>this.tick(t));
  }
}
