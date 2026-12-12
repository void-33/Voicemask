from __future__ import annotations

import asyncio
import json
import secrets
import threading
import time
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

from ..app import RuntimeController, _MAX_UPLOAD_BYTES
from ..live import LivePipeline


_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VoiceMask</title>
<style>
:root{color-scheme:dark;font:16px system-ui,sans-serif;background:#111827;color:#f3f4f6}
body{max-width:900px;margin:2rem auto;padding:0 1rem}
section{padding:1rem;margin:1rem 0;background:#1f2937;border-radius:12px}
label{display:block;margin:.7rem 0}input[type=range],select{width:100%}
button{padding:.65rem 1rem;margin:.25rem;border:0;border-radius:8px;background:#60a5fa;color:#111827;font-weight:700}
button:disabled{opacity:.45}select,input[type=file]{padding:.4rem;background:#374151;color:#fff}
.warning{color:#fbbf24}.error{color:#fca5a5}.muted{color:#9ca3af}
.meter{height:16px;background:#374151;border-radius:8px;overflow:hidden}.bar{height:100%;width:0;background:#34d399}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:.5rem}
output{font-variant-numeric:tabular-nums}#message{white-space:pre-wrap}
</style>
</head>
<body>
<h1>VoiceMask</h1>
<p class="warning">Local prototype. Raw microphone audio is never sent to the virtual microphone; processing failures and mute produce silence.</p>
<p class="warning">Only load checkpoints you trained or trust. PyTorch checkpoints can contain executable pickle data; safe weights-only loading is attempted first.</p>
<p id="message" class="muted"></p>
<section>
  <h2>Model</h2>
  <label>Load .pt or .vcbundle <input id="model-file" type="file" accept=".pt,.vcbundle"></label>
  <label><input id="trust-check" type="checkbox"> I trained this checkpoint or otherwise trust it</label>
  <button id="load-model">Load model</button>
  <p>Model: <output id="model-name">none</output> <span id="model-arch"></span></p>
</section>
<section>
  <h2>Microphone and voice</h2>
  <label>Physical microphone<select id="microphone"></select></label>
  <label>Anonymized voice<select id="voice"></select></label>
  <p id="enrollment" class="warning">Voice enrollment is required before unmuting. Unenrolled voices have not passed the source-similarity test.</p>
  <button id="enroll">Record 20 seconds and enroll</button>
</section>
<section>
  <h2>Live pipeline</h2>
  <button id="start">Start</button><button id="stop">Stop</button>
  <label><input id="muted" type="checkbox" checked> Mute virtual microphone</label>
  <p>Status: <output id="state">idle</output> <span id="error" class="error"></span></p>
  <div class="grid">
    <p>Block <output id="block-ms">0</output> ms</p><p>p50 <output id="p50">0</output> ms</p>
    <p>p95 <output id="p95">0</output> ms</p><p>max <output id="max">0</output> ms</p>
    <p>RTF <output id="rtf">0</output></p><p>Underruns <output id="underruns">0</output></p>
    <p>Input drops <output id="input-drops">0</output></p><p>Output drops <output id="output-drops">0</output></p>
  </div>
</section>
<section>
  <h2>Input</h2>
  <label><input id="gate-enabled" type="checkbox" checked> Enable absolute input noise gate</label>
  <label>Gate threshold <output id="threshold-label"></output>
    <input id="threshold" type="range" min="-80" max="-6" step="0.5"></label>
  <button id="calibrate">Calibrate quiet floor (3 seconds)</button>
  <p id="calibration" class="muted"></p>
  <label>Input gain <output id="input-gain-label"></output>
    <input id="input-gain" type="range" min="-30" max="24" step="1"></label>
  <p>Input RMS <output id="input-rms">−120</output> dBFS · peak <output id="input-peak">−120</output> dBFS · gate <output id="gate-state">closed</output></p>
  <div class="meter"><div id="input-bar" class="bar"></div></div>
</section>
<section>
  <h2>Anonymized output</h2>
  <label><input id="model-gate" type="checkbox" checked> Model output gate</label>
  <label>Output target gain <output id="output-gain-label"></output>
    <input id="output-gain" type="range" min="-30" max="12" step="1"></label>
  <p>Output RMS <output id="output-rms">−120</output> dBFS · peak <output id="output-peak">−120</output> dBFS · limiter ceiling −1 dBFS</p>
  <div class="meter"><div id="output-bar" class="bar"></div></div>
  <p class="muted">Output target is fixed gain, not automatic loudness normalization.</p>
</section>
<script>
const token="__TOKEN__";const $=id=>document.getElementById(id);
function msg(text,error=false){$('message').textContent=text;$('message').className=error?'error':'muted';}
async function post(path,data,headers={}){const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json','X-VoiceMask-Token':token,...headers},body:data===undefined?undefined:JSON.stringify(data)});if(!r.ok)throw new Error((await r.text()).slice(0,2000));return r.json();}
function db(v){return Number(v).toFixed(1);}
function bar(id,v){$(id).style.width=`${Math.max(0,Math.min(100,(Number(v)+60)/60*100))}%`;}
async function refresh(){try{const r=await fetch('/api/state');if(!r.ok)throw new Error(await r.text());const s=await r.json();
  $('state').textContent=s.state;$('error').textContent=s.error||'';$('model-name').textContent=s.model_name||'none';$('model-arch').textContent=s.model_arch?`(${s.model_arch})`:'';
  $('enrollment').textContent=s.enrollment_status;  $('microphone').innerHTML='';for(const name of s.microphones){const o=document.createElement('option');o.value=name;o.textContent=name;o.selected=name===s.selected_mic;$('microphone').append(o);}$('microphone').disabled=s.state==='running'||s.state==='starting';
  $('voice').innerHTML='';for(let i=0;i<s.voice_labels.length;i++){const o=document.createElement('option');o.value=i;o.textContent=s.voice_labels[i];o.selected=i===s.selected_voice;$('voice').append(o);} $('voice').disabled=!s.voice_count||s.state==='running'||s.state==='starting';
  $('muted').checked=s.muted;$('gate-enabled').checked=s.gate_enabled;$('model-gate').checked=s.model_output_gate;
  $('threshold').value=s.gate_threshold_dbfs;$('threshold-label').textContent=`${db(s.gate_threshold_dbfs)} dBFS`;$('input-gain').value=s.input_gain_db;$('input-gain-label').textContent=`${db(s.input_gain_db)} dB`;
  $('output-gain').value=s.output_gain_db;$('output-gain-label').textContent=`${db(s.output_gain_db)} dB`;$('calibration').textContent=s.calibration_status;
  $('input-rms').textContent=db(s.input_rms_dbfs);$('input-peak').textContent=db(s.input_peak_dbfs);$('output-rms').textContent=db(s.output_rms_dbfs);$('output-peak').textContent=db(s.output_peak_dbfs);$('gate-state').textContent=s.gate_open?'open':'closed';
  bar('input-bar',s.input_rms_dbfs);bar('output-bar',s.output_rms_dbfs);
  for(const [id,key] of [['block-ms','block_ms'],['p50','p50_ms'],['p95','p95_ms'],['max','max_ms'],['rtf','rtf'],['underruns','underruns'],['input-drops','input_dropped_blocks'],['output-drops','output_dropped_blocks']])$(id).textContent=db(s[key]);
  $('start').disabled=!s.model_name||s.state==='starting'||s.state==='running'||s.state==='stopping';$('stop').disabled=s.state!=='running'&&s.state!=='starting';
  $('enroll').disabled=!s.model_name||s.state!=='running'||s.enrollment_status.startsWith('recording')||s.enrollment_status.startsWith('processing');
}catch(e){msg(e.message,true);}}
$('load-model').onclick=async()=>{const f=$('model-file').files[0];if(!f){msg('Choose a model file first.',true);return;}if(f.name.toLowerCase().endsWith('.pt')&&!$('trust-check').checked){msg('Confirm the trust warning before loading a .pt file.',true);return;}msg('Loading and validating model…');
 try{const q=new URLSearchParams({filename:f.name,trust:$('trust-check').checked?'true':'false'});const r=await fetch('/api/model?'+q,{method:'POST',headers:{'X-VoiceMask-Token':token,'Origin':location.origin,'Content-Type':'application/octet-stream'},body:f});if(!r.ok)throw new Error((await r.text()).slice(0,2000));msg('Model loaded. Enroll your voice before unmuting.');await refresh();}catch(e){msg(e.message,true);}};
$('start').onclick=async()=>{try{await post('/api/start');msg('VoiceMask started. It remains muted until voice enrollment is complete.');}catch(e){msg(e.message,true);}await refresh();};
$('stop').onclick=async()=>{try{await post('/api/stop');msg('VoiceMask stopped and virtual devices cleaned up.');}catch(e){msg(e.message,true);}await refresh();};
$('microphone').onchange=async e=>{try{await post('/api/microphone',{source:e.target.value});}catch(x){msg(x.message,true);}await refresh();};
$('voice').onchange=async e=>{try{await post('/api/voice',{voice:Number(e.target.value)});}catch(x){msg(x.message,true);}await refresh();};
$('enroll').onclick=async()=>{try{await post('/api/enroll');msg('Recording about 20 seconds. Speak naturally; the virtual microphone is muted during enrollment.');}catch(e){msg(e.message,true);}await refresh();};
$('muted').onchange=async e=>{try{await post('/api/settings',{muted:e.target.checked});}catch(x){msg(x.message,true);}await refresh();};
$('gate-enabled').onchange=e=>post('/api/settings',{gate_enabled:e.target.checked}).catch(x=>msg(x.message,true));
$('model-gate').onchange=e=>post('/api/settings',{model_output_gate:e.target.checked}).catch(x=>msg(x.message,true));
$('threshold').oninput=e=>$('threshold-label').textContent=`${e.target.value} dBFS`;
$('threshold').onchange=e=>post('/api/settings',{gate_threshold_dbfs:Number(e.target.value)}).catch(x=>msg(x.message,true));
$('input-gain').oninput=e=>$('input-gain-label').textContent=`${e.target.value} dB`;
$('input-gain').onchange=e=>post('/api/settings',{input_gain_db:Number(e.target.value)}).catch(x=>msg(x.message,true));
$('output-gain').oninput=e=>$('output-gain-label').textContent=`${e.target.value} dB`;
$('output-gain').onchange=e=>post('/api/settings',{output_gain_db:Number(e.target.value)}).catch(x=>msg(x.message,true));
$('calibrate').onclick=async()=>{try{await post('/api/calibrate');msg('Stay quiet while the 3-second calibration runs.');}catch(e){msg(e.message,true);}};
setInterval(refresh,500);refresh();
</script>
</body>
</html>"""


class ControlServer:
    def __init__(self, controller: RuntimeController | LivePipeline, port: int = 8765) -> None:
        if not 1 <= port <= 65535:
            raise ValueError("UI port must be between 1 and 65535")
        self.controller = controller
        self.port = port
        self.token = secrets.token_urlsafe(32)
        self.origin = f"http://127.0.0.1:{port}"
        self.app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
        self.app.middleware("http")(self._validate_request)
        self.app.add_api_route("/", self._page, methods=["GET"], response_class=HTMLResponse)
        self.app.add_api_route("/api/state", self._state, methods=["GET"])
        self.app.add_api_route("/api/model", self._load_model, methods=["POST"])
        self.app.add_api_route("/api/microphone", self._microphone, methods=["POST"])
        self.app.add_api_route("/api/voice", self._voice, methods=["POST"])
        self.app.add_api_route("/api/start", self._start, methods=["POST"])
        self.app.add_api_route("/api/stop", self._stop, methods=["POST"])
        self.app.add_api_route("/api/enroll", self._enroll, methods=["POST"])
        self.app.add_api_route("/api/settings", self._settings, methods=["POST"])
        self.app.add_api_route("/api/calibrate", self._calibrate, methods=["POST"])
        self.config = uvicorn.Config(
            self.app,
            host="127.0.0.1",
            port=port,
            log_level="warning",
            access_log=False,
        )
        self.server = uvicorn.Server(self.config)
        self.thread = threading.Thread(target=self.server.run, name="voicemask-ui", daemon=True)

    async def _validate_request(self, request: Request, call_next: Any) -> Any:
        if request.headers.get("host", "").lower() != f"127.0.0.1:{self.port}":
            return JSONResponse({"detail": "Invalid Host header"}, status_code=403)
        origin = request.headers.get("origin")
        if origin is not None and origin != self.origin:
            return JSONResponse({"detail": "Invalid Origin header"}, status_code=403)
        if request.method not in {"GET", "HEAD"}:
            if origin != self.origin:
                return JSONResponse({"detail": "Origin header is required"}, status_code=403)
            if not secrets.compare_digest(
                request.headers.get("x-voicemask-token", ""),
                self.token,
            ):
                return JSONResponse({"detail": "Invalid per-launch token"}, status_code=403)
        return await call_next(request)

    async def _page(self) -> HTMLResponse:
        return HTMLResponse(_PAGE.replace("__TOKEN__", self.token))

    async def _state(self) -> dict[str, Any]:
        try:
            if isinstance(self.controller, LivePipeline):
                state = self.controller.control_state()
                state.update({
                    "state": "running",
                    "error": "",
                    "model_name": self.controller.bundle.manifest["name"],
                    "model_arch": self.controller.bundle.manifest["arch"],
                    "selected_mic": self.controller.input_name,
                    "selected_voice": self.controller.voice_index,
                    "microphones": [],
                    "voice_count": 0,
                    "voice_labels": [],
                    "enrollment_status": "CLI run: enrollment is managed in `voicemask ui`",
                })
                return state
            return self.controller.control_state()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    async def _load_model(self, request: Request) -> dict[str, str]:
        if not isinstance(self.controller, RuntimeController):
            raise HTTPException(status_code=409, detail="Use `voicemask ui` to load models from the web app")
        filename = request.query_params.get("filename", "")
        trust = request.query_params.get("trust") == "true"
        basename = Path(filename).name
        suffix = Path(basename).suffix.lower()
        if suffix not in {".pt", ".vcbundle"}:
            raise HTTPException(status_code=400, detail="Choose a .pt checkpoint or .vcbundle file")
        if suffix == ".pt" and not trust:
            raise HTTPException(status_code=400, detail="Confirm only load checkpoints you trained or trust")
        temporary = self.controller.cache_dir / f".upload-{secrets.token_hex(16)}"
        total = 0
        try:
            with temporary.open("xb") as file:
                async for chunk in request.stream():
                    total += len(chunk)
                    if total > _MAX_UPLOAD_BYTES:
                        raise HTTPException(status_code=413, detail="Model upload exceeds 2 GiB")
                    file.write(chunk)
            if total == 0:
                raise HTTPException(status_code=400, detail="Uploaded model is empty")
            return await asyncio.to_thread(
                self.controller.accept_upload,
                temporary,
                basename,
                trust_unsafe_checkpoint=trust,
            )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        finally:
            temporary.unlink(missing_ok=True)

    async def _microphone(self, request: Request) -> dict[str, str]:
        if not isinstance(self.controller, RuntimeController):
            raise HTTPException(status_code=409, detail="Stop this CLI run and use `voicemask ui` to change microphones")
        values = await self._json_object(request)
        try:
            source = values.get("source")
            if not isinstance(source, str):
                raise ValueError("source must be a microphone name")
            self.controller.select_mic(source)
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"status": "updated"}

    async def _voice(self, request: Request) -> dict[str, str]:
        if not isinstance(self.controller, RuntimeController):
            raise HTTPException(status_code=409, detail="Use `voicemask ui` to select an enrolled voice")
        values = await self._json_object(request)
        try:
            voice = values.get("voice")
            if isinstance(voice, bool) or not isinstance(voice, int):
                raise ValueError("voice must be an integer index")
            self.controller.set_voice(voice)
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"status": "updated"}

    async def _start(self) -> dict[str, str]:
        if not isinstance(self.controller, RuntimeController):
            raise HTTPException(status_code=409, detail="This CLI run is already active")
        try:
            self.controller.start()
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"status": "starting"}

    async def _stop(self) -> dict[str, str]:
        try:
            self.controller.stop()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {"status": "stopped"}

    async def _enroll(self) -> dict[str, str]:
        if not isinstance(self.controller, RuntimeController):
            raise HTTPException(status_code=409, detail="Use `voicemask ui` for voice enrollment")
        try:
            self.controller.request_enrollment()
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"status": "recording"}

    async def _settings(self, request: Request) -> dict[str, str]:
        values = await self._json_object(request)
        try:
            self.controller.update_controls(values)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"status": "updated"}

    async def _calibrate(self) -> dict[str, str]:
        try:
            self.controller.request_gate_calibration()
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"status": "calibration started"}

    @staticmethod
    async def _json_object(request: Request) -> dict[str, Any]:
        try:
            values = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(values, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")
        return values

    def start(self) -> None:
        if self.thread.is_alive():
            return
        self.thread.start()
        deadline = time.monotonic() + 5.0
        while not self.server.started and self.thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not self.server.started:
            self.server.should_exit = True
            raise RuntimeError(f"VoiceMask control UI could not start on {self.origin}")

    def stop(self) -> None:
        self.server.should_exit = True
        if self.thread.is_alive():
            self.thread.join(timeout=5.0)
