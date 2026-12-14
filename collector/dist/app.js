import {wav, zip} from "./formats.mjs";

const $ = id => document.getElementById(id);
const status = message => { $("status").textContent = message; };
const newCode = () => Array.from(crypto.getRandomValues(new Uint8Array(4)), x => x.toString(16).padStart(2,"0")).join("");
const prompts = [
  ["wake", "ವಾಯ್ಸ್ ಕೃಷಿ", "VoiceKrishi"],
  ["start", "ನೀರನ್ನ ಬಿಡು", "Neeranna bidu"],
  ["stop", "ನೀರನ್ನು ನಿಲ್ಲಿಸು", "Neerannu nillisu"],
  ["unknown", "ನೀರನ್ನು ತಗೋ", "Neerannu tago"],
  ["unknown", "ಇವತ್ತು ಮಳೆ ಬಂದಿದೆ", "Ivattu male bandide"]
];
let queue = [], takes = [], metadata, draft, active, file, reviewURL;
try { $("speaker").value = localStorage.getItem("vk-speaker") || newCode(); } catch { $("speaker").value = newCode(); }
$("newCode").onclick = () => { $("speaker").value = newCode(); };
function screen(id) {
  for (const name of ["setup","studio","done"]) $(name).hidden = name !== id;
  status(""); window.scrollTo(0,0);
}
function renderPrompt() {
  const p = queue[takes.length];
  $("progress").textContent = "Take " + (takes.length+1) + " of " + queue.length;
  $("bar").value = takes.length; $("bar").max = queue.length;
  $("kn").textContent = p[1]; $("roman").textContent = p[2];
  $("record").hidden = false; $("record").disabled = false; $("record").textContent = "Record";
  $("review").hidden = true; $("finish").hidden = !takes.length;
  $("player").removeAttribute("src");
  if (reviewURL) URL.revokeObjectURL(reviewURL);
  reviewURL = null; draft = null;
}
$("setupForm").onsubmit = e => {
  e.preventDefault();
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia || !window.AudioContext) {
    status("Open the HTTPS link in Safari or Chrome to use your microphone."); return;
  }
  const speaker = $("speaker").value.trim().toLowerCase();
  try { localStorage.setItem("vk-speaker",speaker); } catch {}
  metadata = {schema:1, speaker, session:crypto.randomUUID(), consent:"voicekrishi-research-v1",
    created_at:new Date().toISOString(), mic_reported:$("mic").value, environment:$("scene").value};
  takes = []; queue = [...prompts.slice(0,3),...prompts];
  for (let i=queue.length-1; i>0; i--) {
    const j = Math.floor(Math.random()*(i+1)); [queue[i],queue[j]] = [queue[j],queue[i]];
  }
  screen("studio"); renderPrompt();
  status("Keep this page open until you share or download your recordings.");
};

async function release(recording) {
  clearTimeout(recording.timer);
  recording.source?.disconnect();
  recording.node?.disconnect();
  for (const track of recording.stream?.getTracks() || []) track.stop();
  if (recording.ctx && recording.ctx.state !== "closed") await recording.ctx.close();
}

async function stopRecording() {
  const r = active;
  if (!r || !r.ready) return;
  r.ready = false; $("record").disabled = true;
  active = null;
  await release(r);
  const duration = r.chunks.reduce((n,a)=>n+a.length,0)/r.rate;
  if (duration < 0.25) { renderPrompt(); status("That take was too short. Please try again."); return; }
  const bytes = wav(r.chunks,r.rate), p = queue[takes.length];
  draft = {bytes, record:{name:"take-" + String(takes.length+1).padStart(2,"0") + ".wav",
    label:p[0], prompt:p[1], transliteration:p[2], sample_rate:r.rate, seconds:duration}};
  reviewURL = URL.createObjectURL(new Blob([bytes],{type:"audio/wav"}));
  $("player").src = reviewURL; $("record").hidden = true; $("review").hidden = false;
  status("Listen to your take, then keep it or try again.");
}
$("record").onclick = async () => {
  if (active) { await stopRecording(); return; }
  $("record").disabled = true; $("finish").hidden = true;
  status("Opening microphone…");
  const r = {chunks:[]}; active = r;
  try {
    r.ctx = new AudioContext();
    await r.ctx.resume();
    r.stream = await navigator.mediaDevices.getUserMedia({audio:{channelCount:1},video:false});
    await r.ctx.audioWorklet.addModule("capture.js");
    r.rate = r.ctx.sampleRate;
    r.node = new AudioWorkletNode(r.ctx,"clip-capture",{channelCount:1,channelCountMode:"explicit"});
    r.source = r.ctx.createMediaStreamSource(r.stream);
    r.node.port.onmessage = e => { if (active === r) r.chunks.push(e.data); };
    r.source.connect(r.node); r.node.connect(r.ctx.destination);
    r.ready = true;
    r.stream.getAudioTracks()[0].onended = () => { if (active === r) stopRecording(); };
    $("record").disabled = false; $("record").textContent = "Stop recording";
    status("Recording now. Speak the phrase above.");
    r.timer = setTimeout(stopRecording,4000);
  } catch (e) {
    active = null; await release(r); renderPrompt();
    status(e.name === "NotAllowedError" ? "Microphone access was denied. Allow the mic for this site and try again." :
      "Could not open the microphone. Try opening this page in Safari or Chrome.");
  }
};
$("retry").onclick = () => { renderPrompt(); $("record").click(); };
$("keep").onclick = () => {
  if (!draft) return;
  takes.push(draft);
  if (takes.length === queue.length) finish(); else { renderPrompt(); status("Take saved for this session."); }
};
function finish() {
  if (!takes.length || active) return;
  const manifest = {...metadata, clips:takes.map(t=>t.record)};
  const blob = zip([...takes.map(t=>({name:t.record.name,bytes:t.bytes})),
    {name:"manifest.json",bytes:new TextEncoder().encode(JSON.stringify(manifest,null,2))}]);
  file = new File([blob],"VoiceKrishi-" + metadata.speaker + "-" + metadata.session + ".zip",{type:"application/zip"});
  screen("done");
  $("summary").textContent = takes.length + " takes saved in one ZIP. Your speaker code is " + metadata.speaker + ".";
  $("share").hidden = !navigator.canShare?.({files:[file]});
}
$("finish").onclick = finish;
$("share").onclick = async () => {
  try { await navigator.share({files:[file],title:"VoiceKrishi recordings"}); status("Check the conversation to confirm delivery."); }
  catch (e) { status(e.name === "AbortError" ? "Sharing cancelled. Your ZIP is still available here." : "Use Download ZIP and send it as an attachment."); }
};
$("download").onclick = () => {
  const url = URL.createObjectURL(file), a = document.createElement("a");
  a.href = url; a.download = file.name; a.click(); setTimeout(()=>URL.revokeObjectURL(url),60000);
  status("Send the downloaded ZIP to Hitesh as a document.");
};
$("restart").onclick = () => {
  if (!confirm("Start a fresh session? Save or send this ZIP first.")) return;
  file = null; takes = []; $("consent").checked = false; screen("setup");
};
window.addEventListener("beforeunload",e=>{ if(takes.length && !file){e.preventDefault();e.returnValue = "";} });
