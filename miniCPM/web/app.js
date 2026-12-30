import { visualizer } from './orb.js';

const $ = id => document.getElementById(id);
const modes = [...document.querySelectorAll('nav button')];
const pulse = visualizer($('orb'));
const frame = document.createElement('canvas');
const stage = document.querySelector('.stage');
const start = $('start');
const preview = $('preview');
const stopTracks = stream => stream?.getTracks().forEach(track => track.stop());
const clock = seconds => [Math.floor(seconds/60), seconds%60].map(n => String(n).padStart(2,'0')).join(':');
const constraints = select => $(select).value ? {deviceId:{exact:$(select).value}} : {};
const micOptions = () => ({...constraints('input'), echoCancellation:true, noiseSuppression:true, channelCount:1});
const cameraOptions = () => ({...constraints('lens'), width:{ideal:1280}, height:{ideal:720}, frameRate:{ideal:24}});
const explain = error => ({
  NotAllowedError:'Access was denied or canceled. Check your browser permissions and try again.',
  NotReadableError:'The selected device is busy or unavailable.',
  NotFoundError:'No matching device was found. Check your device settings.',
  OverconstrainedError:'Choose a different device in settings.',
})[error.name] || error.message;

let gpu = {state:'checking'}, mode = 'audio', current, muted = false, silent = false;
let selecting = false, selection = 0, notice = '', finished = false;
const states = {
  ready:['GPU ready','Ready to talk','Your microphone turns on when you start.'],
  checking:['Checking GPU','Checking device',''],
  busy:['GPU in use','GPU in use','You can check your devices while the GPU is busy.'],
  loading:['Loading model','Another session is starting','One session can use the model at a time.'],
  active:['GPU active','Session in progress','End the other session to start a new one.'],
  unknown:['GPU unavailable','GPU unavailable','Check that nvidia-smi can see your GPU.'],
  missing:['Setup required','Model files missing','Check the paths in miniCPM/README.md.'],
  offline:['Disconnected','Server disconnected','Waiting for the local Basalt server.'],
  insecure:['HTTPS needed','Open this page over HTTPS','Browsers allow the microphone and camera only over HTTPS, or at 127.0.0.1 on the computer that runs Basalt.'],
};

function buttonIcon(button, icon, label) {
  button.querySelector('use').setAttribute('href','#' + icon);
  button.title = label;
  button.setAttribute('aria-label',label);
}
function render() {
  const s = current;
  const ready = gpu.state === 'ready';
  let [,title,subtitle] = states[gpu.state];
  if (finished && ready) [title,subtitle] = ['Session ended','Start another session whenever you’re ready.'];
  if (selecting) [title,subtitle] = [mode === 'camera' ? 'Opening camera' : 'Choose a screen','Allow access in your browser.'];
  else if (mode !== 'audio' && ready) [title,subtitle] = [mode === 'camera' ? 'Camera preview' : 'Screen preview','Select Voice to stop previewing.'];
  if (s) {
    if (!s.ready) [title,subtitle] = s.socket ? ['Loading MiniCPM-o','Preparing the local model and voice.'] : ['Connecting','Waiting for microphone access.'];
    else {
      title = s.sources.size ? 'Speaking' : s.responding ? 'Responding' : muted ? 'Microphone muted' : 'Listening';
      subtitle = muted ? 'Unmute to speak.' : mode !== 'audio' ? '' : s.sources.size ? 'Speak to interrupt.' : 'Full duplex · You can speak at any time.';
    }
  } else if (notice) [title,subtitle] = ['Couldn’t connect',notice];
  else if (muted && ready && mode === 'audio') subtitle = 'Your microphone will start muted.';
  if ($('headline').textContent !== title) $('headline').textContent = title;
  if ($('hint').textContent !== subtitle) $('hint').textContent = subtitle;
  start.disabled = !s && (selecting || !ready);
  start.classList.toggle('end',!!s);
  const label = !s ? 'Start session' : s.ready ? 'End session' : 'Cancel';
  if (start.title !== label) {
    buttonIcon(start,s ? 'stop' : 'wave',label);
    start.querySelector('span').textContent = label;
  }
  for (const button of modes) {
    button.setAttribute('aria-pressed',button.dataset.mode === mode);
    button.disabled = !!s;
  }
  $('devices').disabled = $('settings').disabled = !!s || selecting;
  $('metrics').hidden = !s?.ready || !$('metrics').textContent;
}

function fill(select, first, options) {
  const old = select.value;
  select.replaceChildren(new Option(first,''),...options);
  select.value = options.some(option => option.value === old) ? old : '';
}
async function health() {
  try {
    const response = await fetch('/health', {signal:AbortSignal.timeout(5000)});
    if (!response.ok) throw Error();
    gpu = await response.json();
    if (!isSecureContext) gpu.state = 'insecure';
  } catch { gpu = {state:'offline'}; }
  $('state').textContent = states[gpu.state][0];
  document.querySelector('.state').classList.toggle('ok',['ready','active'].includes(gpu.state));
  $('hardware').hidden = !gpu.name;
  document.querySelector('.memory').hidden = !gpu.total;
  if (gpu.name) $('gpu').textContent = gpu.name;
  if (gpu.total) {
    $('vram').value = gpu.free / gpu.total;
    $('free').textContent = (gpu.free/1024).toFixed(1) + ' GiB free';
  }
  $('official').hidden = !gpu.official;
  if (gpu.voices) fill($('speaker'),'Default',gpu.voices.map(name => new Option(name)));
  render();
}
health();
setInterval(() => { if (!document.hidden) health(); }, 5000);
document.addEventListener('visibilitychange', () => { if (!document.hidden) health(); });

function stopPreview() {
  ++selection;
  selecting = false;
  stopTracks(preview.srcObject);
  preview.srcObject = null;
  preview.hidden = true;
  stage.classList.remove('video','camera');
  mode = 'audio';
}
async function selectMode(next) {
  if (current || (mode === next && !selecting)) return;
  stopPreview();
  const token = selection;
  mode = next;
  notice = '';
  finished = false;
  selecting = next !== 'audio';
  render();
  if (!selecting) return;
  try {
    const stream = await (mode === 'camera'
      ? navigator.mediaDevices.getUserMedia({video:cameraOptions()})
      : navigator.mediaDevices.getDisplayMedia({video:true,audio:false}));
    if (token !== selection) return stopTracks(stream);
    preview.srcObject = stream;
    preview.hidden = false;
    stage.classList.add('video');
    stage.classList.toggle('camera',mode === 'camera');
    stream.getVideoTracks()[0].onended = () => {
      if (token === selection) endSession();
    };
    await preview.play();
    if (token !== selection) return;
    selecting = false;
  } catch (error) {
    if (token !== selection) return;
    stopPreview();
    notice = explain(error);
  }
  render();
}
for (const button of modes) button.onclick = () => selectMode(button.dataset.mode);
function snapshot() {
  if (!preview.srcObject || preview.readyState < 2) return [];
  const scale = Math.min(1, 896/Math.max(preview.videoWidth,preview.videoHeight));
  frame.width = Math.round(preview.videoWidth*scale);
  frame.height = Math.round(preview.videoHeight*scale);
  frame.getContext('2d').drawImage(preview,0,0,frame.width,frame.height);
  return [frame.toDataURL('image/jpeg',.81).split(',')[1]];
}

let entry;
function append(user, text, samples) {
  const lines = $('lines');
  const follow = lines.scrollHeight - lines.scrollTop - lines.clientHeight < 50;
  if (!entry || entry.user !== user) {
    $('empty').hidden = true;
    lines.hidden = $('clear').disabled = $('save').disabled = false;
    const item = document.createElement('div');
    item.className = user ? 'entry user' : 'entry';
    const name = user ? 'You' : 'MiniCPM-o';
    const when = $('duration').textContent;
    item.innerHTML = '<time>' + when + '</time><strong>' + name + '</strong><p></p>';
    const content = item.querySelector('p');
    if (user) {
      const peaks = samples.map((power,i) => {
        const h = 1+Math.round(Math.min(power*8,1)*8);
        return 'M' + (2+i*3.3) + ' ' + (10-h) + 'v' + h*2;
      }).join('');
      content.innerHTML = '<svg aria-hidden="true"><path d="' + peaks + '"/></svg>';
    }
    const body = document.createTextNode('');
    content.append(body);
    entry = {user,body,seconds:0};
    lines.append(item);
  }
  if (user) entry.body.data = 'Voice · ' + clock(++entry.seconds);
  else entry.body.appendData(text);
  if (follow) lines.scrollTop = lines.scrollHeight;
}
function clearTranscript() {
  entry = null;
  $('lines').replaceChildren();
  $('lines').hidden = $('clear').disabled = $('save').disabled = true;
  $('empty').hidden = false;
}
$('clear').onclick = clearTranscript;
$('save').onclick = () => {
  const text = [...$('lines').children].map(item => {
    const [when,name,content] = [...item.children].map(el => el.textContent);
    return '[' + when + '] ' + name + '\n' + content;
  }).join('\n\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text],{type:'text/plain;charset=utf-8'}));
  a.download = 'SOTERIA-' + new Date().toISOString().replaceAll(':','-') + '.txt';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href),1000);
};

function stopPlayback(s) {
  for (const source of s.sources) source.stop();
  s.sources.clear();
  s.playAt = 0;
  s.responding = false;
}
function play(s, data, rate) {
  if (silent || !data) return;
  const samples = new Float32Array(Uint8Array.from(atob(data), c => c.charCodeAt(0)).buffer);
  const buffer = s.audio.createBuffer(1,samples.length,rate);
  buffer.copyToChannel(samples,0);
  const source = s.audio.createBufferSource();
  source.buffer = buffer;
  source.connect(s.analyser);
  s.sources.add(source);
  source.onended = () => {
    source.disconnect();
    s.sources.delete(source);
    if (s === current && !s.sources.size) render();
  };
  // Some pieces of a reply take longer to make than its first: start a little late, so that they join without a break.
  const now = s.audio.currentTime;
  if (s.playAt < now) s.playAt = now + .15;
  source.start(s.playAt);
  s.playAt += buffer.duration;
}
function updateMic(s) {
  for (const track of s.stream?.getAudioTracks() || []) track.enabled = !muted;
  s.mic?.port.postMessage({muted,active:s.ready});
}
$('micToggle').onclick = () => {
  muted = !muted;
  if (current) updateMic(current);
  $('micToggle').setAttribute('aria-pressed',muted);
  buttonIcon($('micToggle'),muted?'mute':'mic',muted?'Unmute microphone':'Mute microphone');
  render();
};
$('speakerToggle').onclick = () => {
  silent = !silent;
  if (current && silent) stopPlayback(current);
  $('speakerToggle').setAttribute('aria-pressed',silent);
  buttonIcon($('speakerToggle'),silent?'silent':'volume',silent?'Unmute speakers':'Mute speakers');
  render();
};

function sendUnit(s, data) {
  if (s !== current || !s.ready || s.socket.readyState !== WebSocket.OPEN) return;
  if (data.rms !== undefined) return pulse(data.rms*7);
  if (s.socket.bufferedAmount > 3*1024*1024) return endSession('The local connection fell behind. Try voice only.');
  const pcm = data.pcm;
  if (muted) pcm.fill(0);
  const bytes = new Uint8Array(pcm.buffer);
  let binary = '';
  for (let i=0; i<bytes.length; i+=8192) binary += String.fromCharCode(...bytes.subarray(i,i+8192));
  const input = {input_id:'input_' + (++s.seq),audio:btoa(binary),video_frames:snapshot()};
  s.socket.send(JSON.stringify({type:'input.append',input}));
  // Retain a tiny envelope for the transcript until the bridge reports speech activity.
  s.levels.set(input.input_id, Array.from({length:20},(_,i) => {
    let power = 0;
    for (let j=i*800; j<(i+1)*800; ++j) power += pcm[j]**2;
    return Math.sqrt(power/800);
  }));
  s.levels.delete('input_' + (s.seq-16));
}

function receive(s, msg) {
  if (msg.type === 'error') return endSession(msg.message || 'Session failed.');
  if (msg.type === 'session.closed') return endSession('The local session closed.');
  if (msg.type === 'session.created') {
    s.ready = true;
    s.start = performance.now();
    clearTranscript();
    $('duration').textContent = '00:00';
    $('metrics').textContent = '';
    s.timer = setInterval(() => {
      $('duration').textContent = clock(Math.floor((performance.now() - s.start)/1000));
    },250);
    const voice = new Float32Array(s.analyser.fftSize);
    s.meter = setInterval(() => {
      if (!s.sources.size) return;
      s.analyser.getFloatTimeDomainData(voice);
      pulse(Math.sqrt(voice.reduce((sum,x) => sum + x*x,0)/voice.length)*6);
    },40);
    updateMic(s);
    health();
  } else if (msg.type === 'response.unit.started') {
    if (msg.interrupt) {
      stopPlayback(s);
      if (!entry?.user) entry = null;
    }
    if (msg.speech) append(true,null,s.levels.get(msg.input_id) || []);
    else if (msg.speech === false && entry?.user) entry = null;
    s.levels.delete(msg.input_id);
  } else if (msg.type === 'response.output.delta') {
    if (msg.kind === 'audio') play(s,msg.audio,msg.sample_rate);
    if (msg.kind === 'text' && msg.text) {
      s.responding = true;
      append(false,msg.text);
    }
    if (msg.kind === 'listen') s.responding = false;
  } else if (msg.type === 'response.done') {
    s.responding = false;
    if (!entry?.user) entry = null;
  } else if (msg.type === 'response.metrics') {
    $('metrics').textContent = msg.wall_clock_ms + ' ms / unit · ' + msg.kv_cache_length + ' tokens';
  } else return;
  render();
}

async function beginSession() {
  if (current || start.disabled) return;
  const s = current = {sources:new Set(),levels:new Map(),playAt:0,ready:false,seq:0};
  notice = '';
  render();
  try {
    s.audio = new AudioContext();
    s.capture = new AudioContext({sampleRate:16000});
    await Promise.all([s.audio.resume(),s.capture.resume(),s.capture.audioWorklet.addModule('/mic.js')]);
    if (current !== s) return;
    const stream = await navigator.mediaDevices.getUserMedia({audio:micOptions()});
    if (current !== s) return stopTracks(stream);
    s.stream = stream;
    stream.getAudioTracks()[0].onended = () => {
      if (s === current) endSession('Microphone disconnected.');
    };
    s.analyser = s.audio.createAnalyser();
    s.analyser.fftSize = 512;
    // The voice is soft, and a phone plays it at its call volume while the microphone is on. Even it out and raise it to about -14 LUFS.
    s.analyser.connect(new DynamicsCompressorNode(s.audio,{threshold:-24,knee:12,ratio:6,attack:.001,release:.1}))
      .connect(new GainNode(s.audio,{gain:1.6})).connect(s.audio.destination);
    s.mic = new AudioWorkletNode(s.capture,'minicpm-mic',{outputChannelCount:[1]});
    s.mic.port.onmessage = ({data}) => sendUnit(s,data);
    // The worklet's own output is too quiet to hear. Only the remote reply is audible.
    s.capture.createMediaStreamSource(stream).connect(s.mic).connect(s.capture.destination);
    updateMic(s);
    const url = new URL('/v1/realtime',location.href);
    url.protocol = url.protocol.replace('http','ws');
    url.search = new URLSearchParams({model:'MiniCPM-o-5.5',mode:mode === 'audio' ? 'audio' : 'omni'});
    const ws = s.socket = new WebSocket(url);
    ws.onopen = () => {
      if (s === current) ws.send(JSON.stringify({type:'session.init',payload:{system_prompt:$('prompt').value.trim(),voice:$('speaker').value}}));
    };
    ws.onmessage = ({data}) => {
      if (s !== current) return;
      try { receive(s, JSON.parse(data)); }
      catch (error) { endSession(explain(error)); }
    };
    ws.onclose = () => { if (s === current) endSession('Disconnected from the local engine.'); };
    render();
  } catch (error) { if (s === current) endSession(explain(error)); }
}
function endSession(reason = '') {
  const s = current;
  current = null;
  if (s) {
    clearInterval(s.timer);
    clearInterval(s.meter);
    stopPlayback(s);
    stopTracks(s.stream);
    s.mic?.port.close();
    s.mic?.disconnect();
    s.audio?.close();
    s.capture?.close();
    if (s.socket?.readyState === WebSocket.OPEN) s.socket.send(JSON.stringify({type:'session.close'}));
    s.socket?.close();
  }
  stopPreview();
  finished = !!s?.ready;
  notice = reason;
  render();
  health();
}
start.onclick = () => current ? endSession() : beginSession();

const main = document.querySelector('main');
$('expandStage').onclick = () => {
  const expanded = main.classList.toggle('expanded');
  buttonIcon($('expandStage'),expanded?'collapse':'expand',expanded?'Show transcript':'Expand stage');
};
document.addEventListener('keydown',event => {
  if (event.key === 'Escape' && main.classList.contains('expanded') && !$('options').open) $('expandStage').click();
});

// The device check never opens a socket or records audio.
const options = $('options');
let testStream, testContext, testing, checkId = 0, meter;
async function listDevices() {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  const devices = await navigator.mediaDevices.enumerateDevices();
  for (const [id,kind] of [['input','audioinput'],['lens','videoinput']]) {
    fill($(id),'System default',devices.filter(d => d.kind === kind && d.deviceId && d.deviceId !== 'default')
      .map((device,i) => new Option(device.label || 'Device ' + (i+1),device.deviceId)));
  }
}
function stopTest() {
  ++checkId;
  testing = null;
  stopTracks(testStream);
  testStream = null;
  testContext?.close();
  testContext = null;
  clearInterval(meter);
  $('level').value = 0;
  $('check').textContent = 'Test microphone';
  $('checkVideo').textContent = 'Preview camera';
  $('testVideo').hidden = true;
  $('testVideo').srcObject = null;
  $('deviceInfo').textContent = 'Device checks stay in this browser.';
}
async function checkDevice(kind) {
  const was = testing;
  stopTest();
  if (kind === was) return;
  const token = checkId;
  testing = kind;
  const mic = kind === 'mic';
  $(mic ? 'check' : 'checkVideo').textContent = 'Stop test';
  $('deviceInfo').textContent = 'Allow device access in your browser.';
  try {
    if (mic) testContext = new AudioContext();
    const stream = await navigator.mediaDevices.getUserMedia(mic ? {audio:micOptions()} : {video:cameraOptions()});
    if (token !== checkId) return stopTracks(stream);
    testStream = stream;
    if (mic) {
      const analyser = testContext.createAnalyser();
      testContext.createMediaStreamSource(stream).connect(analyser);
      const data = new Float32Array(analyser.fftSize);
      meter = setInterval(() => {
        analyser.getFloatTimeDomainData(data);
        $('level').value = Math.sqrt(data.reduce((sum,x) => sum+x*x,0)/data.length)*6;
      },50);
    } else {
      $('testVideo').hidden = false;
      $('testVideo').srcObject = stream;
    }
    $('deviceInfo').textContent = mic ? 'Speak to check your input level.' : 'Camera preview · Local only';
    await listDevices();
  } catch (error) {
    if (token !== checkId) return;
    stopTest();
    $('deviceInfo').textContent = explain(error);
  }
}
$('settings').onclick = $('devices').onclick = () => {
  stopPreview();
  render();
  options.showModal();
  listDevices().catch(error => { $('deviceInfo').textContent = explain(error); });
};
$('input').onchange = $('lens').onchange = stopTest;
$('check').onclick = () => checkDevice('mic');
$('checkVideo').onclick = () => checkDevice('video');
$('done').onclick = $('dismiss').onclick = () => options.close();
options.addEventListener('close',stopTest);
window.addEventListener('pagehide', () => { stopTest(); endSession(); });
