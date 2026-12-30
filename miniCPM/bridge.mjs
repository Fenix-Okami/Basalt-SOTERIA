import { randomUUID } from 'node:crypto';

function parseMedia(data, max) {
  if (typeof data !== 'string' || data.length > 4 * Math.ceil(max / 3) || !/^[A-Za-z0-9+/]*={0,2}$/.test(data))
    throw Error('Invalid base64 media');
  const b = Buffer.from(data, 'base64');
  if (!b.length || b.length > max) throw Error('Invalid media length');
  return b;
}

// How loud speech has to be, as the RMS of 20 ms: near the microphone to interrupt a playing reply, quieter to open a call.
const kInterrupts = 0.021, kOpens = 0.007;

function voiced(audio, level) {
  // Require sustained speech. Ignore isolated clicks.
  let loud = 0;
  for (let at = 0; at + 1280 <= audio.length; at += 1280) {
    let power = 0;
    for (let j = at; j < at + 1280; j += 4) {
      const x = audio.readFloatLE(j);
      if (!Number.isFinite(x) || Math.abs(x) > 4) throw Error('Invalid PCM');
      power += x*x;
    }
    if (power > 320 * level * level) ++loud;
  }
  return loud >= 7;
}

function frame(type, id, data) {
  return {type, input_id:id, ...data};
}

export function attachBridge({availability, launch, voices}) {
  let active = false;
  let modelReady = false;
  return { connect, state: () => active ? (modelReady ? 'active' : 'loading') : null };

  function connect(ws, mode) {
    const id = randomUUID();
    const send = data => {
      if (ws.readyState === ws.OPEN) ws.send(JSON.stringify(data));
    };
    let child, ready = false, closed = false, running = false, owned = false, loadTimer;
    let seq = 0, ignoreBefore = 0, playingUntil = 0, speaking = false, opened = false, pending = [];
    let lastSeen = Date.now();
    const frames = new Map();
    const timer = setInterval(() => {
      if (Date.now() - lastSeen > (ready ? 60000 : 120000)) close('idle');
    }, 5000);
    function close(reason) {
      if (closed) return;
      closed = true;
      clearInterval(timer);
      clearTimeout(loadTimer);
      send({type:'session.closed', session_id:id, reason});
      ws.close();
      if (child) {
        if (child.stdin.writable) child.stdin.end(Buffer.alloc(12));
        const grace = setTimeout(() => { if (child.exitCode === null) child.kill(); }, 6000);
        child.once('exit', () => clearTimeout(grace));
      } else if (owned) active = false;
    }
    function fail(reason) {
      if (closed) return;
      console.error('MiniCPM-o:', reason);
      send({type:'error', message:reason, error:{message:reason, code:'local_inference'}});
      close(reason);
    }

    function pump() {
      if (running || !ready || !pending.length || closed) return;
      const item = pending.shift();
      running = true;
      const h = Buffer.alloc(12);
      h.writeUInt32LE(item.seq);
      h.writeUInt32LE(item.cut ? 1 : item.opened ? 0 : 2, 4);
      h.writeUInt32LE(item.pic.length, 8);
      child.stdin.write(Buffer.concat([h, item.audio, item.pic]));
    }

    function event(kind, n, data) {
      if (kind === 1) {
        clearTimeout(loadTimer);
        ready = true;
        modelReady = true;
        send({type:'session.queue_done'});
        send({type:'session.created', session_id:id, model:'MiniCPM-o-5.5', mode, prompt_length:n});
        return;
      }
      const input_id = frames.get(n);
      if (kind === 6) {
        running = false;
        send(frame('response.metrics', input_id, {unit_index:n-1,kv_cache_length:data.readUInt32LE(0),
          video_tokens:data.readUInt32LE(4),wall_clock_ms:data.readUInt32LE(8)}));
        pump();
        return;
      }
      if (n < ignoreBefore) return;
      if (kind === 5) {
        speaking = false;
        send(frame('response.done', input_id, {unit_index:n-1}));
        return;
      }
      if (kind === 7) {
        speaking = false;
        playingUntil = 0;
        send(frame('response.unit.started', input_id, {unit_index:n-1,interrupt:true}));
        return;
      }
      const msg = frame('response.output.delta', input_id, {unit_index:n-1});
      if (kind === 2) send({...msg, kind:'listen'});
      if (kind === 3) {
        speaking = true;
        send({...msg,kind:'text',text:data.toString('utf8')});
      }
      if (kind === 4) {
        playingUntil = Math.max(playingUntil,Date.now()) + data.length / 96;
        send({...msg,kind:'audio',audio:data.toString('base64'),sample_rate:24000});
      }
    }

    async function start(payload) {
      if (owned || active) return fail('A local MiniCPM-o session is already active.');
      active = owned = true;
      send({type:'session.queued',position:1,estimated_wait_s:15,queue_length:1,ticket_id:id});
      const gpu = await availability(true);
      if (gpu.state === 'missing') return fail('Missing Basalt executable or model files. Check miniCPM/README.md.');
      if (gpu.state !== 'ready') return fail(gpu.state === 'busy' ? 'GPU in use. Retry when the card is free.' : 'Could not check the NVIDIA GPU.');
      if (closed) return;
      const prompt = Buffer.from(typeof payload?.system_prompt === 'string' ? payload.system_prompt : '');
      if (prompt.length > 2048) return fail('Use a shorter system prompt (up to 2048 UTF-8 bytes).');
      const voice = payload?.voice || '';
      if (voice && !voices().includes(voice)) return fail('That voice is not in the voices folder. Choose another in the settings.');
      child = launch(mode, voice);
      loadTimer = setTimeout(() => fail('Model load timed out.'), 110000);
      let output = Buffer.alloc(0);
      let reason = 'Local engine stopped. Check GPU availability and model paths.';
      child.stderr.setEncoding('utf8');
      child.stderr.on('data', chunk => {
        for (const line of chunk.split(/\r?\n/)) {
          if (line.startsWith('basalt duplex:') || line.startsWith('basalt qwen35: routed')) console.log(line);
          if (line.startsWith('basalt minicpmo: error:')) reason = line.slice(23);
        }
      });
      child.once('error', () => fail('Could not start the Basalt executable.'));
      child.once('close', () => {
        active = owned = modelReady = false;
        if (!closed) fail(reason);
      });
      child.stdin.on('error', () => { /* child close reports the inference error */ });
      child.stdout.on('data', chunk => {
        if (closed) return;
        output = Buffer.concat([output,chunk]);
        while (output.length >= 12) {
          const bytes = output.readUInt32LE(8);
          const kind = output.readUInt32LE(0);
          if (bytes > 4096 * 1024 || kind < 1 || kind > 7 ||
              (kind === 6 && bytes !== 12) || (kind === 4 && bytes % 4)) return fail('Invalid engine frame');
          if (output.length < bytes + 12) break;
          event(kind,output.readUInt32LE(4),output.subarray(12,12+bytes));
          output = output.subarray(12+bytes);
        }
      });
      const header = Buffer.alloc(4);
      header.writeUInt32LE(prompt.length);
      child.stdin.write(Buffer.concat([header, prompt]));
    }

    function input(data) {
      if (!ready) throw Error('Start the session before sending media.');
      let audio = parseMedia(data?.audio, 64000);
      if (audio.length % 4) throw Error('Input must be float32 PCM.');
      if (audio.length < 64000) audio = Buffer.concat([audio],64000);
      const video = mode === 'omni' && data.video_frames?.[0];
      const pic = video ? parseMedia(video, 2 * 1024 * 1024) : Buffer.alloc(0);
      const speech = voiced(audio, kInterrupts);
      // Until someone speaks there is nothing to reply to, and the model may repeat the words of its voice's recording.
      opened ||= voiced(audio, kOpens);
      const cut = speech && (speaking || Date.now() < playingUntil);
      ++seq;
      const input_id = typeof data.input_id === 'string' ? data.input_id.slice(0,128) : 'input_' + seq;
      frames.set(seq,input_id);
      frames.delete(seq-64);
      send(frame('response.unit.started', input_id, {unit_index:seq-1,interrupt:cut,speech}));
      if (cut) {
        // Interrupt audio in the browser immediately. Discard late output from the old turn.
        ignoreBefore = seq;
        speaking = false;
        playingUntil = 0;
        pending = pending.filter(x => x.speech);
      }
      // Let input capture and playback run independently. Prefer dropping silence over losing a word.
      if (pending.length >= 3) {
        const quiet = pending.findIndex(x => !x.speech && !x.cut);
        if (quiet >= 0) pending.splice(quiet,1);
        else if (!speech) return;
        else if (pending.length >= 12) return fail('The GPU cannot keep up with speech. Retry with video off.');
      }
      pending.push({audio,pic,seq,speech,cut,opened});
      pump();
    }
    ws.on('message', async (bytes, binary) => {
      if (closed) return;
      try {
        if (binary) throw Error('Use JSON messages.');
        const message = JSON.parse(bytes.toString());
        lastSeen = Date.now();
        if (message.type === 'session.init') await start(message.payload);
        else if (message.type === 'input.append') input(message.input);
        else if (message.type === 'session.close') close('client_close');
        else if (message.type === 'ping') send({type:'pong'});
      } catch (error) { fail(error.message); }
    });
    ws.once('close', () => close('disconnected'));
    ws.once('error', () => close('disconnected'));
  }
}
