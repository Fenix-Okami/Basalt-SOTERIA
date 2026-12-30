// Project rings around a moving axis. Draw the luminous folds where the
// projected strands cross, with room for the sphere to swell on speech.
export function visualizer(canvas) {
  const ctx = canvas.getContext('2d', { alpha: true });
  const reduce = matchMedia('(prefers-reduced-motion: reduce)');
  const { PI, sin, cos } = Math;
  let phase = 0, last = 0, level = 0, target = 0, radius = 1, compact = false;
  let halo, body, silk, edge;
  const particles = Array.from({length:650}, () => [
    Math.random() * PI * 2, Math.random(), Math.random(), Math.random(),
  ]);

  function gradient(g, colors) {
    for (const [stop, color] of colors) g.addColorStop(stop, color);
    return g;
  }
  function resize() {
    const {width, height} = canvas.getBoundingClientRect();
    if (!width || !height) return;
    const ratio = Math.min(devicePixelRatio, 2);
    const size = canvas.parentElement.getBoundingClientRect().height;
    compact = size < 120;
    canvas.width = width * ratio;
    canvas.height = height * ratio;
    radius = Math.min(size * ratio, canvas.width) * .388;
    ctx.setTransform(radius,0,0,radius,canvas.width/2,canvas.height/2);
    halo = gradient(ctx.createRadialGradient(0,0,.56,0,0,compact ? 1.25 : 2.07),[
      [0,'#fd471340'],[.25,'#ff54172c'],[.38,'#fa4a1314'],[.64,'#ff570507'],[1,'#ff470000']]);
    body = gradient(ctx.createRadialGradient(.1,-.18,0,0,0,1.04),[
      [0,'#2b100e'],[.65,'#581f0f80'],[.89,'#ff49181c'],[.955,'#ff682b30'],[1,'#ff742600']]);
    silk = gradient(ctx.createLinearGradient(-1,-.35,1,.35),[
      [0,'#ff6121'],[.18,'#ffaf53'],[.33,'#ff6332'],[.51,'#f24213'],[.67,'#ff7d33'],[.87,'#ffb660'],[1,'#ff6329']]);
    edge = gradient(ctx.createLinearGradient(-1,-.5,1,.5),[
      [0,'#ffea92'],[.4,'#ff6932'],[.6,'#ff4d21'],[1,'#ffe498']]);
    draw();
  }
  function draw() {
    ctx.clearRect(-canvas.width/radius,-canvas.height/radius,2*canvas.width/radius,2*canvas.height/radius);
    ctx.save();
    ctx.scale(1 + .045*level,1 + .045*level);
    ctx.fillStyle = halo;
    ctx.fillRect(-2.5,-2.5,5,5);
    ctx.fillStyle = body;
    ctx.beginPath(); ctx.arc(0,0,1.05,0,2*PI); ctx.fill();
    ctx.globalCompositeOperation = 'lighter';
    const t = phase;
    ctx.rotate(-.22 + .17*sin(t*.63));
    const segments = compact ? 78 : 174;
    const rings = compact ? 56 : 146;
    const points = [];
    for (let j=0; j<=segments; ++j) {
      const a = 2*PI*j/segments;
      const x = cos(a), z = sin(a);
      const bend = sin(3*a + t) * .017 + sin(5*a-t*.53)*.026 + level*.04*cos(7*a+t*3);
      points.push([x,z,bend]);
    }
    for (let i=0; i<rings; ++i) {
      const v = 2*i/(rings-1) - 1;
      const w = v * PI;
      const tilt = .22 + .24*sin(t*.68+w) + .29*cos(w*1.12 - t*.47);
      const lift = .41*sin(w+.48*cos(t)) + .16*cos(2*w+t);
      const r = Math.sqrt(1 - lift*lift) * (.94 + .046*cos(3*w-t*.84));
      const twist = 1.25*cos(w*1.3+t*.6);
      ctx.beginPath();
      for (const [x,z,bend] of points) {
        const sweep = sin(x*3.3 + twist + t*.57 + w) * (.28 + .085*sin(t+w) + level*.17);
        const s = r + bend;
        const px = x*s + .048*z*sin(w*2+t+x*4);
        const y = lift*(1-.48*x*x) + z*s*tilt + sweep*(1-x*x) + .19*x*sin(w-t*.61);
        const py = y / Math.pow(1 + Math.pow(y,8),.125);
        ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.strokeStyle = i%6 ? silk : edge;
      ctx.globalAlpha = (.135 + .13*(.5+.5*sin(w*5+t))) * (compact ? 1.4 : 1);
      ctx.lineWidth = (i%6 ? .0032 : .0056);
      ctx.stroke();
    }
    // A twisting band through the middle follows the microphone or playback envelope.
    for (let i=0; i<32; ++i) {
      ctx.beginPath();
      const offset = i/32-.5;
      for (const [x,z] of points.slice(0,segments/2+1)) {
        const y = z*((.18+.23*level)*sin(x*4.6+t*1.4+offset*2) +
          .17*sin(x*2.3-t*.6) + offset*(.16+.28*cos(x*3+t))) + .05*x;
        ctx.lineTo(x*.98,y);
      }
      ctx.lineWidth = .005;
      ctx.strokeStyle = edge;
      ctx.globalAlpha = .095;
      ctx.stroke();
    }
    // Thin, irregular outer filaments give the quiet state a visible silhouette.
    for (let i=0; i<(compact?13:42); ++i) {
      const v=i/(compact?13:42);
      ctx.strokeStyle = i%4 ? silk : edge;
      ctx.lineWidth = .0035;
      ctx.globalAlpha = .068 + .14*(1-v);
      ctx.beginPath();
      for (const [x,z,bend] of points) {
        const r = .98 - .18*v*v + bend*.8 + .04*sin(t+v*8+z*4);
        ctx.lineTo(x*r,z*r + .06*v*sin(t+x*6+v*4));
      }
      ctx.closePath(); ctx.stroke();
    }
    if (!compact) {
      ctx.fillStyle = '#ff9a4e';
      for (const [a,d,b,h] of particles) {
        const r = .62 + d*d*.94 + .055*sin(a+t+b*7);
        const angle = a + t*(.055+b*.08);
        ctx.globalAlpha = (.16 + .55*h) * (.6 + .4*sin(4*t+a*41))*Math.min(1,(1.65-r)*2.4);
        const size = .004 + .007*b;
        ctx.fillRect(r*cos(angle),r*sin(angle),size,size);
      }
    }
    ctx.restore();
  }
  function tick(now) {
    const interval = target>.05 || level>.05 ? 33 : 64;
    if (now - last >= interval && !document.hidden) {
      const dt = Math.min(now-last,100);
      last = now;
      if (!reduce.matches) phase += dt*(.00053 + .00135*level);
      const previous = level;
      level += (target-level)*.38;
      target *= .65;
      if (!reduce.matches || Math.abs(previous-level)>.002) draw();
    }
    requestAnimationFrame(tick);
  }
  new ResizeObserver(resize).observe(canvas);
  requestAnimationFrame(tick);
  return value => { target = Math.max(target, Math.min(value,1)); };
}
