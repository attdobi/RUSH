// A static, depth-layered ribbon. Draw on resize or theme change only.
window.rushDrawLoop = function (canvas) {
  const ctx = canvas?.getContext('2d');
  if (!ctx) return;
  const {sin, cos, PI} = Math;
  const tau = PI * 2;
  function draw() {
    const width = canvas.clientWidth;
    if (!width) return;
    const light = document.documentElement.dataset.theme === 'light';
    const scale = Math.min(3, Math.max(1.5, devicePixelRatio || 1)) * width / 600;
    canvas.width = Math.round(600 * scale);
    canvas.height = Math.round(400 * scale);
    ctx.scale(scale,scale);
    const ink = light ? '28,74,98' : '158,206,225';
    // Registration marks and a faint sampled grid.
    for (let x = 12; x < 600; x += 18) {
      for (let y = 2; y < 400; y += 18) {
        const fade = Math.max(0, 1.28 - ((x-300)/320)**2 - ((y-200)/200)**2);
        ctx.fillStyle = 'rgba('+ink+','+fade*(light ? .23:.28)+')';
        ctx.fillRect(x,y,1.3,1.3);
      }
    }
    for (const [x,y] of [[84,92],[426,344],[570,182],[192,38],[30,236],[534,290],[318,92],[246,344]]) {
      ctx.fillStyle = 'rgba('+ink+',0.48)';
      ctx.fillRect(x-4,y,9,1); ctx.fillRect(x,y-4,1,9);
    }
    function point(t,u) {
      const x = (220 + 38*u)*cos(t) + u*36*sin(t);
      const y = 98*sin(2*t) + u*(40*sin(t+.65) + 10*sin(3*t-.6)) + 6*u*u*sin(2*t);
      return [300 + .976*x + .215*y, 200 - .215*x + .976*y];
    }
    // Tint the background locally to bring out the crossing.
    for (const [cx,cy,c] of [[158,245,'16,207,187'],[435,155,'72,110,255']]) {
      const glow = ctx.createRadialGradient(cx,cy,5,cx,cy,172);
      glow.addColorStop(0,'rgba('+c+','+(light ? .10:.15)+')');
      glow.addColorStop(1,'rgba('+c+',0)');
      ctx.fillStyle=glow;
      ctx.fillRect(0,0,600,400);
    }
    const gradient=ctx.createLinearGradient(62,246,540,125);
    const colors=light ? ['#018972','#00a998','#008dc0','#285ecd','#6950cb']
      : ['#39f9c1','#58f8df','#51cbff','#5c95ff','#988aff'];
    colors.forEach((c,i)=>gradient.addColorStop(i/4,c));
    ctx.strokeStyle=gradient;
    const trace=(start,end,u) => {
      for (let i=0;i<=190;i++) {
        const p=point(start+(end-start)*i/190,u);
        if (!i) ctx.moveTo(...p); else ctx.lineTo(...p);
      }
    };
    for (const start of [0,PI]) {
      // Darken the back strands where one lap passes underneath the other.
      ctx.beginPath();
      trace(start,start+PI,-1);
      const edge = point(start+PI,1);
      ctx.lineTo(...edge);
      for (let i=1;i<=190;i++) ctx.lineTo(...point(start+PI-PI*i/190,1));
      ctx.closePath();
      ctx.fillStyle=light?'#f7f9fb':'#080e17';
      ctx.globalAlpha=.76;
      ctx.fill('evenodd');
      for (let j=-30;j<=30;j++) {
        const u=j/30;
        ctx.globalAlpha = (.47 + .36*u*u) * (light ? .88:1);
        ctx.lineWidth = Math.abs(j)===30 ? 1.4 : .82;
        ctx.beginPath();
        trace(start,start+PI,u);
        ctx.stroke();
      }
      for (const j of [-1.33,-1.16,1.16,1.33]) {
        ctx.lineWidth=.85;
        ctx.beginPath();
        ctx.globalAlpha=.52;
        ctx.setLineDash([1.3,4]);
        trace(start,start+PI,j);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }
    ctx.globalAlpha=1;
    for(const [t,u,c] of [[3.34,1.16,colors[0]],[4.16,-1.16,colors[1]],[5.54,-1.16,colors[3]],[.31,1.16,colors[4]],[2.31,1.16,colors[1]]]){
      const [x,y]=point(t,u);
      ctx.strokeStyle=c;
      ctx.fillStyle=light?'#ffffff':'#0c1726';
      ctx.beginPath();ctx.arc(x,y,5,0,tau);ctx.fill();ctx.stroke();
      ctx.fillStyle=c;ctx.beginPath();ctx.arc(x,y,2.4,0,tau);ctx.fill();
    }
  }
  new ResizeObserver(draw).observe(canvas);
  new MutationObserver(draw).observe(document.documentElement,{attributes:true,attributeFilter:['data-theme']});
  draw();
};
