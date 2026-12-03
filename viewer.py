"""Self-contained interactive 3D viewer (one HTML file, no internet or libraries needed).

Rotate: drag.  Zoom: mouse wheel.  Measure: click two points -> metric distance in each cloud
(estimated clouds next to the ground truth).  Switch clouds / colouring with the controls."""
import base64
import json
import numpy as np


def cloud_from_disparity(disp, K, baseline, doffs, colors_bgr, step=2):
    """Back-project a disparity map to a coloured 3D cloud in millimetres (camera-0 frame).
    Returns pts (N,3) float32, cols (N,3) uint8 RGB, pix (N,) int32 = y*width + x of the source pixel."""
    h, w = disp.shape
    ys, xs = np.mgrid[0:h:step, 0:w:step]
    d = disp[ys, xs]
    ok = np.isfinite(d) & (d > 0)
    ys, xs, d = ys[ok], xs[ok], d[ok]
    Z = K[0, 0] * baseline / (d + doffs)
    X = (xs - K[0, 2]) * Z / K[0, 0]
    Y = (ys - K[1, 2]) * Z / K[1, 1]
    pts = np.column_stack([X, Y, Z]).astype(np.float32)
    cols = colors_bgr[ys, xs][:, ::-1].astype(np.uint8)
    return pts, np.ascontiguousarray(cols), (ys * w + xs).astype(np.int32)


def _b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def write_viewer(path, clouds, focal_px, img_w, title="Stereo 3D reconstruction", step=2):
    """clouds: list of (name, pts, cols, pix). The cloud whose name contains 'Ground truth' is the
    reference for the measurement error."""
    data = {"focal": float(focal_px), "imgW": int(img_w), "step": int(step),
            "clouds": [{"name": n, "n": int(len(p)), "pos": _b64(p.astype(np.float32)),
                        "col": _b64(c.astype(np.uint8)), "pix": _b64(pix.astype(np.int32))}
                       for n, p, c, pix in clouds]}
    html = _TEMPLATE.replace("__TITLE__", title).replace("__DATA__", json.dumps(data))
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
 html,body{margin:0;height:100%;background:#12141a;color:#e6e6e6;font-family:Segoe UI,Arial,sans-serif;overflow:hidden}
 #bar{padding:8px 12px;background:#1d2029;display:flex;gap:16px;align-items:center;flex-wrap:wrap;font-size:14px}
 #bar b{font-size:16px}
 select,button,input{background:#2a2e3b;color:#e6e6e6;border:1px solid #444a5c;border-radius:4px;padding:3px 8px}
 button{cursor:pointer}
 #info{position:absolute;left:12px;bottom:12px;background:rgba(20,22,30,.88);border:1px solid #444a5c;border-radius:6px;
       padding:10px 14px;font-size:14px;line-height:1.6;max-width:640px}
 #help{position:absolute;right:12px;top:52px;color:#cfd3e2;font-size:12px;text-align:right;background:rgba(20,22,30,.8);padding:4px 8px;border-radius:4px}
 canvas{display:block}
 .ok{color:#8fe388}.warn{color:#ffd37a}
</style></head><body>
<div id="bar"><b>__TITLE__</b>
 <label>Cloud: <select id="sel"></select></label>
 <label>Colour: <select id="colmode"><option value="img">image colours</option><option value="depth">depth</option></select></label>
 <label>Point size: <input id="psize" type="range" min="1" max="6" value="3"></label>
 <button id="reset">Reset view</button><button id="clear">Clear measurement</button>
</div>
<div id="help">drag = rotate &nbsp;|&nbsp; wheel = zoom &nbsp;|&nbsp; click two points = measure distance</div>
<canvas id="cv"></canvas>
<div id="info">Click two points on the scene to measure the real-world distance between them.</div>
<script>
const DATA = __DATA__;
function b64ToBuf(b){const s=atob(b);const u=new Uint8Array(s.length);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);return u.buffer;}
const clouds = DATA.clouds.map(c=>({name:c.name,n:c.n,pos:new Float32Array(b64ToBuf(c.pos)),
  col:new Uint8Array(b64ToBuf(c.col)),pix:new Int32Array(b64ToBuf(c.pix)),map:null,dcol:null}));

function getMap(c){ if(!c.map){c.map=new Map();for(let i=0;i<c.n;i++)c.map.set(c.pix[i],i);} return c.map; }
function percentile(arr,q){const a=Array.from(arr).sort((x,y)=>x-y);return a[Math.min(a.length-1,Math.max(0,Math.floor(q*(a.length-1))))];}
function depthColors(c){
  const zs=[];for(let i=0;i<c.n;i+=Math.max(1,(c.n/4000)|0))zs.push(c.pos[3*i+2]);
  const z0=percentile(zs,0.02),z1=percentile(zs,0.98);const out=new Uint8Array(3*c.n);
  for(let i=0;i<c.n;i++){let t=(c.pos[3*i+2]-z0)/(z1-z0);t=Math.min(1,Math.max(0,t));
    const h=(1-t)*240/360, k=(n)=>{const x=(n+h*6)%6;return 1-Math.max(0,Math.min(x,4-x,1));};
    out[3*i]=255*(0.15+0.85*k(5))|0;out[3*i+1]=255*(0.15+0.85*k(3))|0;out[3*i+2]=255*(0.15+0.85*k(1))|0;}
  return out;
}
clouds.forEach(c=>{c.dcol=depthColors(c);});

const canvas=document.getElementById('cv'),ctx=canvas.getContext('2d');
const sel=document.getElementById('sel'),colmode=document.getElementById('colmode'),psize=document.getElementById('psize'),info=document.getElementById('info');
clouds.forEach((c,i)=>{const o=document.createElement('option');o.value=i;o.textContent=c.name+' ('+c.n+' pts)';sel.appendChild(o);});

let W=0,H=0,img=null,d32=null,zbuf=null,ibuf=null;
let yaw=0,pitch=0,dist=1,T=[0,0,1],F=800,picks=[],cur=Math.max(0,clouds.findIndex(c=>c.name.includes('hole filling')));sel.value=cur;
function resize(){W=canvas.width=window.innerWidth;H=canvas.height=window.innerHeight-document.getElementById('bar').offsetHeight;
  img=ctx.createImageData(W,H);d32=new Uint32Array(img.data.buffer);zbuf=new Float32Array(W*H);ibuf=new Int32Array(W*H);
  F=W*DATA.focal/DATA.imgW;render();}
function median(c,k){const v=[];for(let i=0;i<c.n;i+=Math.max(1,(c.n/4000)|0))v.push(c.pos[3*i+k]);return percentile(v,0.5);}
function resetView(){const c=clouds[cur];T=[median(c,0),-median(c,1),median(c,2)];dist=T[2];yaw=0;pitch=0;render();}

function project(P,out){ // P=[X,Y,Z] camera coords (Y down) -> screen; returns false if behind camera
  let x=P[0]-T[0],y=-P[1]-T[1],z=P[2]-T[2];
  const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
  const x1=cy*x+sy*z,z1=-sy*x+cy*z;const y2=cp*y-sp*z1,z2=sp*y+cp*z1;const zc=z2+dist;
  if(zc<=1e-3)return false;out[0]=W/2+F*x1/zc;out[1]=H/2-F*y2/zc;out[2]=zc;return true;}

function render(){
  if(!img)return;const c=clouds[cur];const col=colmode.value==='depth'?c.dcol:c.col;const sizeF=(+psize.value)/3;
  d32.fill(0xFF1A1412);zbuf.fill(Infinity);ibuf.fill(-1);
  const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch),pos=c.pos,k0=DATA.step*W/DATA.imgW*sizeF;
  for(let i=0;i<c.n;i++){
    const x=pos[3*i]-T[0],y=-pos[3*i+1]-T[1],z=pos[3*i+2]-T[2];
    const x1=cy*x+sy*z,z1=-sy*x+cy*z,y2=cp*y-sp*z1,z2=sp*y+cp*z1,zc=z2+dist;if(zc<=1e-3)continue;
    // each sample stands for a (step x step)-pixel patch: size it so neighbouring samples touch
    const s=Math.max(1,Math.ceil(k0*pos[3*i+2]/zc));
    const sx=((W/2+F*x1/zc)-(s>>1))|0,sy2=((H/2-F*y2/zc)-(s>>1))|0;
    const px=0xFF000000|(col[3*i+2]<<16)|(col[3*i+1]<<8)|col[3*i];
    for(let dy=0;dy<s;dy++){const yy=sy2+dy;if(yy<0||yy>=H)continue;
      for(let dx=0;dx<s;dx++){const xx=sx+dx;if(xx<0||xx>=W)continue;const k=yy*W+xx;
        if(zc<zbuf[k]){zbuf[k]=zc;ibuf[k]=i;d32[k]=px;}}}}
  ctx.putImageData(img,0,0);drawPicks();
}
function drawPicks(){
  const c=clouds[cur],m=getMap(c),pts=[];const tmp=[0,0,0];
  picks.forEach((p,j)=>{const i=m.get(p);if(i===undefined)return;
    if(project([c.pos[3*i],c.pos[3*i+1],c.pos[3*i+2]],tmp))pts.push([tmp[0],tmp[1],j]);});
  if(pts.length===2){ctx.strokeStyle='#ffd37a';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(pts[0][0],pts[0][1]);ctx.lineTo(pts[1][0],pts[1][1]);ctx.stroke();}
  pts.forEach(q=>{ctx.fillStyle='#ffd37a';ctx.strokeStyle='#000';ctx.lineWidth=2;ctx.beginPath();ctx.arc(q[0],q[1],7,0,6.2832);ctx.fill();ctx.stroke();
    ctx.fillStyle='#000';ctx.font='bold 11px Arial';ctx.fillText(q[2]?'B':'A',q[0]-4,q[1]+4);});
}
function pickAt(mx,my){let best=-1,bd=1e9;const r=9;
  for(let dy=-r;dy<=r;dy++)for(let dx=-r;dx<=r;dx++){const x=mx+dx,y=my+dy;if(x<0||y<0||x>=W||y>=H)continue;
    const k=y*W+x;if(ibuf[k]<0)continue;const d=dx*dx+dy*dy;if(d<bd){bd=d;best=ibuf[k];}}
  return best<0?null:clouds[cur].pix[best];}

function measure(){
  if(picks.length<2){info.innerHTML=picks.length===1?'Point A selected. Click a second point (B).':'Click two points on the scene to measure the real-world distance between them.';return;}
  const ref=clouds.find(c=>c.name.toLowerCase().includes('ground truth'));let refd=null;const rows=[];
  const dd=(c)=>{const m=getMap(c),a=m.get(picks[0]),b=m.get(picks[1]);if(a===undefined||b===undefined)return null;
    return Math.hypot(c.pos[3*a]-c.pos[3*b],c.pos[3*a+1]-c.pos[3*b+1],c.pos[3*a+2]-c.pos[3*b+2]);};
  if(ref)refd=dd(ref);
  clouds.forEach(c=>{const d=dd(c);let t;
    if(d===null)t='<span class="warn">n/a (no depth at this pixel)</span>';
    else{t='<b>'+d.toFixed(1)+' mm</b> ('+(d/10).toFixed(1)+' cm)';
      if(refd!==null&&c!==ref)t+=' &nbsp;<span class="'+(Math.abs(d-refd)/refd<0.05?'ok':'warn')+'">error vs ground truth: '+(100*(d-refd)/refd).toFixed(1)+'%</span>';}
    rows.push(c.name+': '+t);});
  info.innerHTML='<b>Distance A-B</b><br>'+rows.join('<br>');
}

let down=null,moved=0;
canvas.addEventListener('mousedown',e=>{down=[e.clientX,e.clientY];moved=0;});
window.addEventListener('mouseup',e=>{if(!down)return;
  if(moved<4){const r=canvas.getBoundingClientRect();const p=pickAt((e.clientX-r.left)|0,(e.clientY-r.top)|0);
    if(p!==null){if(picks.length>=2)picks=[];picks.push(p);measure();render();}}down=null;});
window.addEventListener('mousemove',e=>{if(!down)return;const dx=e.clientX-down[0],dy=e.clientY-down[1];moved+=Math.abs(dx)+Math.abs(dy);
  yaw+=dx*0.006;pitch=Math.max(-1.5,Math.min(1.5,pitch+dy*0.006));down=[e.clientX,e.clientY];render();});
canvas.addEventListener('wheel',e=>{e.preventDefault();dist*=Math.exp(e.deltaY*0.001);render();},{passive:false});
sel.onchange=()=>{cur=+sel.value;render();};colmode.onchange=render;psize.oninput=render;
document.getElementById('reset').onclick=resetView;
document.getElementById('clear').onclick=()=>{picks=[];measure();render();};
window.addEventListener('resize',resize);
resetView();resize();
</script></body></html>
"""