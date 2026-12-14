'use strict';
const $ = id => document.getElementById(id);
const setups = [
  {end:30, camera:20, angle:7},
  {end:60, first:25, camera:50, focal:25, angle:7},
  {end:100, first:25, second:66, camera:82, focal:25, angle:7}
];
let mode=1, axis=0, state, drag=null;
const x0=107, x1=806, cy=169;
const X=z=>x0+(x1-x0)*z/state.end;
const graph=$('scene');
const fixed=(x,n=2)=>Number(x).toFixed(n);
const bounds=()=>{
  const o={};
  if(mode)o.first=['L1 position (mm)',5,(mode===2?state.second:state.camera)-5,0.1];
  if(mode===2)o.second=['L2 position (mm)',state.first+5,state.camera-5,0.1];
  o.camera=[mode===2?'Receiver position (mm)':'Sensor position (mm)',mode===2?state.second+5:mode?state.first+5:5,state.end,0.1];
  if(mode)o.focal=['L1 focal length (mm)',12,40,.1];
  o.angle=['Bare half-angle (°)',0,10,.01];
  return o;
};
function reset(which){
  mode=which;
  state={...setups[mode]};
  $('tip').checked=$('bare').checked=true;
  document.querySelectorAll('[data-mode]').forEach(b=>b.setAttribute('aria-pressed',+b.dataset.mode===mode));
  $('controls').innerHTML=Object.entries(bounds()).map(([k,[label]])=>
    '<div class="control"><div><label for="'+k+'">'+label+'</label><input type="number" id="'+k+'"></div><input type="range" aria-label="'+label+'" id="'+k+'Range"></div>').join('');
  for(const k in bounds()){
    $(k+'Range').oninput=e=>change(k,+e.target.value);
    $(k).onchange=e=>change(k,e.target.value===''?state[k]:+e.target.value);
  }
  setAxis(0);
}
function change(k,value){
  const [,lo,hi,step]=bounds()[k];
  state[k]=+fixed(Math.max(lo,Math.min(hi,Math.round(value/step)*step)),2);
  render();
}
function setAxis(i){
  axis=i;
  $('axisX').setAttribute('aria-pressed',!i);
  $('axisY').setAttribute('aria-pressed',!!i);
  render();
}
// Matrix elements [A B; C D] from the launch plane to each segment.
function advance([a,b,c,d],z){return [a+z*c,b+z*d,c,d]}
function lens([a,b,c,d],f){return [a,b,c-a/f,d-b/f]}
function beam(tip){
  const angle=tip?[3.44169196,3.46067538][axis]:state.angle;
  const slope=Math.tan(angle*Math.PI/180);
  const waist=slope===0?.5:.00155/(Math.PI*slope);
  const start=(tip?.104:0)-(mode?.104:0);
  let prev=start, m=[1,0,0,1],points=[];
  const nodes=[];
  if(mode)nodes.push([state.first,state.focal]);
  if(mode===2)nodes.push([state.second,16]);
  nodes.push([state.camera,0]);
  for(const [end,f] of nodes){
    for(let i=0;i<=80;i++){
      const z=prev+(end-prev)*i/80,[a,b]=advance(m,z-prev);
      points.push({z,r:Math.hypot(a*waist,b*slope),ray:slope?b*slope:a*waist});
    }
    m=advance(m,end-prev);
    if(f)m=lens(m,f);
    prev=end;
  }
  return {angle,points,d:2*points.at(-1).r,tip,color:tip?'#54f8df':'#ffb958',name:tip?'Metalens':'Bare fibre'};
}
function line(x,y,u,v,col,w=1,dash=''){
  return '<line x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'" stroke="'+col+'" stroke-width="'+w+'" stroke-dasharray="'+dash+'"/>';
}
function text(x,y,s,color='#dce5ff',size=14,anchor='middle'){
  return '<text font-family="Segoe UI,Arial,sans-serif" font-size="'+size+'" fill="'+color+'" x="'+x+'" y="'+y+'" text-anchor="'+anchor+'">'+s+'</text>';
}
function handle(key,title){
  const x=X(state[key]), sensor=key==='camera';
  const width=sensor?15:12;
  let s='<g data-move="'+key+'" style="cursor:ew-resize;touch-action:none"><title>Drag '+title+'</title>';
  s+='<rect x="'+(x-20)+'" y="12" width="40" height="277" fill="transparent"/>';
  if(sensor){
    s+='<rect x="'+x+'" y="65" width="22" height="208" rx="5" fill="url(#metal)" stroke="#cbd3f5"/>';
    s+=line(x,65,x,273,'#bdccff',3);
    for(let i=-8;i<=8;i++)s+=line(x+9,cy+i*11,x+18,cy+i*11,'#343e64',2);
  }else{
    s+='<ellipse cx="'+x+'" cy="'+cy+'" rx="'+width+'" ry="106" fill="url(#glass)" stroke="#b1deff" stroke-width="1.6"/>';
    s+=line(x,62,x,276,'#c4eaff',.75,'3 4');
  }
  s+='<rect x="'+(x-19)+'" y="277" width="38" height="23" rx="7" fill="#303c60" stroke="#7786b0"/>';
  s+=text(x,294,'↔','#e0edff',20);
  s+=text(Math.min(787,x),32,title,'#f7f9ff',16);
  return s+'</g>';
}
function draw(beams){
  const maxR=beams.reduce((acc,b)=>Math.max(acc,...b.points.map(p=>p.r)),0);
  const sc=Math.min(26,99/Math.max(.1,maxR));
  const Y=r=>cy-r*sc;
  let s='<defs><pattern id="grid" width="22" height="22" patternUnits="userSpaceOnUse"><path d="M22 0H0V22" fill="none" stroke="#303a57" stroke-width=".7"/></pattern>'+
  '<linearGradient id="glass"><stop stop-color="#7dd5ff" stop-opacity=".55"/><stop offset=".48" stop-color="#bfecff" stop-opacity=".11"/><stop offset="1" stop-color="#70bffc" stop-opacity=".73"/></linearGradient>'+
  '<linearGradient id="metal"><stop stop-color="#b8c5e6"/><stop offset=".35" stop-color="#677aa4"/><stop offset="1" stop-color="#28345c"/></linearGradient></defs>'+
  '<rect width="850" height="356" fill="#101326"/><rect x="19" y="49" width="812" height="223" fill="url(#grid)"/>';
  s+=line(19,cy,831,cy,'#8290b2',1,'5 6');
  s+=text(20,32,'Fibre tip','#f7f9ff',16,'start');
  s+='<rect x="19" y="157" width="78" height="24" rx="3" fill="url(#metal)" stroke="#8f9bb8"/><rect x="19" y="166" width="78" height="6" fill="#ebe6ff"/>';
  if($('tip').checked){
    s+='<rect x="97" y="154" width="7" height="30" fill="#39adab"/>';
    for(let j=0;j<6;j++)s+=line(104,156+5*j,106+(j%2),156+5*j,'#adfff6',3);
  }
  if(mode===1){
    const z=state.first+state.focal;
    if(z<=state.end&&Math.abs(z-state.camera)>1.5){
      const x=X(z);
      s+=line(x,54,x,267,'#f2ecff',1.2,'5 5')+text(x,294,'F','#f2ecff',14);
    }
  }
  for(const b of beams){
    const coords=(sign,key='r')=>b.points.map(p=>fixed(X(p.z))+','+fixed(Y(sign*p[key])));
    s+='<polygon points="'+coords(1).concat(coords(-1).reverse()).join(' ')+'" fill="'+b.color+'" opacity=".11"/>';
    for(const a of [-1,1]){
      s+='<polyline fill="none" stroke="'+b.color+'" stroke-width="2.2" points="'+coords(a).join(' ')+'"/>';
      for(const h of [.28,.56,.82])s+='<polyline fill="none" stroke="'+b.color+'" opacity=".49" stroke-width="1.15" points="'+coords(a*h,'ray').join(' ')+'"/>';
    }
  }
  // Axis graduations remain fixed while dragging.
  s+=line(x0,313,x1,313,'#627397')+text(19,335,'z (mm)','#adbad9',14,'start');
  for(let z=0;z<=state.end;z++){
    let major=z%(state.end>60?10:5)===0;
    s+=line(X(z),313,X(z),major?323:318,'#8395bc');
    if(major)s+=text(X(z),341,z,'#bcc9e7',14);
  }
  if(mode)s+=handle('first','L1');
  if(mode===2)s+=handle('second','L2');
  s+=handle('camera',mode===2?'Receiver':'Sensor');
  graph.innerHTML=s;
}
function preview(canvas,b){
  const ctx=canvas.getContext('2d'),a=ctx.createImageData(160,128);
  const color=b.tip?[84,248,223]:[255,186,91];
  for(let j=0;j<128;j++)for(let i=0;i<160;i++){
    let r2=(i-79.5)**2+(j-63.5)**2;
    let I=Math.exp(-8*r2/(Math.max(2,b.d/.06)**2));
    const p=4*(j*160+i);
    for(let k=0;k<3;k++)a.data[p+k]=[16,19,38][k]*(1-I)+I*color[k];
    a.data[p+3]=255;
  }
  ctx.putImageData(a,0,0);
}
function render(){
  for(const [k,[label,lo,hi,step]] of Object.entries(bounds())){
    for(let el of [$(k),$(k+'Range')]){
      el.min=fixed(lo);el.max=fixed(hi);el.step=step;el.value=state[k];
    }
  }
  let beams=[];
  if($('bare').checked)beams.push(beam(false));
  if($('tip').checked)beams.push(beam(true));
  draw(beams);
  $('readout').innerHTML=beams.map(b=>{
    const formatted=b.d<.1?fixed(b.d*1000,1)+' µm':fixed(b.d)+' mm';
    const clipped=b.d>(axis?7.68:9.6);
    const stat=mode===2?'Receiver plane':clipped?'Wider than sensor':fixed(b.d/.015,1)+' px across';
    return '<div class="stat">'+(mode!==2?'<canvas aria-label="Normalised spot estimate" width="160" height="128"></canvas>':'')+
      '<div><span>'+b.name+' · '+fixed(b.angle)+'°</span><b>'+formatted+'</b><i class="'+(clipped&&mode!==2?'warning':'')+'">'+stat+'</i></div></div>';
  }).join('');
  document.querySelectorAll('#readout canvas').forEach((el,i)=>preview(el,beams[i]));
  let info;
  if(!mode){
    info='<strong>Direct propagation</strong>Glass to camera '+fixed(state.camera)+' mm. The metalens plane is 0.104 mm closer. '+(state.camera<17?'Check the far-field assumption at this spacing.':'Compare the fitted angles at two distances.');
  }else if(mode===1){
    const offset=state.camera-state.first-state.focal;
    info= Math.abs(offset)<.001?'<strong>At the back focal plane</strong>The sensor maps ray angle to position. Move L1 or the sensor to see the effect of defocus.':
     '<strong>'+fixed(Math.abs(offset))+' mm '+(offset>0?'past':'before')+' focus plane F</strong>Set the sensor to z = '+fixed(state.first+state.focal)+' mm for angular measurement.'+(state.first+state.focal>state.end?' Move L1 left to bring F onto the rail.':'');
  }else{
    let d=state.second-state.first;
    const ok=Math.abs(state.first-state.focal)<1e-6&&Math.abs(d-state.focal-16)<1e-6&&Math.abs(state.camera-state.second-16)<1e-6;
    info='<strong>'+(ok?'4f imaging condition':'Away from the 4f spacing')+'</strong>L2 has f = 16 mm. Set the three gaps to '+fixed(state.focal,1)+', '+fixed(state.focal+16,1)+' and 16 mm. Image size alone cannot establish coupling.';
  }
  $('note').innerHTML=info;
  $('scale').textContent=mode===2?'Receiver · 1/e² diameter':'Sensor · 1/e² diameter';
}
graph.addEventListener('pointerdown',e=>{
  let key=e.target.closest('[data-move]')?.dataset.move;
  if(!key)return;
  drag={key,id:e.pointerId,px:e.clientX,z:state[key]};
  graph.setPointerCapture(e.pointerId);e.preventDefault();
});
graph.addEventListener('pointermove',e=>{
  if(drag&&drag.id===e.pointerId)change(drag.key,drag.z+(e.clientX-drag.px)*850*state.end/((x1-x0)*graph.getBoundingClientRect().width));
});
graph.addEventListener('lostpointercapture',()=>drag=null);
document.querySelectorAll('[data-mode]').forEach(el=>el.onclick=()=>reset(+el.dataset.mode));
$('axisX').onclick=()=>setAxis(0);
$('axisY').onclick=()=>setAxis(1);
$('reset').onclick=()=>reset(mode);
for(const k of ['bare','tip'])$(k).onchange=()=>{
  if(!$('bare').checked&&!$('tip').checked)$(k==='bare'?'tip':'bare').checked=true;
  render();
};
$('export').onclick=()=>{
  const copy=graph.cloneNode(true);
  copy.setAttribute('viewBox','0 -46 850 445');
  copy.setAttribute('width',1700);copy.setAttribute('height',890);
  let title=['Direct','One lens','Relay'][mode]+' / 1550 nm / '+(axis?'y':'x')+' axis';
  if(mode)title+=' / f1 = '+state.focal+' mm';
  if(mode===2)title+=' / f2 = 16 mm';
  const positions=Object.keys(bounds()).filter(k=>!['angle','focal'].includes(k)).map(k=>bounds()[k][0].split(' ')[0]+' '+state[k]+' mm').join('   ·   ');
  copy.insertAdjacentHTML('beforeend','<rect x="0" y="-46" width="850" height="46" fill="#101326"/><rect x="0" y="356" width="850" height="43" fill="#101326"/>'+text(20,-15,title,'#ffffff',14,'start')+text(425,382,positions));
  let k=0;
  for(const tip of [false,true]){
    if($(tip?'tip':'bare').checked){
      const b=beam(tip);
      copy.insertAdjacentHTML('beforeend',text(500+k*160,-15,b.name+' '+fixed(b.angle)+'°',b.color,14,'start'));
      k++;
    }
  }
  const url=URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(copy)],{type:'image/svg+xml'}));
  const a=document.createElement('a');a.href=url;a.download='metalens-1550nm.svg';a.click();
  setTimeout(()=>URL.revokeObjectURL(url),2000);
};
function quick(){
  const L=+$('gap').value-Number($('sample').value);
  const D=+$('width').value*Number($('pitch').value)/1000;
  const theta=Math.atan(D/(2*L))*180/Math.PI;
  $('result').innerHTML=L>0&&+$('pitch').value>0&&+$('width').value>0&&Number.isFinite(D)?
    'Divergence half-angle<b>'+fixed(theta,3)+'°</b>'+fixed(2*theta,3)+'° full · '+fixed(D,3)+' mm diameter':
    'Enter positive values with the sensor beyond the sample.';
}
document.querySelectorAll('.fields input,.fields select').forEach(el=>el.oninput=quick);
quick();reset(1);
