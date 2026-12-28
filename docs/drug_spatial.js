import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
const $=id=>document.getElementById(id);
const MODS=["hypoxia","proliferation","emt","angiogenesis","myeloid","epithelial"];
const MODCN={hypoxia:"缺氧",proliferation:"增殖",emt:"EMT",angiogenesis:"血管生成",myeloid:"髓系免疫",epithelial:"上皮"};
let DRUG,DEP,SPA,TREE,DEL,REG,curMod="epithelial";

const view=$('view');
const scene=new THREE.Scene(); scene.background=new THREE.Color(0x0d1117);
const cam=new THREE.PerspectiveCamera(42,1,.05,8000);
const ren=new THREE.WebGLRenderer({antialias:true});
ren.setPixelRatio(Math.min(devicePixelRatio,2)); view.appendChild(ren.domElement);
const ctl=new OrbitControls(cam,ren.domElement);
scene.add(new THREE.AmbientLight(0xffffff,.9));
const dl=new THREE.DirectionalLight(0xffffff,.5); dl.position.set(1,1,1); scene.add(dl);
function resize(){const w=view.clientWidth,h=view.clientHeight;cam.aspect=w/h;cam.updateProjectionMatrix();ren.setSize(w,h);}
addEventListener('resize',resize);

const organ=new THREE.Group(), micro=new THREE.Group();
scene.add(organ); scene.add(micro); micro.visible=false;

async function loadTree(){
  const buf=await (await fetch('./data/rul_tree.bin')).arrayBuffer();
  const n=new DataView(buf).getUint32(0,true);
  return {n,seg:new Float32Array(buf,8,n*6),att:new Float32Array(buf,8+n*6*4,n*4)};
}
let treeLines=null, center=new THREE.Vector3(), radius=1;
function drawTree(depByOrder){
  if(treeLines){organ.remove(treeLines);treeLines.geometry.dispose();}
  const {n,seg,att}=TREE, pos=new Float32Array(n*6), col=new Float32Array(n*6);
  let maxd=0; for(const k in depByOrder) maxd=Math.max(maxd,depByOrder[k]);
  const c=new THREE.Color();
  for(let i=0;i<n;i++){
    for(let j=0;j<6;j++) pos[i*6+j]=seg[i*6+j];
    const order=att[i*4+1], kind=att[i*4+3];
    let d=0;
    if(maxd>0) d=(depByOrder[kind>0?0:order]||0)/maxd;
    if(kind===2){ c.setHSL(0.58,0.30,0.26+0.30*d); }        // 小叶内传导段
    else if(kind===1){ c.setHSL(0.50,0.45,0.30+0.40*d); }   // 终末细支气管
    else c.setHSL(0.62-0.62*Math.min(1,d),0.75,0.24+0.46*Math.min(1,d));
    for(let j=0;j<2;j++){col[i*6+j*3]=c.r;col[i*6+j*3+1]=c.g;col[i*6+j*3+2]=c.b;}
  }
  const g=new THREE.BufferGeometry();
  g.setAttribute('position',new THREE.BufferAttribute(pos,3));
  g.setAttribute('color',new THREE.BufferAttribute(col,3));
  treeLines=new THREE.LineSegments(g,new THREE.LineBasicMaterial({vertexColors:true,transparent:true,opacity:.85}));
  organ.add(treeLines); g.computeBoundingSphere();
  center.copy(g.boundingSphere.center); radius=g.boundingSphere.radius;
}

// ---------- 递送路径与药物粒子 ----------
let pathCurve=null, pathLine=null, pill=null, trail=null;
function buildPath(){
  const pts=DEL.path.pts.map(p=>new THREE.Vector3(p[0],p[1],p[2]));
  pathCurve=new THREE.CatmullRomCurve3(pts);
  const g=new THREE.BufferGeometry().setFromPoints(pathCurve.getPoints(260));
  pathLine=new THREE.Line(g,new THREE.LineBasicMaterial({color:0xf0883e,transparent:true,opacity:.75}));
  organ.add(pathLine);
  pill=new THREE.Mesh(new THREE.SphereGeometry(radius*0.012,16,12),
      new THREE.MeshBasicMaterial({color:0xffc078}));
  organ.add(pill); pill.visible=false;
  const tg=new THREE.BufferGeometry();
  tg.setAttribute('position',new THREE.BufferAttribute(new Float32Array(120*3),3));
  trail=new THREE.Line(tg,new THREE.LineBasicMaterial({color:0xffd9a0,transparent:true,opacity:.55}));
  organ.add(trail); trail.visible=false;
}

// ---------- 细胞尺度 ----------
let alvMesh,tumMesh,immMesh,immBase=[],tumBase=[],immPhase=[];
function buildMicro(){
  const P=DEL.patch, S=radius*0.9/P.size_mm;    // 放大到与器官同量级便于镜头过渡
  const dummy=new THREE.Object3D();
  const alv=new THREE.InstancedMesh(new THREE.SphereGeometry(P.r_mm*S*0.92,12,8),
     new THREE.MeshStandardMaterial({color:0x2a3340,roughness:.95,transparent:true,opacity:.16}),P.alveoli.length);
  P.alveoli.forEach((p,i)=>{dummy.position.set(p[0]*S,p[1]*S,p[2]*S);dummy.updateMatrix();alv.setMatrixAt(i,dummy.matrix);});
  micro.add(alv); alvMesh=alv;
  const tum=new THREE.InstancedMesh(new THREE.SphereGeometry(P.r_mm*S*0.11,10,8),
     new THREE.MeshStandardMaterial({color:0xd66b6b,roughness:.6}),P.tumor.length);
  P.tumor.forEach((p,i)=>{tumBase.push([p[0]*S,p[1]*S,p[2]*S]);});
  micro.add(tum); tumMesh=tum;
  const imm=new THREE.InstancedMesh(new THREE.SphereGeometry(P.r_mm*S*0.086,10,8),
     new THREE.MeshStandardMaterial({color:0x6fd3a0,emissive:0x1b4d35,roughness:.5}),P.immune.length);
  P.immune.forEach((p,i)=>{immBase.push([p[0]*S,p[1]*S,p[2]*S]);immPhase.push(Math.random()*6.283);});
  micro.add(imm); immMesh=imm;
  micro.position.copy(new THREE.Vector3(...DEL.target.center));
  updateMicro(0,1);
}
function updateMicro(t,shrink){
  const d=new THREE.Object3D();
  tumBase.forEach((p,i)=>{d.position.set(p[0]*shrink,p[1]*shrink,p[2]*shrink);d.updateMatrix();tumMesh.setMatrixAt(i,d.matrix);});
  tumMesh.instanceMatrix.needsUpdate=true;
  // 免疫细胞向肿瘤核心缓慢趋化并环绕 —— 速度由髓系模块因子决定
  const k=DEL.patch.driven_by.myeloid_factor;
  immBase.forEach((p,i)=>{
    const ph=immPhase[i]+t*(0.25+0.9*k);
    const pull=0.35*k*(1-Math.exp(-t*0.12));
    const x=p[0]*(1-pull)+Math.cos(ph)*0.012*radius;
    const y=p[1]*(1-pull)+Math.sin(ph)*0.012*radius;
    const z=p[2]*(1-pull)+Math.sin(ph*0.7)*0.010*radius;
    d.position.set(x,y,z);d.updateMatrix();immMesh.setMatrixAt(i,d.matrix);
  });
  immMesh.instanceMatrix.needsUpdate=true;
}

// ---------- 药代 ----------
const keF=t12=>Math.LN2/t12;
function kaF(ke,tmax){let lo=ke*1.0001,hi=ke*500;for(let i=0;i<80;i++){const m=(lo+hi)/2;(Math.log(m/ke)/(m-ke)>tmax)?lo=m:hi=m;}return (lo+hi)/2;}
function conc(d,doseMg,t){ // 多剂量叠加 (线性药代)
  const p=d.pk,ke=keF(p.t_half_h),ka=kaF(ke,Math.max(p.tmax_h,.05));
  const C0=p.bioavailability*(doseMg*1000/p.mw_g_per_mol)/p.vd_L;
  const iv=d.interval_h||24; let C=0;
  for(let n=0;n*iv<=t&&n<400;n++){const dt=t-n*iv;
    C+=C0*(ka/(ka-ke))*(Math.exp(-ke*dt)-Math.exp(-ka*dt));}
  return Math.max(C,0);}
function drawPK(d,doseMg,mark){
  const cv=$('pk'),w=cv.width=cv.clientWidth*2,h=cv.height=264,g=cv.getContext('2d');
  g.clearRect(0,0,w,h);
  const T=Math.min(d.pk.t_half_h*4,96),N=260,ys=[];
  for(let i=0;i<=N;i++)ys.push(conc(d,doseMg,T*i/N));
  const cmax=Math.max(...ys)||1;
  g.strokeStyle='#30363d';g.lineWidth=2;
  for(let i=0;i<=4;i++){const y=h-18-(h-40)*i/4;g.beginPath();g.moveTo(44,y);g.lineTo(w-8,y);g.stroke();}
  g.strokeStyle='#58a6ff';g.lineWidth=3;g.beginPath();
  ys.forEach((v,i)=>{const x=44+(w-52)*i/N,y=h-18-(h-40)*v/cmax;i?g.lineTo(x,y):g.moveTo(x,y);});g.stroke();
  const ec=d.pd.ec50_um;
  if(ec<cmax){const y=h-18-(h-40)*ec/cmax;g.strokeStyle='#f0883e';g.setLineDash([7,5]);g.lineWidth=2;
    g.beginPath();g.moveTo(44,y);g.lineTo(w-8,y);g.stroke();g.setLineDash([]);
    g.fillStyle='#f0883e';g.font='20px sans-serif';g.fillText('EC50',50,y-7);}
  if(mark!=null&&mark<=T){const x=44+(w-52)*mark/T;g.strokeStyle='#e6edf3';g.lineWidth=2;
    g.beginPath();g.moveTo(x,20);g.lineTo(x,h-18);g.stroke();}
  g.fillStyle='#8b949e';g.font='20px sans-serif';
  g.fillText(cmax.toFixed(3)+' µM',4,24);g.fillText('0',30,h-20);g.fillText(T.toFixed(0)+' h',w-62,h-2);
  const ke=keF(d.pk.t_half_h);
  const auc=d.pk.bioavailability*(doseMg*1000/d.pk.mw_g_per_mol)/d.pk.vd_L/ke;
  const tOver=ys.filter(v=>v>ec).length/N*T;
  $('pktab').innerHTML=`<tr><td>峰浓度 Cmax</td><td>${cmax.toFixed(3)} µM</td></tr>
   <tr><td>游离峰浓度</td><td>${(cmax*(1-d.pk.protein_bound)).toFixed(4)} µM</td></tr>
   <tr><td>单剂 AUC(0→∞)</td><td>${auc.toFixed(2)} µM·h</td></tr>
   <tr><td>高于 EC50 的时长</td><td>${tOver.toFixed(1)} h</td></tr>
   <tr><td class="n" colspan="2">一室模型+一级吸收。半衰期/Vd/清除率取自说明书；EC50 为细胞系类别值，非本例实测。曲线为<b>多剂量叠加</b>（按各药给药间隔）。</td></tr>`;
  return {cmax,T};
}
// 肿瘤相对体积: logistic 生长 + Emax 杀伤
function tumorVolume(d,doseMg,hours,vdtDays){
  const kg=Math.LN2/(vdtDays*24); let V=1;
  const dt=1.0;
  for(let t=0;t<hours;t+=dt){
    const C=conc(d,doseMg,t), pd=d.pd;
    const kill=t>pd.delay_h ? pd.emax_kill_per_h*Math.pow(C,pd.hill)/(Math.pow(pd.ec50_um,pd.hill)+Math.pow(C,pd.hill)) : 0;
    V+=dt*(kg*V*(1-V/8)-kill*V);
    if(V<1e-4){V=1e-4;break;}
  }
  return V;
}

// ---------- 沉积 ----------
function showDeposition(d){
  const inh=d.route.indexOf('吸入')>=0;
  $('aer').style.display=inh?'block':'none';
  $('depH').textContent=inh?'气道逐级沉积':'经血流灌注递送';
  if(!inh){
    $('depbox').innerHTML=`<table><tr><td>递送方式</td><td>动脉树灌注</td></tr>
     <tr><td>区内衰减</td><td>exp(−d/150µm)</td></tr>
     <tr><td class="n" colspan="2">${DRUG.delivery.iv_perfusion.model}。扩散长度 150 µm 取自实体瘤扩散极限 100–200 µm。
     本例动静脉分离有偏倚（动脉 68.8%／静脉 27.2%），灌注区划分不可靠。</td></tr></table>`;
    drawTree({});return;
  }
  const mm=[1,3,5][+$('mmad').value]; $('mmadL').textContent=mm.toFixed(1)+' µm';
  const r=DEP.results.find(x=>Math.abs(x.mmad_um-mm)<.01), by={};
  r.per_order.forEach(o=>by[o.order]=o.deposited);
  drawTree(by);
  const top=[...r.per_order].sort((a,b)=>b.deposited-a.deposited).slice(0,5);
  $('depbox').innerHTML=`<table><tr><td>树内总沉积</td><td>${(r.total_deposited*100).toFixed(1)} %</td></tr>
   <tr><td>穿过传导气道到达肺泡</td><td>${(r.reaching_alveoli*100).toFixed(1)} %</td></tr>
   <tr><td class="n" colspan="2">右上叶分得全肺流量的 ${(DEP.rul_share*100).toFixed(1)}%。蓝=沉积少，橙红=沉积多。</td></tr>
   ${top.map(o=>`<tr><td>${o.order===0?'终末细支气管':'Horsfield '+o.order+' 级'} <span class="n">(${o.n} 段, D=${o.d_mm} mm)</span></td><td>${(o.deposited*100).toFixed(2)} %</td></tr>`).join('')}
   <tr><td class="n" colspan="2">未计入口咽部截留，故这是“进入右上叶那部分气溶胶”的分配，不是标示剂量的分配。</td></tr></table>`;
}

// ---------- 空间转录组 ----------
function drawSpatial(){
  if(!SPA)return;
  const s=SPA.sections[+$('sec').value],cv=$('sp'),g=cv.getContext('2d');
  const W=cv.width=cv.clientWidth*2,H=cv.height=W;
  g.fillStyle='#0d1117';g.fillRect(0,0,W,H);
  const v=s[curMod],xs=s.x,ys=s.y;
  const x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
  const sc=Math.min((W-30)/(x1-x0||1),(H-30)/(y1-y0||1));
  const lo=Math.min(...v),hi=Math.max(...v),c=new THREE.Color();
  for(let i=0;i<xs.length;i++){
    const t=(v[i]-lo)/((hi-lo)||1); c.setHSL(0.62-0.62*t,0.78,0.25+0.42*t);
    g.fillStyle=`rgb(${c.r*255|0},${c.g*255|0},${c.b*255|0})`;
    g.beginPath();g.arc(15+(xs[i]-x0)*sc,15+(ys[i]-y0)*sc,4.2,0,6.3);g.fill();
  }
  g.fillStyle='#8b949e';g.font='22px sans-serif';
  g.fillText(`${MODCN[curMod]}  ${lo.toFixed(2)} → ${hi.toFixed(2)}`,12,H-12);
  const st=s[curMod+'_stats'];
  $('secmeta').innerHTML=`${s.label}：${s.n_total} 个 spot（显示 ${s.n_shown}），
    ${MODCN[curMod]} 均值 ${st.mean.toFixed(3)} ± ${st.sd.toFixed(3)}，基因覆盖 ${s.gene_coverage[curMod]}。
    来源 GEO GSE343118（10x Visium FFPE）。`;
}

// ---------- 动画控制 ----------
const PH={IDLE:0,TRAVEL:1,ZOOM:2,CELL:3};
let phase=PH.IDLE, T=0, playing=false, lastMs=0, hours=0;
const TRAVEL_S=7, ZOOM_S=3;
const sm=(a,b,x)=>{const u=Math.min(1,Math.max(0,(x-a)/(b-a)));return u*u*(3-2*u);};
function setPhase(p){
  phase=p;
  micro.visible=(p>=PH.ZOOM);
  if(treeLines) treeLines.material.opacity=(p===PH.CELL)?0.10:0.85;
  if(pathLine) pathLine.material.opacity=(p===PH.CELL)?0.08:0.75;
  pill.visible=(p===PH.TRAVEL||p===PH.ZOOM); trail.visible=pill.visible;
  $('phase').textContent=['待机','药物沿气道树推进','推近至腺泡尺度','细胞尺度 · 免疫浸润与药效'][p];
}
function tick(dt){
  if(!playing)return;
  const ts=+$('tscale').value;      // 1 秒 = ts 分钟(TRAVEL) / 小时(CELL)
  T+=dt;
  const tgt=new THREE.Vector3(...DEL.target.center);
  if(phase===PH.TRAVEL){
    const u=Math.min(1,T/TRAVEL_S);
    const p=pathCurve.getPointAt(u); pill.position.copy(p);
    const arr=trail.geometry.attributes.position.array;
    for(let i=0;i<120;i++){const q=pathCurve.getPointAt(Math.max(0,u-i/120*0.12));
      arr[i*3]=q.x;arr[i*3+1]=q.y;arr[i*3+2]=q.z;}
    trail.geometry.attributes.position.needsUpdate=true;
    const look=pathCurve.getPointAt(Math.min(1,u+0.02));
    ctl.target.lerp(p,0.18);
    cam.position.lerp(p.clone().add(look.clone().sub(p).normalize().multiplyScalar(-radius*0.18))
       .add(new THREE.Vector3(0,radius*0.08,radius*0.10)),0.12);
    $('clock').textContent=`推进 ${(u*DEL.path.total_len_mm).toFixed(0)} / ${DEL.path.total_len_mm.toFixed(0)} mm`;
    if(u>=1){T=0;setPhase(PH.ZOOM);}
  } else if(phase===PH.ZOOM){
    const u=sm(0,ZOOM_S,T);
    micro.scale.setScalar(0.05+0.95*u);
    ctl.target.lerp(tgt,0.15);
    const want=tgt.clone().add(new THREE.Vector3(radius*(0.55*(1-u)+0.80*u),radius*(0.22*(1-u)+0.45*u),radius*(0.30*(1-u)+0.80*u)));
    cam.position.lerp(want,0.1);
    $('clock').textContent=`推近 ×${(1/(1.02-u)).toFixed(1)}`;
    if(T>=ZOOM_S){T=0;hours=0;setPhase(PH.CELL);}
  } else if(phase===PH.CELL){
    hours+=dt*ts;
    const d=DRUG.drugs[$('drug').value];
    const base=d.dose_mg||(d.dose_mg_per_m2*DRUG.patient.bsa_m2);
    const doseMg=base*(+$('dose').value)/100;
    const vdt=+$('vdt').value;
    const V=tumorVolume(d,doseMg,hours,vdt);
    updateMicro(hours/24,Math.cbrt(Math.max(V,1e-4)));
    ctl.target.lerp(tgt,0.1);
    // 显式保持观察距离, 让整片腺泡入画 (patch 跨度约 radius*0.9)
    const want=tgt.clone().add(new THREE.Vector3(radius*0.80,radius*0.45,radius*0.80));
    if(cam.position.distanceTo(tgt)<radius*0.9) cam.position.lerp(want,0.08);
    $('clock').textContent=`药效 T = ${(hours/24).toFixed(2)} 天 · 病灶相对体积 ${(V*100).toFixed(1)}%`;
    $('vol').textContent=`${(V*100).toFixed(1)}%`;
    drawPK(d,doseMg,hours);
    if(hours>24*30){playing=false;$('play').textContent='▶ 重放';}
  }
}
function startDemo(){
  T=0;hours=0;playing=true;$('play').textContent='⏸ 暂停';
  micro.scale.setScalar(0.05); setPhase(PH.TRAVEL);
}

function refresh(){
  const d=DRUG.drugs[$('drug').value];
  const base=d.dose_mg||(d.dose_mg_per_m2*DRUG.patient.bsa_m2);
  const doseMg=base*(+$('dose').value)/100;
  $('doseL').textContent=doseMg.toFixed(0)+' mg';
  $('drugmeta').textContent=`${d.class} · ${d.route} · 标示剂量 ${d.dose_mg?d.dose_mg+' mg':d.dose_mg_per_m2+' mg/m²'} · ${d.dose_source}`;
  drawPK(d,doseMg,phase===PH.CELL?hours:null); showDeposition(d);
}
(async()=>{
  resize();
  [DRUG,DEP,TREE,DEL]=await Promise.all([
    fetch('./data/drug_model.json').then(r=>r.json()),
    fetch('./data/deposition.json').then(r=>r.json()),
    loadTree(), fetch('./data/delivery.json').then(r=>r.json())]);
  $('drug').innerHTML=Object.entries(DRUG.drugs).map(([k,v])=>`<option value="${k}">${k} · ${v.class}</option>`).join('');
  $('gaps').innerHTML=DRUG.data_gaps_for_real_calibration.map(s=>`<li>${s}</li>`).join('');
  drawTree({}); buildPath(); buildMicro();
  cam.position.set(center.x+radius*1.9,center.y+radius*.6,center.z+radius*1.3);
  ctl.target.copy(center); ctl.update();
  $('pathinfo').innerHTML=`路径 ${DEL.path.pts.length-1} 段 · 全长 ${DEL.path.total_len_mm.toFixed(0)} mm ·
    直径 ${DEL.path.d_mm[0].toFixed(2)} → ${DEL.path.d_mm[DEL.path.d_mm.length-1].toFixed(3)} mm ·
    Horsfield ${DEL.path.orders[0]} → ${DEL.path.orders[DEL.path.orders.length-1]} 级`;
  $('celldrv').innerHTML=`肺泡 ${DEL.patch.alveoli.length} 个（直径 325 µm）· 肿瘤细胞 ${DEL.patch.tumor.length} ·
    髓系细胞 ${DEL.patch.immune.length}。细胞<b>数量</b>由 ${DEL.patch.driven_by.section} 的模块评分换算
    （髓系因子 ${DEL.patch.driven_by.myeloid_factor}，上皮 ${DEL.patch.driven_by.epithelial_factor}），
    <b>位置是构造的，不是实测坐标</b>。`;
  ['drug','dose','mmad','vdt'].forEach(id=>$(id).addEventListener('input',refresh));
  $('play').onclick=()=>{ if(phase===PH.IDLE||!playing&&phase===PH.CELL&&hours>24*30){startDemo();}
    else {playing=!playing;$('play').textContent=playing?'⏸ 暂停':'▶ 继续';} };
  $('reset').onclick=()=>{playing=false;setPhase(PH.IDLE);micro.scale.setScalar(0.05);
    $('play').textContent='▶ 播放';$('clock').textContent='';
    cam.position.set(center.x+radius*1.9,center.y+radius*.6,center.z+radius*1.3);ctl.target.copy(center);};
  refresh(); setPhase(PH.IDLE);
  try{
    SPA=await fetch('./data/spatial_luad.json').then(r=>r.json());
    REG=await fetch('./data/registration.json').then(r=>r.json());
    $('sec').innerHTML=SPA.sections.map((s,i)=>`<option value="${i}">${s.label}</option>`).join('');
    $('chips').innerHTML=MODS.map(m=>`<span class="chip${m===curMod?' on':''}" data-m="${m}">${MODCN[m]}</span>`).join('');
    $('chips').addEventListener('click',e=>{const m=e.target.dataset.m;if(!m)return;curMod=m;
      [...$('chips').children].forEach(c=>c.classList.toggle('on',c.dataset.m===m));drawSpatial();});
    $('sec').addEventListener('change',drawSpatial); drawSpatial();
    $('regtab').innerHTML=REG.sections.map(r=>`<tr><td>${r.label}</td><td></td></tr>
      <tr><td class="n">落在 RUL 外 / 落进气道腔</td><td>${r.out_of_rul_pct}% / ${r.in_airway_lumen_pct}%</td></tr>
      <tr><td class="n">r(血管生成, 到血管距离)</td><td>${r.r_angiogenesis_vs_dvessel>=0?'+':''}${r.r_angiogenesis_vs_dvessel}</td></tr>
      <tr><td class="n">r(缺氧, 到血管距离)</td><td>${r.r_hypoxia_vs_dvessel>=0?'+':''}${r.r_hypoxia_vs_dvessel}</td></tr>`).join('');
    $('regnote').textContent=REG.negative_control+' '+REG.unquantifiable_error;
    $('regchoice').innerHTML=REG.arbitrary_choices.map(s=>`<li>${s}</li>`).join('');
  }catch(e){ $('secmeta').textContent='空间转录组数据未加载。'; }
  try{
    const txt=await (await fetch('./data/ais_mia.csv')).text();
    const L=txt.trim().split('\n'), H=L[0].split(',');
    const rows=L.slice(1).map(l=>Object.fromEntries(l.split(',').map((v,i)=>[H[i],v])));
    const cv=$('stage'),g=cv.getContext('2d'); const W=cv.width=cv.clientWidth*2,Hh=cv.height=300;
    g.fillStyle='#0d1117';g.fillRect(0,0,W,Hh);
    const vals=rows.map(r=>+r.emt), lo=Math.min(...vals), hi=Math.max(...vals);
    rows.forEach((r,i)=>{
      const x=50+(W-70)*(i/(rows.length-1)), y=Hh-30-(Hh-60)*((+r.emt)-lo)/((hi-lo)||1);
      g.fillStyle=r.stage==='AIS'?'#f0883e':'#58a6ff';
      g.beginPath();g.arc(x,y,7,0,6.3);g.fill();
    });
    g.fillStyle='#8b949e';g.font='20px sans-serif';
    g.fillText('EMT 模块评分 · 橙=AIS(2例) 蓝=MIA(18例)',14,22);
    g.fillText(lo.toFixed(2),4,Hh-24);g.fillText(hi.toFixed(2),4,42);
    $('stagenote').innerHTML=`GEO GSE300827，20 例浸润前病变，163,420 个 spot。
      <b>两例 AIS 的 EMT 评分 ${(+rows.find(r=>r.stage==='AIS').emt).toFixed(3)} 与
      ${(+rows.filter(r=>r.stage==='AIS')[1].emt).toFixed(3)}，几乎横跨整个 MIA 范围。</b>
      n=2 支撑不了任何分期结论，按 spot 合并检验会得到极小 p 值，但那是伪重复。本页只陈列各样本值。`;
  }catch(e){ $('stagenote').textContent='分期数据未加载。'; }
  let last=performance.now();
  (function loop(now){requestAnimationFrame(loop);
    const dt=Math.min(.05,(now-last)/1000); last=now;
    tick(dt); ctl.update(); ren.render(scene,cam);})(last);
})();
