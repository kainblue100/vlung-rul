import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';

const $=id=>document.getElementById(id);
const MODS=["hypoxia","proliferation","emt","angiogenesis","myeloid","epithelial"];
const MODCN={hypoxia:"缺氧",proliferation:"增殖",emt:"EMT",angiogenesis:"血管生成",myeloid:"髓系免疫",epithelial:"上皮"};
let DRUG=null,DEP=null,SPA=null,TREE=null,curMod="epithelial";

// ---------- 三维场景 ----------
const view=$('view');
const scene=new THREE.Scene(); scene.background=new THREE.Color(0x0d1117);
const cam=new THREE.PerspectiveCamera(42,1,1,6000);
const ren=new THREE.WebGLRenderer({antialias:true});
ren.setPixelRatio(Math.min(devicePixelRatio,2)); view.appendChild(ren.domElement);
const ctl=new OrbitControls(cam,ren.domElement);
scene.add(new THREE.AmbientLight(0xffffff,.85));
const dl=new THREE.DirectionalLight(0xffffff,.55); dl.position.set(1,1,1); scene.add(dl);
function resize(){const w=view.clientWidth,h=view.clientHeight;cam.aspect=w/h;cam.updateProjectionMatrix();ren.setSize(w,h);}
addEventListener('resize',resize);

async function loadTree(){
  const buf=await (await fetch('./data/rul_tree.bin')).arrayBuffer();
  const dv=new DataView(buf); const n=dv.getUint32(0,true);
  const seg=new Float32Array(buf,8,n*6);
  const att=new Float32Array(buf,8+n*6*4,n*4);
  return {n,seg,att};
}
let treeLines=null;
function drawTree(depByOrder){
  if(treeLines){scene.remove(treeLines);treeLines.geometry.dispose();}
  const {n,seg,att}=TREE;
  const pos=new Float32Array(n*6), col=new Float32Array(n*6);
  let maxd=0; for(const k in depByOrder) maxd=Math.max(maxd,depByOrder[k]);
  const c=new THREE.Color();
  for(let i=0;i<n;i++){
    for(let j=0;j<6;j++) pos[i*6+j]=seg[i*6+j];
    const order=att[i*4+1], isTB=att[i*4+3]>0.5;
    const key=isTB?0:order;
    const d=(depByOrder[key]||0)/(maxd||1);
    // 低沉积=暗蓝, 高沉积=橙红
    c.setHSL(0.62-0.62*Math.min(1,d), 0.75, 0.22+0.45*Math.min(1,d));
    for(let j=0;j<2;j++){col[i*6+j*3]=c.r;col[i*6+j*3+1]=c.g;col[i*6+j*3+2]=c.b;}
  }
  const g=new THREE.BufferGeometry();
  g.setAttribute('position',new THREE.BufferAttribute(pos,3));
  g.setAttribute('color',new THREE.BufferAttribute(col,3));
  treeLines=new THREE.LineSegments(g,new THREE.LineBasicMaterial({vertexColors:true}));
  scene.add(treeLines);
  g.computeBoundingSphere();
  const s=g.boundingSphere;
  cam.position.set(s.center.x+s.radius*1.9,s.center.y+s.radius*.6,s.center.z+s.radius*1.3);
  ctl.target.copy(s.center); ctl.update();
}

// ---------- 药代: 一室模型 + 一级吸收 ----------
function keFrom(t12){return Math.LN2/t12;}
function kaFromTmax(ke,tmax){ // 解 tmax=ln(ka/ke)/(ka-ke)
  let lo=ke*1.0001,hi=ke*500;
  for(let i=0;i<80;i++){const m=(lo+hi)/2; const t=Math.log(m/ke)/(m-ke); if(t>tmax) lo=m; else hi=m;}
  return (lo+hi)/2;
}
function conc(d,doseMg,t){ // uM
  const p=d.pk, ke=keFrom(p.t_half_h), ka=kaFromTmax(ke,Math.max(p.tmax_h,0.05));
  const doseUmol=doseMg*1000/p.mw_g_per_mol;          // umol
  const C0=p.bioavailability*doseUmol/p.vd_L;          // umol/L = uM
  return C0*(ka/(ka-ke))*(Math.exp(-ke*t)-Math.exp(-ka*t));
}
function drawPK(d,doseMg){
  const cv=$('pk'),w=cv.width=cv.clientWidth*2,h=cv.height=264,g=cv.getContext('2d');
  g.clearRect(0,0,w,h);
  const T=Math.min(d.pk.t_half_h*4,96), N=260;
  const ys=[];for(let i=0;i<=N;i++)ys.push(conc(d,doseMg,T*i/N));
  const cmax=Math.max(...ys)||1;
  g.strokeStyle='#30363d';g.lineWidth=2;
  for(let i=0;i<=4;i++){const y=h-18-(h-40)*i/4;g.beginPath();g.moveTo(44,y);g.lineTo(w-8,y);g.stroke();}
  g.strokeStyle='#58a6ff';g.lineWidth=3;g.beginPath();
  ys.forEach((v,i)=>{const x=44+(w-52)*i/N,y=h-18-(h-40)*v/cmax;i?g.lineTo(x,y):g.moveTo(x,y);});
  g.stroke();
  // EC50 线
  const ec=d.pd.ec50_um;
  if(ec<cmax){const y=h-18-(h-40)*ec/cmax;g.strokeStyle='#f0883e';g.setLineDash([7,5]);g.lineWidth=2;
    g.beginPath();g.moveTo(44,y);g.lineTo(w-8,y);g.stroke();g.setLineDash([]);
    g.fillStyle='#f0883e';g.font='20px sans-serif';g.fillText('EC50',50,y-7);}
  g.fillStyle='#8b949e';g.font='20px sans-serif';
  g.fillText(cmax.toFixed(3)+' µM',4,24); g.fillText('0',30,h-20);
  g.fillText(T.toFixed(0)+' h',w-62,h-2);
  // 指标
  const ke=keFrom(d.pk.t_half_h);
  const auc=d.pk.bioavailability*(doseMg*1000/d.pk.mw_g_per_mol)/d.pk.vd_L/ke;
  const frac=1-d.pk.protein_bound;
  const tOverEc=ys.filter(v=>v>ec).length/N*T;
  $('pktab').innerHTML=`
   <tr><td>峰浓度 Cmax</td><td>${cmax.toFixed(3)} µM</td></tr>
   <tr><td>游离峰浓度<td>${(cmax*frac).toFixed(4)} µM</td></tr>
   <tr><td>AUC(0→∞)</td><td>${auc.toFixed(2)} µM·h</td></tr>
   <tr><td>高于 EC50 的时长</td><td>${tOverEc.toFixed(1)} h</td></tr>
   <tr><td class="n" colspan="2">一室模型+一级吸收。半衰期/Vd/清除率取自说明书；
       EC50 为细胞系类别值，非本例实测。游离分数按蛋白结合 ${(d.pk.protein_bound*100).toFixed(1)}% 换算。</td></tr>`;
}

// ---------- 沉积 ----------
function showDeposition(d){
  const inh = d.route.indexOf('吸入')>=0;
  $('aer').style.display = inh?'block':'none';
  $('depH').textContent = inh?'气道逐级沉积':'经血流灌注递送';
  if(!inh){
    $('depbox').innerHTML=`<table>
      <tr><td>递送方式</td><td>动脉树灌注</td></tr>
      <tr><td>区内衰减</td><td>exp(−d/150µm)</td></tr>
      <tr><td class="n" colspan="2">${DRUG.delivery.iv_perfusion.model}。
      扩散长度 150 µm 取自实体瘤氧/药物扩散极限 100–200 µm。
      本例动静脉分离存在偏倚（动脉 68.8%／静脉 27.2%，解剖上应大致相当），所以灌注区划分不可靠。</td></tr></table>`;
    drawTree({});return;
  }
  const mm=[1,3,5][+$('mmad').value]; $('mmadL').textContent=mm.toFixed(1)+' µm';
  const r=DEP.results.find(x=>Math.abs(x.mmad_um-mm)<0.01);
  const by={}; r.per_order.forEach(o=>by[o.order]=o.deposited);
  drawTree(by);
  const top=[...r.per_order].sort((a,b)=>b.deposited-a.deposited).slice(0,6);
  $('depbox').innerHTML=`<table>
    <tr><td>树内总沉积</td><td>${(r.total_deposited*100).toFixed(1)} %</td></tr>
    <tr><td>穿过传导气道到达肺泡</td><td>${(r.reaching_alveoli*100).toFixed(1)} %</td></tr>
    <tr><td class="n" colspan="2">右上叶分得全肺流量的 ${(DEP.rul_share*100).toFixed(1)}%（按体积份额）。
    颜色：蓝=沉积少，橙红=沉积多。</td></tr>
    <tr><td colspan="2" style="padding-top:9px;color:#8b949e">沉积最多的几级</td></tr>
    ${top.map(o=>`<tr><td>${o.order===0?'终末细支气管':'Horsfield '+o.order+' 级'} <span class="n">(${o.n} 段, D=${o.d_mm} mm, U=${o.U_ms} m/s)</span></td><td>${(o.deposited*100).toFixed(2)} %</td></tr>`).join('')}
    <tr><td class="n" colspan="2">未计入口咽部截留——实际吸入剂量在到达气管前已损失相当部分，
    所以上面的百分比是“进入右上叶的那部分气溶胶”的分配，不是标示剂量的分配。</td></tr></table>`;
}

// ---------- 空间转录组散点 ----------
function drawSpatial(){
  if(!SPA)return;
  const s=SPA.sections[+$('sec').value], cv=$('sp'), g=cv.getContext('2d');
  const W=cv.width=cv.clientWidth*2, H=cv.height=W;
  g.fillStyle='#0d1117';g.fillRect(0,0,W,H);
  const v=s[curMod], xs=s.x, ys=s.y;
  const x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
  const sc=Math.min((W-30)/(x1-x0||1),(H-30)/(y1-y0||1));
  const lo=Math.min(...v), hi=Math.max(...v);
  for(let i=0;i<xs.length;i++){
    const t=(v[i]-lo)/((hi-lo)||1);
    const c=new THREE.Color().setHSL(0.62-0.62*t,0.78,0.25+0.42*t);
    g.fillStyle=`rgb(${c.r*255|0},${c.g*255|0},${c.b*255|0})`;
    g.beginPath();g.arc(15+(xs[i]-x0)*sc,15+(ys[i]-y0)*sc,3.6,0,6.3);g.fill();
  }
  g.fillStyle='#8b949e';g.font='22px sans-serif';
  g.fillText(`${MODCN[curMod]}  ${lo.toFixed(2)} → ${hi.toFixed(2)}`,12,H-12);
  const st=s[curMod+'_stats'];
  $('secmeta').innerHTML=`${s.label}：${s.n_total} 个 spot（显示 ${s.n_shown} 个），
    ${MODCN[curMod]} 均值 ${st.mean.toFixed(3)} ± ${st.sd.toFixed(3)}，
    基因覆盖 ${s.gene_coverage[curMod]}。视野约 ${((Math.max(...xs)-Math.min(...xs))/1000).toFixed(1)}×${((Math.max(...ys)-Math.min(...ys))/1000).toFixed(1)} mm。
    来源 GEO GSE343118（10x Visium FFPE）。`;
}

// ---------- 初始化 ----------
function refresh(){
  const d=DRUG.drugs[$('drug').value];
  const base=d.dose_mg||(d.dose_mg_per_m2*DRUG.patient.bsa_m2);
  const doseMg=base*(+$('dose').value)/100;
  $('doseL').textContent=doseMg.toFixed(0)+' mg';
  $('drugmeta').textContent=`${d.class} · ${d.route} · 标示剂量 ${d.dose_mg?d.dose_mg+' mg':d.dose_mg_per_m2+' mg/m² ×'+DRUG.patient.bsa_m2+' m²'} · ${d.dose_source}`;
  drawPK(d,doseMg); showDeposition(d);
}
(async()=>{
  resize();
  [DRUG,DEP,TREE]=await Promise.all([
    fetch('./data/drug_model.json').then(r=>r.json()),
    fetch('./data/deposition.json').then(r=>r.json()),
    loadTree()]);
  $('drug').innerHTML=Object.entries(DRUG.drugs).map(([k,v])=>`<option value="${k}">${k} · ${v.class}</option>`).join('');
  $('gaps').innerHTML=DRUG.data_gaps_for_real_calibration.map(s=>`<li>${s}</li>`).join('');
  ['drug','dose','mmad'].forEach(id=>$(id).addEventListener('input',refresh));
  refresh();
  try{
    SPA=await fetch('./data/spatial_luad.json').then(r=>r.json());
    $('sec').innerHTML=SPA.sections.map((s,i)=>`<option value="${i}">${s.label}</option>`).join('');
    $('chips').innerHTML=MODS.map(m=>`<span class="chip${m===curMod?' on':''}" data-m="${m}">${MODCN[m]}</span>`).join('');
    $('chips').addEventListener('click',e=>{const m=e.target.dataset.m;if(!m)return;
      curMod=m;[...$('chips').children].forEach(c=>c.classList.toggle('on',c.dataset.m===m));drawSpatial();});
    $('sec').addEventListener('change',drawSpatial);
    drawSpatial();
  }catch(e){ $('secmeta').textContent='空间转录组数据尚未生成（data/spatial_luad.json）。'; }
  (function loop(){requestAnimationFrame(loop);ctl.update();ren.render(scene,cam);})();
})();
