import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
const $=id=>document.getElementById(id), D='./data/';
let PROV,GEN,ORG,DEL,MAN, genCanvas=[], lesMin,lesSize,bboxMin,bboxSize, pcurve, ctr;

const view=$('view');
const scene=new THREE.Scene(); scene.background=new THREE.Color(0x0a0d12);
const cam=new THREE.PerspectiveCamera(45,1,0.004,6000);
const ren=new THREE.WebGLRenderer({antialias:true});
ren.setPixelRatio(Math.min(devicePixelRatio,1.75)); view.appendChild(ren.domElement);
const ctl=new OrbitControls(cam,ren.domElement); ctl.enableDamping=true; ctl.dampingFactor=.09;
scene.add(new THREE.AmbientLight(0xffffff,.95));
const dl=new THREE.DirectionalLight(0xffffff,.65); dl.position.set(1,1.2,.8); scene.add(dl);
function resize(){const w=view.clientWidth,h=view.clientHeight;cam.aspect=w/h;cam.updateProjectionMatrix();ren.setSize(w,h);}
addEventListener('resize',resize);
const root=new THREE.Group(); scene.add(root);

async function loadMesh(n){
  const [buf,meta]=await Promise.all([fetch(D+n+'.bin').then(r=>r.arrayBuffer()),fetch(D+n+'.json').then(r=>r.json())]);
  const dv=new DataView(buf),nv=dv.getUint32(0,true),nf=dv.getUint32(4,true);
  const g=new THREE.BufferGeometry();
  g.setAttribute('position',new THREE.BufferAttribute(new Float32Array(buf,8,nv*3).slice(),3));
  g.setIndex(new THREE.BufferAttribute(new Uint32Array(buf,8+nv*12,nf*3).slice(),1));
  g.computeVertexNormals(); return {g,meta};
}
// ---------- 图层注册: key -> {obj, 证据等级, 可见尺度区间 mm} ----------
const L={};
function reg(key,label,obj,ev,range,note){ L[key]={obj,label,ev,range,note,user:true}; root.add(obj); }

function meshMat(c,op,wire){ return new THREE.MeshStandardMaterial({color:new THREE.Color(...c),
  transparent:true,opacity:op,roughness:.9,metalness:0,depthWrite:op>0.6,side:THREE.DoubleSide,wireframe:!!wire}); }

// ---------- 细胞尺度 ----------
const PATCH_MM=1.5, ALV_MM=0.325, CELL_MM=0.018;
let patch=null,patchDay=-1,patchCtr=new THREE.Vector3(1e9,0,0);
function toCanvas(img){const c=document.createElement('canvas');c.width=img.width;c.height=img.height;
  const g=c.getContext('2d',{willReadFrequently:true});g.drawImage(img,0,0);return g.getImageData(0,0,c.width,c.height);}
function sampleGen(idata,V,lv){
  if(lv.x<0||lv.x>1||lv.y<0||lv.y>1||lv.z<0||lv.z>1) return null;
  const N=V.grid,z=Math.min(N-1,Math.max(0,Math.round(lv.z*(N-1))));
  const c=z%V.cols,r=Math.floor(z/V.cols);
  const px=Math.min(N-1,Math.max(0,Math.round(lv.x*(N-1)))),py=Math.min(N-1,Math.max(0,Math.round(lv.y*(N-1))));
  const i=((r*N+py)*idata.width+(c*N+px))*4;
  return {lep:idata.data[i]/255,inv:idata.data[i+1]/255};
}
function h1(n){n=Math.sin(n)*43758.5453;return n-Math.floor(n);}
function buildPatch(center,di){
  if(patch){root.remove(patch);patch.traverse(o=>o.geometry&&o.geometry.dispose());}
  patch=new THREE.Group();
  const V=GEN.volumes,idata=genCanvas[di],k=Math.ceil(PATCH_MM/ALV_MM);
  const alv=new THREE.InstancedMesh(new THREE.SphereGeometry(ALV_MM*0.46,14,10),
    new THREE.MeshStandardMaterial({color:0x8d98a8,roughness:.95,transparent:true,opacity:.11,depthWrite:false,side:THREE.DoubleSide}),k*k*k);
  const MAXC=26000;
  const cells=new THREE.InstancedMesh(new THREE.SphereGeometry(CELL_MM*0.5,10,8),
    new THREE.MeshStandardMaterial({roughness:.45}),MAXC);
  cells.instanceColor=new THREE.InstancedBufferAttribute(new Float32Array(MAXC*3),3);
  const d=new THREE.Object3D(),col=new THREE.Color();
  let ai=0,ci=0,cnt={normal:0,lepidic:0,invasive:0,immune:0};
  for(let a=0;a<k;a++)for(let b=0;b<k;b++)for(let c2=0;c2<k;c2++){
    const q=new THREE.Vector3((a-k/2+.5)*ALV_MM,(b-k/2+.5)*ALV_MM,(c2-k/2+.5)*ALV_MM)
      .add(new THREE.Vector3(h1(a*12.9+b*78.2+c2*37.7)-.5,h1(a*39.3+b*11.1+c2*83.1)-.5,h1(a*93.9+b*27.4+c2*59.6)-.5).multiplyScalar(ALV_MM*0.34));
    const w=q.clone().add(center);
    const lv=new THREE.Vector3((w.x-lesMin.x)/lesSize.x,(w.y-lesMin.y)/lesSize.y,(w.z-lesMin.z)/lesSize.z);
    const g=sampleGen(idata,V,lv)||{lep:0,inv:0};
    d.position.copy(q);d.updateMatrix();alv.setMatrixAt(ai++,d.matrix);
    const n=18+Math.floor(14*(g.lep+g.inv));
    for(let m=0;m<n&&ci<MAXC;m++){
      const u=h1(ai*7.3+m*3.1),v=h1(ai*2.7+m*9.7),th=Math.acos(2*u-1),ph=2*Math.PI*v,R=ALV_MM*0.46;
      d.position.set(q.x+R*Math.sin(th)*Math.cos(ph),q.y+R*Math.sin(th)*Math.sin(ph),q.z+R*Math.cos(th));
      d.updateMatrix();cells.setMatrixAt(ci,d.matrix);
      const r=h1(ai*5.1+m*1.7);let kind;
      if(r<g.inv*1.1) kind=(h1(ai*1.3+m*4.9)<0.22)?'immune':'invasive';
      else if(r<g.inv*1.1+g.lep*0.9) kind='lepidic'; else kind='normal';
      col.setHex(kind==='invasive'?0xe05c5c:kind==='immune'?0x4fd98a:kind==='lepidic'?0xd9c48a:0x7f93ab);
      cells.setColorAt(ci,col);cnt[kind]++;ci++;
    }
  }
  alv.count=ai;cells.count=ci;alv.instanceMatrix.needsUpdate=true;cells.instanceMatrix.needsUpdate=true;
  if(cells.instanceColor)cells.instanceColor.needsUpdate=true;
  patch.add(alv);patch.add(cells);patch.position.copy(center);root.add(patch);
  patchCtr.copy(center);patchDay=di;
  L.cells.note=`肺泡 ${ai} · 细胞 ${ci.toLocaleString()}（正常 ${cnt.normal.toLocaleString()} / 贴壁 ${cnt.lepidic.toLocaleString()} / 浸润 ${cnt.invasive.toLocaleString()} / 免疫 ${cnt.immune.toLocaleString()}）`;
}

// ---------- 病灶体 (中尺度) ----------
let lesion=null,lesMatArr=[];
function buildLesion(){
  const V=GEN.volumes;
  lesion=new THREE.Group();
  // 用点云表达病灶: 贴壁(淡) + 浸润(红), 从体数据抽样
  const idata=genCanvas[0];
  lesion.userData.rebuild=(di)=>{
    while(lesion.children.length) {const c=lesion.children.pop(); c.geometry.dispose();}
    const id=genCanvas[di],N=V.grid,step=2;
    const pl=[],pi=[];
    for(let z=0;z<N;z+=step)for(let y=0;y<N;y+=step)for(let x=0;x<N;x+=step){
      const c=z%V.cols,r=Math.floor(z/V.cols);
      const i=((r*N+y)*id.width+(c*N+x))*4;
      const lep=id.data[i]/255, inv=id.data[i+1]/255;
      if(lep<0.06&&inv<0.06) continue;
      const w=[lesMin.x+(x/(N-1))*lesSize.x,lesMin.y+(y/(N-1))*lesSize.y,lesMin.z+(z/(N-1))*lesSize.z];
      (inv>0.06?pi:pl).push(...w);
    }
    for(const [arr,color,size,op] of [[pl,0xcfd6e0,V.res_mm*step*0.9,0.5],[pi,0xe05c5c,V.res_mm*step*1.1,0.85]]){
      if(!arr.length) continue;
      const g=new THREE.BufferGeometry();
      g.setAttribute('position',new THREE.BufferAttribute(new Float32Array(arr),3));
      lesion.add(new THREE.Points(g,new THREE.PointsMaterial({color,size,sizeAttenuation:true,transparent:true,opacity:op})));
    }
  };
  return lesion;
}

// ---------- 尺度 ----------
const SMAX=420, SMIN=0.45;                       // mm 视野
function fovToT(f){ return (Math.log(SMAX)-Math.log(f))/(Math.log(SMAX)-Math.log(SMIN)); }
function tToFov(t){ return Math.exp(Math.log(SMAX)-(Math.log(SMAX)-Math.log(SMIN))*t); }
function curFov(){ return 2*cam.position.distanceTo(ctl.target)*Math.tan(cam.fov*Math.PI/360); }
function goFov(f,tgt){
  const d=f/(2*Math.tan(cam.fov*Math.PI/360));
  const t=tgt||ctl.target.clone();
  const dir=cam.position.clone().sub(ctl.target).normalize();
  ctl.target.copy(t); cam.position.copy(t).addScaledVector(dir,d);
}
function lodName(f){ return f>150?'器官':f>30?'段':f>6?'小叶':f>1.6?'腺泡':'细胞'; }

(async()=>{
  resize();
  let SPA,REG,SPOTS,DRUG,DEP;
  [PROV,GEN,ORG,DEL,MAN,SPA,REG,SPOTS,DRUG,DEP]=await Promise.all(
    ['provenance','genesis','organ_volume','delivery','manifest',
     'spatial_luad','registration','placed_spots','drug_model','deposition']
    .map(n=>fetch(D+n+'.json').then(r=>r.json())));
  const SP=MAN.spacing_zyx;
  bboxMin=new THREE.Vector3(...ORG.bbox_min_mm); bboxSize=new THREE.Vector3(...ORG.bbox_size_mm);
  const V=GEN.volumes; ctr=new THREE.Vector3(...V.center_mm);
  lesSize=new THREE.Vector3(V.box_mm,V.box_mm,V.box_mm);
  lesMin=ctr.clone().sub(lesSize.clone().multiplyScalar(0.5));
  // 体数据 canvas
  const imgs=await Promise.all(V.days.map(d=>new Promise(res=>{const im=new Image();im.onload=()=>res(im);im.src=D+`genesis_${d}.png`;})));
  genCanvas=imgs.map(toCanvas);

  // --- 网格层 ---
  for(const [n,label,ev,range,op,wire] of [
    ['right_lung','右肺轮廓','CT',[420,40],0.055,false],
    ['terr_B1','B1 尖段供应区','CT',[420,25],0.10,false],
    ['terr_B2','B2 后段供应区','CT',[420,25],0.10,false],
    ['terr_B3','B3 前段供应区','CT',[420,25],0.12,false],
    ['vessel_artery','肺动脉候选','CT',[420,4],0.55,false],
    ['vessel_vein','肺静脉候选','CT',[420,4],0.45,false]]){
    const {g,meta}=await loadMesh(n);
    const m=new THREE.Mesh(g,meshMat(meta.color,op,wire));
    reg(n,label,m,ev,range,meta.note+(meta.caveat?' | '+meta.caveat:''));
  }
  // --- 气道树 ---
  const tb=await fetch(D+'rul_tree.bin').then(r=>r.arrayBuffer());
  const nB=new DataView(tb).getUint32(0,true);
  const segf=new Float32Array(tb,8,nB*6), attf=new Float32Array(tb,8+nB*24,nB*4);
  function treeOf(kinds,colf){
    const idx=[];for(let i=0;i<nB;i++) if(kinds.includes(attf[i*4+3])) idx.push(i);
    const pos=new Float32Array(idx.length*6),col=new Float32Array(idx.length*6),c=new THREE.Color();
    idx.forEach((i,j)=>{for(let k=0;k<6;k++)pos[j*6+k]=segf[i*6+k];
      colf(c,attf[i*4],attf[i*4+1],attf[i*4+2]);
      for(let k=0;k<2;k++){col[j*6+k*3]=c.r;col[j*6+k*3+1]=c.g;col[j*6+k*3+2]=c.b;}});
    const g=new THREE.BufferGeometry();
    g.setAttribute('position',new THREE.BufferAttribute(pos,3));
    g.setAttribute('color',new THREE.BufferAttribute(col,3));
    return new THREE.LineSegments(g,new THREE.LineBasicMaterial({vertexColors:true,transparent:true,opacity:.9}));
  }
  const SEGC=[null,[0.94,0.72,0.30],[0.45,0.80,0.55],[0.29,0.56,0.85]];
  reg('tree_cond','传导气道树（段→小叶支气管）',
    treeOf([0],(c,d,o,s)=>{const q=SEGC[s]||[.8,.8,.8];const t=Math.min(d/5,1)*0.5+0.5;c.setRGB(q[0]*t,q[1]*t,q[2]*t);}),
    'LIT_FIT',[420,1.2],'体积填充生成 + Horsfield 直径回归');
  reg('tree_lob','小叶内亚树',
    treeOf([2],(c)=>c.setRGB(.42,.52,.62)),'LIT_FIT',[40,0.8],'小叶内二分亚树（修正蒲公英伪影后）');
  reg('tree_tb','终末细支气管',
    treeOf([1],(c)=>c.setRGB(.55,.78,.85)),'LIT_FIT',[40,0.8],'Horsfield 9.85 条/小叶支气管');
  // --- 递送路径 ---
  pcurve=new THREE.CatmullRomCurve3(DEL.path.pts.map(p=>new THREE.Vector3(p[0],p[1],p[2])));
  reg('path','药物递送路径',
    new THREE.Line(new THREE.BufferGeometry().setFromPoints(pcurve.getPoints(260)),
      new THREE.LineBasicMaterial({color:0xf0883e,transparent:true,opacity:.8})),
    'LIT_FIT',[420,1.2],'段支气管→小叶支气管的树内回溯路径');
  // --- 病灶 ---
  const _les=buildLesion(); reg('lesion','腺癌病灶（贴壁/浸润）',_les,'SIM',[120,0.6],'反应扩散模拟输出');
  // --- 细胞占位 ---
  L.cells={obj:null,label:'肺泡与细胞',ev:'CONSTR',range:[2.2,0.3],note:'（推近后生成）',user:true};
  // --- 空间组学占位 ---
  L.omics={obj:null,label:'空间转录组（强行配准）',ev:'OTHER_PT',range:[60,2],note:'其他患者切片，阴性对照显示不携带空间信息',user:false};

  // --- 图例与图层面板 ---
  const C=PROV.classes;
  $('leg').innerHTML=Object.entries(C).map(([k,v])=>`<span><i class="dot" style="background:${v.color}"></i>${v.cn}</span>`).join('');
  $('layers').innerHTML=Object.entries(L).map(([k,l])=>
    `<label class="lay" data-k="${k}"><input type="checkbox" ${l.user?'checked':''}>
     <i class="dot" style="background:${C[l.ev].color}"></i><span class="nm">${l.label}</span>
     <span class="ev">${C[l.ev].cn}</span></label>`).join('');
  $('layers').addEventListener('change',e=>{const k=e.target.closest('.lay').dataset.k;L[k].user=e.target.checked;});
  const tot=Object.values(PROV.counts).reduce((a,b)=>a+b,0);
  $('bar').innerHTML=Object.entries(PROV.counts).filter(([k,v])=>v>0)
    .map(([k,v])=>`<div style="background:${C[k].color};width:${100*v/tot}%"></div>`).join('');
  $('cnts').textContent=Object.entries(PROV.counts).filter(([k,v])=>v>0).map(([k,v])=>`${C[k].cn} ${v}`).join(' · ')+` （共 ${tot} 层）`;
  $('princ').textContent=PROV.principle;
  $('open').innerHTML=PROV.layers.filter(l=>l.issue).slice(0,20).map(l=>
    `<tr><td>${l.layer}<div class="iss">${l.issue}</div></td></tr>`).join('');


  // ---------- 空间转录组: 按强行配准的位置画点云 ----------
  const MODS=["hypoxia","proliferation","emt","angiogenesis","myeloid","epithelial"];
  const MODCN={hypoxia:"缺氧",proliferation:"增殖",emt:"EMT",angiogenesis:"血管生成",myeloid:"髓系免疫",epithelial:"上皮"};
  let curMod="epithelial", omicsPts=null;
  function buildOmics(){
    if(omicsPts){root.remove(omicsPts);omicsPts.geometry.dispose();}
    const si=+$('sec').value, sec=SPA.sections[si], pl=SPOTS[sec.id];
    if(!pl){omicsPts=null;return;}
    const n=pl.vx.length, pos=new Float32Array(n*3), col=new Float32Array(n*3);
    const v=sec[curMod], lo=Math.min(...v), hi=Math.max(...v), c=new THREE.Color();
    for(let i=0;i<n;i++){
      pos[i*3]=pl.vx[i]*SP[2]; pos[i*3+1]=pl.vy[i]*SP[1]; pos[i*3+2]=pl.z*SP[0];
      const t=(v[i]-lo)/((hi-lo)||1);
      c.setHSL(0.62-0.62*t,0.85,0.30+0.35*t);
      col[i*3]=c.r;col[i*3+1]=c.g;col[i*3+2]=c.b;
    }
    const g=new THREE.BufferGeometry();
    g.setAttribute('position',new THREE.BufferAttribute(pos,3));
    g.setAttribute('color',new THREE.BufferAttribute(col,3));
    omicsPts=new THREE.Points(g,new THREE.PointsMaterial({size:0.42,vertexColors:true,sizeAttenuation:true}));
    root.add(omicsPts); L.omics.obj=omicsPts;
    const st=sec[curMod+'_stats'];
    L.omics.note=`${sec.label} · ${MODCN[curMod]} ${st.mean.toFixed(3)}±${st.sd.toFixed(3)} · 基因覆盖 ${sec.gene_coverage[curMod]}`;
    const r=REG.sections[si];
    $('regtab').innerHTML=`<tr><td>落在 RUL 外 / 落进气道腔</td><td style="text-align:right">${r.out_of_rul_pct}% / ${r.in_airway_lumen_pct}%</td></tr>
      <tr><td>r(血管生成, 到血管距离)</td><td style="text-align:right">${r.r_angiogenesis_vs_dvessel>=0?'+':''}${r.r_angiogenesis_vs_dvessel}</td></tr>
      <tr><td>r(缺氧, 到血管距离)</td><td style="text-align:right">${r.r_hypoxia_vs_dvessel>=0?'+':''}${r.r_hypoxia_vs_dvessel}</td></tr>`;
    $('regnote').textContent=REG.negative_control;
  }
  $('sec').innerHTML=SPA.sections.map((x,i)=>`<option value="${i}">${x.label}</option>`).join('');
  $('chips').innerHTML=MODS.map(m=>`<span class="chip${m===curMod?' on':''}" data-m="${m}"
    style="display:inline-block;padding:2px 7px;border-radius:10px;font-size:11px;margin:2px 3px 2px 0;cursor:pointer;background:${m===curMod?'#1f6feb33':'#21262d'};color:${m===curMod?'#58a6ff':'#8b949e'}">${MODCN[m]}</span>`).join('');
  $('chips').addEventListener('click',e=>{const m=e.target.dataset.m;if(!m)return;curMod=m;
    [...$('chips').children].forEach(x=>{const on=x.dataset.m===m;
      x.style.background=on?'#1f6feb33':'#21262d';x.style.color=on?'#58a6ff':'#8b949e';});buildOmics();});
  $('sec').addEventListener('change',buildOmics);
  L.omics.user=true; buildOmics();

  // ---------- 给药与药效 ----------
  const keF=t=>Math.LN2/t;
  function kaF(ke,tm){let lo=ke*1.0001,hi=ke*500;for(let i=0;i<70;i++){const m=(lo+hi)/2;(Math.log(m/ke)/(m-ke)>tm)?lo=m:hi=m;}return (lo+hi)/2;}
  function conc(d,mg,t){const p=d.pk,ke=keF(p.t_half_h),ka=kaF(ke,Math.max(p.tmax_h,.05));
    const C0=p.bioavailability*(mg*1000/p.mw_g_per_mol)/p.vd_L, iv=d.interval_h||24; let C=0;
    for(let n=0;n*iv<=t&&n<400;n++){const dt=t-n*iv;C+=C0*(ka/(ka-ke))*(Math.exp(-ke*dt)-Math.exp(-ka*dt));}
    return Math.max(C,0);}
  function tumorVol(d,mg,hours,vdt){
    const kg=Math.LN2/(vdt*24); let V=1; const dt=1;
    for(let t=0;t<hours;t+=dt){const C=conc(d,mg,t),pd=d.pd;
      const kill=t>pd.delay_h?pd.emax_kill_per_h*Math.pow(C,pd.hill)/(Math.pow(pd.ec50_um,pd.hill)+Math.pow(C,pd.hill)):0;
      V+=dt*(kg*V*(1-V/8)-kill*V); if(V<1e-4)return 1e-4;}
    return V;}
  function drawPK(d,mg,mark){
    const cv=$('pk'),w=cv.width=cv.clientWidth*2,h=cv.height=240,g=cv.getContext('2d');
    g.clearRect(0,0,w,h);
    const T=Math.min(d.pk.t_half_h*4,96),N=240,ys=[];
    for(let i=0;i<=N;i++)ys.push(conc(d,mg,T*i/N));
    const cmax=Math.max(...ys)||1;
    g.strokeStyle='#30363d';g.lineWidth=2;
    for(let i=0;i<=3;i++){const y=h-18-(h-38)*i/3;g.beginPath();g.moveTo(44,y);g.lineTo(w-8,y);g.stroke();}
    g.strokeStyle='#58a6ff';g.lineWidth=3;g.beginPath();
    ys.forEach((v,i)=>{const x=44+(w-52)*i/N,y=h-18-(h-38)*v/cmax;i?g.lineTo(x,y):g.moveTo(x,y);});g.stroke();
    const ec=d.pd.ec50_um;
    if(ec<cmax){const y=h-18-(h-38)*ec/cmax;g.strokeStyle='#f0883e';g.setLineDash([6,4]);g.lineWidth=2;
      g.beginPath();g.moveTo(44,y);g.lineTo(w-8,y);g.stroke();g.setLineDash([]);
      g.fillStyle='#f0883e';g.font='18px sans-serif';g.fillText('EC50',50,y-6);}
    if(mark!=null&&mark<=T){const x=44+(w-52)*mark/T;g.strokeStyle='#e6edf3';g.lineWidth=2;
      g.beginPath();g.moveTo(x,18);g.lineTo(x,h-18);g.stroke();}
    g.fillStyle='#8b949e';g.font='18px sans-serif';
    g.fillText(cmax.toFixed(3)+' µM',4,22);g.fillText(T.toFixed(0)+' h',w-56,h-2);
    return cmax;}
  function showDep(d){
    const inh=d.route.indexOf('吸入')>=0; $('aer').style.display=inh?'block':'none';
    if(!inh){$('depbox').innerHTML=`<table><tr><td class="n">经动脉树灌注，区内按 exp(−d/150µm) 衰减。
      本例动静脉分离有偏倚（动脉 68.8%／静脉 27.2%），灌注区划分不可靠。</td></tr></table>`;return;}
    const mm=[1,3,5][+$('mmad').value]; $('mmadL').textContent=mm.toFixed(1)+' µm';
    const r=DEP.results.find(x=>Math.abs(x.mmad_um-mm)<.01);
    $('depbox').innerHTML=`<table><tr><td>树内总沉积</td><td style="text-align:right">${(r.total_deposited*100).toFixed(1)}%</td></tr>
      <tr><td>到达肺泡</td><td style="text-align:right">${(r.reaching_alveoli*100).toFixed(1)}%</td></tr>
      <tr><td class="n" colspan="2">未计口咽部截留，是"进入右上叶那部分气溶胶"的分配。</td></tr></table>`;}
  $('drug').innerHTML=Object.entries(DRUG.drugs).map(([k,v])=>`<option value="${k}">${k} · ${v.class}</option>`).join('');
  let hours=0, playing=false, phase=0, pT=0;
  const pill=new THREE.Mesh(new THREE.SphereGeometry(1.1,16,12),new THREE.MeshBasicMaterial({color:0xffc078}));
  pill.visible=false; root.add(pill);
  function doseMg(){const d=DRUG.drugs[$('drug').value];
    const base=d.dose_mg||(d.dose_mg_per_m2*DRUG.patient.bsa_m2);
    return base*(+$('dose').value)/100;}
  function refreshDrug(){
    const d=DRUG.drugs[$('drug').value], mg=doseMg();
    $('doseL').textContent=mg.toFixed(0)+' mg';
    $('drugmeta').textContent=`${d.class} · ${d.route} · ${d.dose_source}`;
    const cmax=drawPK(d,mg,phase===2?hours:null); showDep(d);
    $('pktab').innerHTML=`<tr><td>峰浓度</td><td style="text-align:right">${cmax.toFixed(3)} µM</td></tr>
      <tr><td>游离峰浓度</td><td style="text-align:right">${(cmax*(1-d.pk.protein_bound)).toFixed(4)} µM</td></tr>
      <tr><td class="n" colspan="2">多剂量叠加。Emax 是按临床反应反解的标定量，不是实测速率常数。</td></tr>`;}
  ['drug','dose','mmad'].forEach(id=>$(id).addEventListener('input',refreshDrug));
  $('play').onclick=()=>{ if(!playing&&phase===0){phase=1;pT=0;hours=0;playing=true;goFov(60,ctr);}
    else playing=!playing; $('play').textContent=playing?'⏸ 暂停':'▶ 继续'; };
  $('rst').onclick=()=>{playing=false;phase=0;pT=0;hours=0;pill.visible=false;
    $('play').textContent='▶ 递送动画';lesion.scale.setScalar(1);refreshDrug();};
  refreshDrug();
  window.__drugTick=(dt)=>{
    window.__busy=playing&&phase>0;
    if(!playing) return;
    const ts=+$('tscale').value, d=DRUG.drugs[$('drug').value], mg=doseMg();
    if(phase===1){
      pT+=dt; const u=Math.min(1,pT/7);
      const p=pcurve.getPointAt(u); pill.position.copy(p); pill.visible=true;
      const look=pcurve.getPointAt(Math.min(1,u+0.02));
      ctl.target.lerp(p,0.15);
      cam.position.lerp(p.clone().add(look.clone().sub(p).normalize().multiplyScalar(-26)).add(new THREE.Vector3(0,12,14)),0.1);
      $('act').textContent=`递送中 ${(u*DEL.path.total_len_mm).toFixed(0)} / ${DEL.path.total_len_mm.toFixed(0)} mm`;
      if(u>=1){phase=2;pT=0;pill.visible=false;}
    } else if(phase===2){
      hours+=dt*ts;
      const V=tumorVol(d,mg,hours,631);
      lesion.scale.setScalar(Math.cbrt(Math.max(V,1e-4)));
      $('act').textContent=`药效 T=${(hours/24).toFixed(2)} 天 · 病灶相对体积 ${(V*100).toFixed(1)}%`;
      refreshDrug();
      if(hours>24*60){playing=false;$('play').textContent='▶ 重放';}
    }};

  // --- 尺度与病程 ---
  const R=bboxSize.length()*0.5;
  ctl.target.copy(bboxMin).add(bboxSize.clone().multiplyScalar(0.5));
  cam.position.copy(ctl.target).add(new THREE.Vector3(R*1.1,R*0.35,R*1.0));
  $('scale').addEventListener('input',e=>goFov(tToFov(+e.target.value/1000), +e.target.value>650?ctr:null));
  document.querySelectorAll('[data-go]').forEach(b=>b.onclick=()=>{
    const f=+b.dataset.go; goFov(f, f<30?ctr:null);});
  function setDay(i){
    const h=GEN.stages[i];$('dl').textContent=h.day;
    $('stg').innerHTML=`${h.stage} · 贴壁 ${h.lepidic_mL} mL · 浸润 ${h.invasive_mL} mL · 最大浸润灶 ${h.max_invasive_focus_mm} mm · 总径 ${h.total_diameter_mm} mm`;
    lesion.userData.rebuild(i); if(patchDay>=0) patchDay=-1;
  }
  $('day').addEventListener('input',e=>setDay(+e.target.value));
  setDay(0);

  let last=performance.now();
  (function loop(now){requestAnimationFrame(loop);
    const dt=(now-last)/1000;last=now; ctl.update();
    if(window.__drugTick) window.__drugTick(dt);
    const f=curFov();
    $('fov').textContent=f>1?f.toFixed(0)+' mm':(f*1000).toFixed(0)+' µm';
    $('fovl').textContent=$('fov').textContent;
    $('lod').textContent=lodName(f);
    $('scale').value=Math.round(1000*Math.min(1,Math.max(0,fovToT(f))));
    // 按尺度启用图层
    const active=[];
    for(const [k,l] of Object.entries(L)){
      const on=l.user && f<=l.range[0] && f>=l.range[1];
      if(l.obj) l.obj.visible=on;
      if(on) active.push(l.label);
    }
    // 细胞
    if(L.cells.user && f<=L.cells.range[0] && f>=L.cells.range[1]){
      const di=+$('day').value;
      if(di!==patchDay||ctl.target.distanceTo(patchCtr)>PATCH_MM*0.30) buildPatch(ctl.target.clone(),di);
      if(patch) patch.visible=true;
    } else if(patch) patch.visible=false;
    if(!window.__busy) $('act').textContent=active.length?('在显: '+active.join(' · ')):'（此尺度无激活图层）';
    // 当前可见层的证据
    const seen=new Set(active);
    $('prov').innerHTML=PROV.layers.filter(p=>[...seen].some(s=>p.layer.includes(s.slice(0,4))||s.includes(p.layer.slice(0,4))))
      .map(p=>`<tr><td><i class="dot" style="background:${C[p.evidence].color};display:inline-block;margin-right:5px"></i>
        <b>${p.layer}</b> <span class="ev">${C[p.evidence].cn}</span>
        <div class="n">${p.value}</div>${p.issue?`<div class="iss">${p.issue}</div>`:''}</td></tr>`).join('')
      ||'<tr><td class="n">（无）</td></tr>';
    ren.render(scene,cam);})(last);
})();
