import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
const $=id=>document.getElementById(id), D='./data/';
let PROV,GEN,ORG,DEL,MAN, genCanvas=[], lesMin,lesSize,bboxMin,bboxSize;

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
  [PROV,GEN,ORG,DEL,MAN]=await Promise.all(['provenance','genesis','organ_volume','delivery','manifest']
    .map(n=>fetch(D+n+'.json').then(r=>r.json())));
  bboxMin=new THREE.Vector3(...ORG.bbox_min_mm); bboxSize=new THREE.Vector3(...ORG.bbox_size_mm);
  const V=GEN.volumes, ctr=new THREE.Vector3(...V.center_mm);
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
  const pcurve=new THREE.CatmullRomCurve3(DEL.path.pts.map(p=>new THREE.Vector3(p[0],p[1],p[2])));
  reg('path','药物递送路径',
    new THREE.Line(new THREE.BufferGeometry().setFromPoints(pcurve.getPoints(260)),
      new THREE.LineBasicMaterial({color:0xf0883e,transparent:true,opacity:.8})),
    'LIT_FIT',[420,1.2],'段支气管→小叶支气管的树内回溯路径');
  // --- 病灶 ---
  reg('lesion','腺癌病灶（贴壁/浸润）',buildLesion(),'SIM',[120,0.6],'反应扩散模拟输出');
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
    $('act').textContent=active.length?('在显: '+active.join(' · ')):'（此尺度无激活图层）';
    // 当前可见层的证据
    const seen=new Set(active);
    $('prov').innerHTML=PROV.layers.filter(p=>[...seen].some(s=>p.layer.includes(s.slice(0,4))||s.includes(p.layer.slice(0,4))))
      .map(p=>`<tr><td><i class="dot" style="background:${C[p.evidence].color};display:inline-block;margin-right:5px"></i>
        <b>${p.layer}</b> <span class="ev">${C[p.evidence].cn}</span>
        <div class="n">${p.value}</div>${p.issue?`<div class="iss">${p.issue}</div>`:''}</td></tr>`).join('')
      ||'<tr><td class="n">（无）</td></tr>';
    ren.render(scene,cam);})(last);
})();
