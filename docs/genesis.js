import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
const $=id=>document.getElementById(id);
let ORG,GEN,texOrg,texGen=[],mesh,days=[];

const view=$('view');
const scene=new THREE.Scene(); scene.background=new THREE.Color(0x07090d);
const cam=new THREE.PerspectiveCamera(45,1,0.1,4000);
const ren=new THREE.WebGLRenderer({antialias:false});
ren.setPixelRatio(Math.min(devicePixelRatio,1.75)); view.appendChild(ren.domElement);
scene.add(new THREE.AmbientLight(0xffffff,1.05));
const _dl=new THREE.DirectionalLight(0xffffff,.75); _dl.position.set(1,1.3,.8); scene.add(_dl);
const ctl=new OrbitControls(cam,ren.domElement); ctl.enableDamping=true; ctl.dampingFactor=.08;
function resize(){const w=view.clientWidth,h=view.clientHeight;cam.aspect=w/h;cam.updateProjectionMatrix();ren.setSize(w,h);}
addEventListener('resize',resize);

const VERT=`
varying vec3 vLocal;
void main(){ vLocal=position; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0); }`;

const FRAG=`
precision highp float;
varying vec3 vLocal;
uniform sampler2D organTex, genTex;
uniform vec3 boxSize, camLocal, lesionMin, lesionSize;
uniform vec2 organGrid, organTile, genGrid, genTile;
uniform float organN, genN, cellMode, tumorOn, fadeVol;

vec4 atlas(sampler2D t, vec3 uvw, float n, vec2 grid, vec2 tile){
  uvw=clamp(uvw,0.0,1.0);
  float z=uvw.z*(n-1.0); float z0=floor(z); float z1=min(z0+1.0,n-1.0); float fz=z-z0;
  vec2 px=1.0/(grid*tile);
  vec2 uv=clamp(uvw.xy,px,1.0-px);
  float c0=mod(z0,tile.x), r0=floor(z0/tile.x);
  float c1=mod(z1,tile.x), r1=floor(z1/tile.x);
  vec2 a=vec2((c0+uv.x)/tile.x,(r0+uv.y)/tile.y);
  vec2 b=vec2((c1+uv.x)/tile.x,(r1+uv.y)/tile.y);
  return mix(texture2D(t,a),texture2D(t,b),fz);
}
float hash13(vec3 p){ p=fract(p*0.1031); p+=dot(p,p.yzx+33.33); return fract((p.x+p.y)*p.z); }
vec3 hash33(vec3 p){ return vec3(hash13(p),hash13(p+19.19),hash13(p+37.37)); }

// 程序化肺泡场: 抖动立方堆积, 肺泡直径 0.325 mm
float alveolus(vec3 pmm, out vec3 cellId){
  vec3 c=pmm/0.325; vec3 id=floor(c); vec3 f=c-id-0.5;
  vec3 j=(hash33(id)-0.5)*0.42;
  cellId=id;
  return length(f-j)*0.325;      // 到肺泡中心的距离 mm
}
void main(){
  vec3 ro=camLocal, rd=normalize(vLocal-camLocal);
  vec3 bmin=-boxSize*0.5, bmax=boxSize*0.5;
  vec3 t1=(bmin-ro)/rd, t2=(bmax-ro)/rd;
  vec3 tn=min(t1,t2), tf=max(t1,t2);
  float t0=max(max(tn.x,tn.y),tn.z), tE=min(min(tf.x,tf.y),tf.z);
  t0=max(t0,0.0);
  if(t0>=tE){ discard; }
  float span=tE-t0;
  const int STEPS=150;
  // 细胞尺度下必须把步长压到远小于肺泡直径(0.325mm), 否则混叠成一片
  if(cellMode>0.5){ span=min(span, 9.0); }
  float dt=span/float(STEPS);
  vec3 acc=vec3(0.0); float alpha=0.0;
  for(int i=0;i<STEPS;i++){
    if(alpha>0.97) break;
    float t=t0+dt*(float(i)+0.5);
    vec3 p=ro+rd*t;                                   // 局部 mm, 盒中心为原点
    vec3 uvw=(p-bmin)/boxSize;
    vec4 o=atlas(organTex,uvw,organN,organGrid,organTile);
    float paren=o.r, nearAw=o.g, nearVes=o.b;
    if(paren<0.04) continue;
    float lep=0.0, inv=0.0, clone=0.0;
    if(tumorOn>0.5){
      vec3 lv=(p-lesionMin)/lesionSize;
      if(all(greaterThan(lv,vec3(0.0)))&&all(lessThan(lv,vec3(1.0)))){
        vec4 gq=atlas(genTex,lv,genN,genGrid,genTile);
        lep=gq.r; inv=gq.g; clone=gq.b;
      }
    }
    // 组织颜色
    vec3 col=vec3(0.16,0.20,0.26)*paren;              // 正常肺实质
    float dens=paren*0.045;
    col=mix(col,vec3(0.95,0.72,0.35),clamp(nearAw*0.9,0.0,1.0));   // 气道邻近
    col=mix(col,vec3(0.90,0.32,0.34),clamp(nearVes*0.8,0.0,1.0));  // 血管邻近
    dens+=nearAw*0.10+nearVes*0.09;
    // 贴壁 = 磨玻璃(淡白, 保留结构) ; 浸润 = 实性(暗红, 抹除结构)
    col=mix(col,vec3(0.86,0.88,0.92),clamp(lep*1.3,0.0,1.0));
    dens+=lep*0.12;
    vec3 ci=mix(vec3(0.75,0.18,0.20),vec3(0.95,0.55,0.15),clamp(clone*2.2,0.0,1.0));
    col=mix(col,ci,clamp(inv*1.6,0.0,1.0));
    dens+=inv*0.55;
    // 近距离: 长出肺泡与细胞
    if(cellMode>0.5){
      vec3 cid; float d=alveolus(p,cid);
      float wall=smoothstep(0.150,0.108,d);            // 肺泡壁
      float air =smoothstep(0.090,0.140,d);            // 腔
      dens=dens*0.25+wall*(0.16+0.5*lep+0.9*inv)*paren;
      col=mix(col,vec3(0.72,0.76,0.82),wall*0.5);
      // 细胞: 壁上按哈希放置
      float h=hash13(cid*1.7);
      if(h<(0.25+0.55*lep+0.75*inv)){
        float cd=length(fract(p/0.09)-0.5)*0.09;
        float cell=smoothstep(0.030,0.012,cd)*wall;
        vec3 cc = inv>0.15 ? vec3(0.88,0.26,0.28) : (lep>0.15? vec3(0.80,0.74,0.55):vec3(0.45,0.56,0.68));
        if(h>0.86 && inv>0.1) cc=vec3(0.35,0.85,0.55);  // 免疫细胞
        col=mix(col,cc,cell); dens+=cell*0.9;
      }
      dens*=1.6;
    }
    float a=1.0-exp(-dens*dt*(cellMode>0.5?9.0:1.15));
    acc+=(1.0-alpha)*col*a; alpha+=(1.0-alpha)*a;
  }
  if(alpha<0.004) discard;
  gl_FragColor=vec4(acc/max(alpha,1e-4),alpha*fadeVol);
}`;

function tex(url){ return new Promise(res=>{
  new THREE.TextureLoader().load(url,t=>{t.minFilter=t.magFilter=THREE.LinearFilter;
    t.wrapS=t.wrapT=THREE.ClampToEdgeWrapping; t.generateMipmaps=false; res(t);});});}


// ---------- 细胞尺度: 真实几何 (体渲染无法分辨 18um 的细胞) ----------
const PATCH_MM=1.5, ALV_MM=0.325, CELL_MM=0.018;
let genCanvas=[], patch=null, patchDay=-1, patchCtr=new THREE.Vector3(1e9,0,0);
function toCanvas(img){
  const c=document.createElement('canvas'); c.width=img.width; c.height=img.height;
  const g=c.getContext('2d',{willReadFrequently:true}); g.drawImage(img,0,0);
  return g.getImageData(0,0,c.width,c.height);
}
function sampleGen(idata,V,lv){           // lv in 0..1
  if(lv.x<0||lv.x>1||lv.y<0||lv.y>1||lv.z<0||lv.z>1) return null;
  const N=V.grid, z=Math.min(N-1,Math.max(0,Math.round(lv.z*(N-1))));
  const c=z%V.cols, r=Math.floor(z/V.cols);
  const px=Math.min(N-1,Math.max(0,Math.round(lv.x*(N-1))));
  const py=Math.min(N-1,Math.max(0,Math.round(lv.y*(N-1))));
  const X=c*N+px, Y=r*N+py, i=(Y*idata.width+X)*4;
  return {lep:idata.data[i]/255, inv:idata.data[i+1]/255, clone:idata.data[i+2]/40};
}
function h1(n){ n=Math.sin(n)*43758.5453; return n-Math.floor(n); }
function buildPatch(center,dayIdx){
  if(patch){ scene.remove(patch); patch.traverse(o=>{o.geometry&&o.geometry.dispose();}); }
  patch=new THREE.Group();
  const V=GEN.volumes, bs=mat.uniforms.boxSize.value, lm=mat.uniforms.lesionMin.value, ls=mat.uniforms.lesionSize.value;
  const idata=genCanvas[dayIdx];
  const k=Math.ceil(PATCH_MM/ALV_MM);
  const alvGeo=new THREE.SphereGeometry(ALV_MM*0.46,14,10);
  const alvMat=new THREE.MeshStandardMaterial({color:0x8d98a8,roughness:.95,metalness:0,
     transparent:true,opacity:.11,depthWrite:false,side:THREE.DoubleSide});
  const alv=new THREE.InstancedMesh(alvGeo,alvMat,k*k*k);
  const cellGeo=new THREE.SphereGeometry(CELL_MM*0.5,10,8);
  const MAXC=26000;
  const cells=new THREE.InstancedMesh(cellGeo,
     new THREE.MeshStandardMaterial({roughness:.45,metalness:0}),MAXC);
  cells.instanceColor=new THREE.InstancedBufferAttribute(new Float32Array(MAXC*3),3);
  const d=new THREE.Object3D(), col=new THREE.Color();
  let ai=0,ci=0, cnt={normal:0,lepidic:0,invasive:0,immune:0};
  for(let a=0;a<k;a++)for(let b=0;b<k;b++)for(let c2=0;c2<k;c2++){
    const base=new THREE.Vector3((a-k/2+.5)*ALV_MM,(b-k/2+.5)*ALV_MM,(c2-k/2+.5)*ALV_MM);
    const jit=new THREE.Vector3(h1(a*12.9+b*78.2+c2*37.7)-.5,h1(a*39.3+b*11.1+c2*83.1)-.5,h1(a*93.9+b*27.4+c2*59.6)-.5)
              .multiplyScalar(ALV_MM*0.34);
    const q=base.clone().add(jit);                       // patch 局部
    const w=q.clone().add(center);                       // mesh 局部
    const lv=new THREE.Vector3((w.x-lm.x)/ls.x,(w.y-lm.y)/ls.y,(w.z-lm.z)/ls.z);
    const g=sampleGen(idata,V,lv)||{lep:0,inv:0,clone:0};
    d.position.copy(q); d.updateMatrix(); alv.setMatrixAt(ai++,d.matrix);
    // 细胞沿肺泡壁铺放
    const n=18+Math.floor(14*(g.lep+g.inv));
    for(let m=0;m<n&&ci<MAXC;m++){
      const u=h1(ai*7.3+m*3.1), v=h1(ai*2.7+m*9.7);
      const th=Math.acos(2*u-1), ph=2*Math.PI*v, R=ALV_MM*0.46;
      d.position.set(q.x+R*Math.sin(th)*Math.cos(ph), q.y+R*Math.sin(th)*Math.sin(ph), q.z+R*Math.cos(th));
      d.updateMatrix(); cells.setMatrixAt(ci,d.matrix);
      const r=h1(ai*5.1+m*1.7);
      let kind;
      if(r<g.inv*1.1){ kind = (h1(ai*1.3+m*4.9)<0.22)?'immune':'invasive'; }
      else if(r<g.inv*1.1+g.lep*0.9){ kind='lepidic'; }
      else kind='normal';
      if(kind==='invasive') col.setHex(0xe05c5c);
      else if(kind==='immune') col.setHex(0x4fd98a);
      else if(kind==='lepidic') col.setHex(0xd9c48a);
      else col.setHex(0x7f93ab);
      cells.setColorAt(ci,col); cnt[kind]++; ci++;
    }
  }
  alv.count=ai; cells.count=ci;
  alv.instanceMatrix.needsUpdate=true; cells.instanceMatrix.needsUpdate=true;
  if(cells.instanceColor) cells.instanceColor.needsUpdate=true;
  patch.add(alv); patch.add(cells);
  patch.position.copy(center); mesh.add(patch);
  patchCtr.copy(center); patchDay=dayIdx;
  $('cellinfo').innerHTML=`视野 ${PATCH_MM} mm · 肺泡 ${ai} 个（直径 ${ALV_MM*1000} µm）· 细胞 ${ci.toLocaleString()} 个（直径 ${CELL_MM*1000} µm）<br>
    正常上皮 ${cnt.normal.toLocaleString()} · 贴壁肿瘤 ${cnt.lepidic.toLocaleString()} ·
    浸润肿瘤 ${cnt.invasive.toLocaleString()} · 免疫 ${cnt.immune.toLocaleString()}`;
}

let mat;
(async()=>{
  resize();
  ORG=await (await fetch('./data/organ_volume.json')).json();
  GEN=await (await fetch('./data/genesis.json')).json();
  days=GEN.volumes.days;
  texOrg=await tex('./data/organ_volume.png');
  texGen=await Promise.all(days.map(d=>tex(`./data/genesis_${d}.png`)));
  genCanvas=texGen.map(t=>toCanvas(t.image));
  const bs=new THREE.Vector3(...ORG.bbox_size_mm);
  const bmin=new THREE.Vector3(...ORG.bbox_min_mm);
  const V=GEN.volumes, ctrArr=V.center_mm;
  const lesSize=new THREE.Vector3(V.box_mm,V.box_mm,V.box_mm);
  // 病灶盒在"以包围盒中心为原点"的局部坐标中的最小角
  const lesMin=new THREE.Vector3(ctrArr[0],ctrArr[1],ctrArr[2]).sub(bmin).sub(bs.clone().multiplyScalar(0.5))
      .sub(lesSize.clone().multiplyScalar(0.5));
  mat=new THREE.ShaderMaterial({vertexShader:VERT,fragmentShader:FRAG,transparent:true,
    side:THREE.BackSide,depthWrite:false,
    uniforms:{organTex:{value:texOrg},genTex:{value:texGen[0]},
      boxSize:{value:bs},camLocal:{value:new THREE.Vector3()},
      lesionMin:{value:lesMin},lesionSize:{value:lesSize},
      organGrid:{value:new THREE.Vector2(ORG.nx,ORG.ny)},organTile:{value:new THREE.Vector2(ORG.cols,ORG.rows)},
      genGrid:{value:new THREE.Vector2(V.grid,V.grid)},genTile:{value:new THREE.Vector2(V.cols,V.rows)},
      organN:{value:ORG.nz},genN:{value:V.grid},cellMode:{value:0},tumorOn:{value:1},fadeVol:{value:1}}});
  mesh=new THREE.Mesh(new THREE.BoxGeometry(bs.x,bs.y,bs.z),mat); scene.add(mesh);
  const R=bs.length()*0.5;
  cam.position.set(R*1.25,R*0.35,R*1.1); ctl.target.set(0,0,0); ctl.update();

  // 面板
  $('traj').innerHTML=GEN.stages.map((h,i)=>`<tr data-i="${i}"><td>第 ${h.day} 天 <span class="n">(${(h.day/365).toFixed(1)} 年)</span><br>
    <span class="n">${h.stage}</span></td><td>浸润灶 ${h.max_invasive_focus_mm} mm<br>
    <span class="n">总径 ${h.total_diameter_mm} mm · 贴壁 ${(h.lepidic_frac*100).toFixed(0)}%</span></td></tr>`).join('');
  $('crit').textContent=`判据：${GEN.criteria.AIS}；${GEN.criteria.MIA}；${GEN.criteria.IAC}。(${GEN.criteria.source})`;
  const c=GEN.self_check;
  $('chk').innerHTML=`<tr><td>贴壁期倍增时间 模拟 / 文献</td><td>${c.simulated_lepidic_VDT_days} / ${c.literature_VDT_days} 天</td></tr>
    <tr><td>偏差</td><td>${c.deviation_pct>0?'+':''}${c.deviation_pct}%</td></tr>
    <tr><td>首次出现浸润灶</td><td>第 ${c.first_invasion_day} 天 (${(c.first_invasion_day/365).toFixed(1)} 年)</td></tr>
    <tr><td>浸润灶跨过 5 mm</td><td>第 ${c.cross_5mm_day} 天 (${(c.cross_5mm_day/365).toFixed(1)} 年)</td></tr>
    <tr><td class="n" colspan="2">${c.note}</td></tr>`;
  const p=GEN.params;
  $('par').innerHTML=`<tr><td>贴壁 / 浸润 倍增时间</td><td>${p.VDT_lepidic_days} / ${p.VDT_invasive_days} 天</td></tr>
    <tr><td>氧扩散长度</td><td>${p.o2_diffusion_mm*1000} µm</td></tr>
    <tr><td>亚克隆数</td><td>${p.n_clones}（浸润速率 ×${p.clone_r_rel.join(', ×')}）</td></tr>
    <tr><td>网格</td><td>${p.grid}³ @ ${p.res_mm} mm = ${p.box_mm} mm 盒</td></tr>
    <tr><td>肺叶理论肺泡数</td><td>${ORG.alveoli_total.toLocaleString()}</td></tr>
    <tr><td class="n" colspan="2">${GEN.honesty}</td></tr>`;
  setDay(0);
  $('day').addEventListener('input',e=>setDay(+e.target.value));
  const lesionCtr=lesMin.clone().add(lesSize.clone().multiplyScalar(0.5));
  function uvwToLocal(u){ return new THREE.Vector3(lesMin.x+u[0]*lesSize.x, lesMin.y+u[1]*lesSize.y, lesMin.z+u[2]*lesSize.z); }
  function focusOn(which){
    const h=GEN.stages[+$('day').value];
    const u = which==='inv' ? h.invasive_focus_uvw : h.lepidic_uvw;
    const tgt = u ? uvwToLocal(u) : lesionCtr.clone();
    const d=bs.length()*0.0065;
    ctl.target.copy(tgt); cam.position.copy(tgt).add(new THREE.Vector3(d,d*0.4,d));
    if(which==='inv'&&!u) $('cellinfo').textContent='该时间点尚无浸润灶，已对准贴壁区。';
  }
  $('zoomin').onclick=()=>focusOn('lep');
  $('zoominv').onclick=()=>focusOn('inv');
  $('zoomout').onclick=()=>{cam.position.set(R*1.25,R*0.35,R*1.1);ctl.target.set(0,0,0);};
  let playing=false,acc=0;
  $('play').onclick=()=>{playing=!playing;$('play').textContent=playing?'⏸ 暂停':'▶ 播放病程';$('play').classList.toggle('on',playing);};
  function setDay(i){
    mat.uniforms.genTex.value=texGen[i];
    const h=GEN.stages[i];
    $('day').value=i; $('dl').textContent=`第 ${h.day} 天`;
    $('dayl').textContent=`第 ${h.day} 天 (${(h.day/365).toFixed(1)} 年)`;
    $('stage').textContent=h.stage;
    $('det').textContent=`贴壁 ${h.lepidic_mL} mL · 浸润 ${h.invasive_mL} mL · 灶数 ${h.n_invasive_foci} · 最大浸润灶 ${h.max_invasive_focus_mm} mm`;
    [...$('traj').children].forEach((tr,k)=>tr.classList.toggle('on',k===i));
  }
  let last=performance.now();
  (function loop(now){requestAnimationFrame(loop);
    const dt=(now-last)/1000; last=now;
    if(playing){acc+=dt; if(acc>1.1){acc=0; setDay((+$('day').value+1)%days.length);} }
    ctl.update();
    const inv=new THREE.Matrix4().copy(mesh.matrixWorld).invert();
    mat.uniforms.camLocal.value.copy(cam.position).applyMatrix4(inv);
    const dist=cam.position.distanceTo(ctl.target);
    const cells=dist<bs.length()*0.12;
    mat.uniforms.cellMode.value=0;                       // 体渲染不再负责细胞
    mesh.material.opacity=1;
    if(cells){
      const di=+$('day').value;
      if(di!==patchDay||ctl.target.distanceTo(patchCtr)>PATCH_MM*0.30) buildPatch(ctl.target.clone(),di);
      if(patch) patch.visible=true;
      mat.uniforms.tumorOn.value=0.0;
      mat.uniforms.fadeVol.value=0.02;                   // 体渲染几乎隐去, 否则糊住细胞
    } else {
      if(patch) patch.visible=false;
      mat.uniforms.tumorOn.value=1.0;
      mat.uniforms.fadeVol.value=1.0;
    }
    $('scale').textContent=cells
      ? `细胞尺度 · 实例化几何 · 肺泡 325 µm · 细胞 18 µm（程序化生成）`
      : `器官尺度 · 视野约 ${(dist*0.8).toFixed(0)} mm · 拉近到 ${(bs.length()*0.12).toFixed(0)} mm 以内会长出肺泡`;
    ren.render(scene,cam);})(last);
})();
