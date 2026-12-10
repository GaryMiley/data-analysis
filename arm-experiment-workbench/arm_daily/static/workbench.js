"use strict";

const el = (id) => document.getElementById(id);
const text = (value) => String(value ?? "").replace(/[&<>"']/g, (item) =>
  ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[item]);
const channel = (value) => Number(value).toString().padStart(2, "0");
const number = (value) => typeof value === "number" ? Number(value.toPrecision(7)).toString() : text(value ?? "—");
const badges = {imported:"已复用",historical:"原包旧结果",recomputed:"已从日志重算",
  needs_evidence:"待核对",controller:"控制器归档",controller_linked:"已关联控制器计数"};
const types = {scan:"参数扫描",circuit:"量子线路",gate_characterization:"门表征",
  gate_optimization:"门寻优",calibration:"校准",timing:"时序",unresolved:"待判定"};
const metricNames = {loading:"装载率",survival:"条件存活率",ends:"端点布居",parity:"奇偶性",
  states:"联合布居",photon:"平均光子计数",pair:"双体评分",single:"单体评分",odd:"奇数事件比例"};
const titleFor = (name) => metricNames[name] ?? (name.startsWith("bright_") ? "亮态率 · 读出 "+name.slice(7) : name);
const fitKinds = {rabi:"Rabi 振荡",ramsey:"Ramsey 条纹",echo:"Hahn echo",parity:"Parity oscillation",
  phase_control:"门相位控制扫描"};
const modelNames = {cosine:"无衰减余弦",gaussian:"高斯包络",exponential:"指数包络",phase_harmonic:"固定相位谐波"};
const parameterNames = {period:"周期",phase_rad:"扫描起点相位",offset:"基线",contrast:"奇偶振幅",
  rabi_frequency_hz:"Rabi 频率",fringe_frequency_hz:"条纹频率",
  peak_to_peak:"初始峰峰幅度",half_period:"半周期标定候选",T2_star:"T₂*",T2_echo:"回波衰减时间",
  decay:"经验衰减时间",harmonic:"谐波阶数"};
const probabilityColors = ["#175d57","#9b5036","#385f9a","#8c641f","#785785","#397887","#875252","#617232"];
const probabilityColor = (index) => probabilityColors[index] ?? "hsl("+((index*137.508)%360)+" 55% 38%)";
const lazySections = new Map();
let sectionId = 0;
let token = "", records = [], run = null, day = "", jobOn = false, lastJob = 0, revision = null;
let timing = null, point = 0, stage = "", resultTab = "collective", batchIndex = 0, curveIndex = 0, state = "";
let lastSelection = 0, preflightName = "";

async function api(url, data) {
  const response = await fetch(url, data === undefined ? {} : {
    method:"POST", headers:{"Content-Type":"application/json","X-ARM-Session":token},
    body:JSON.stringify(data)
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || response.statusText);
  return result;
}
function status(message, error = false) {
  el("status").textContent = message;
  el("status").classList.toggle("error", error);
}
function sourcePath() {
  return "/api/run/"+encodeURIComponent(run.id);
}
function formatDuration(ns) {
  if (ns >= 1e6) return number(ns/1e6)+" ms";
  if (ns >= 1e3) return number(ns/1e3)+" µs";
  return number(ns)+" ns";
}
function header(label, content) {
  return '<section class="panel"><h2>'+label+'</h2>'+content+'</section>';
}
function table(head, rows) {
  if (!rows.length) return '<small>没有可用的数据。</small>';
  return '<div class="table-wrap"><table><thead><tr>'+head.map(item=>'<th>'+text(item)+'</th>').join("")+
    '</tr></thead><tbody>'+rows.map(row=>"<tr>"+row.map(item=>"<td>"+text(item??"—")+"</td>").join("")+"</tr>").join("")+
    '</tbody></table></div>';
}
function details(label, body) {
  return '<details><summary>'+label+'</summary>'+body+'</details>';
}
function deferredDetails(label, content) {
  const id=++sectionId;
  lazySections.set(id, content);
  return '<details data-section="'+id+'"><summary>'+label+'</summary></details>';
}
document.addEventListener("toggle", event=>{
  const id=Number(event.target.dataset?.section);
  if(!event.target.open || !lazySections.has(id)) return;
  event.target.insertAdjacentHTML("beforeend",lazySections.get(id)());
  lazySections.delete(id);
},true);
function options(values, active) {
  return values.map(([value,label])=>'<option value="'+text(value)+'" '+(String(value)===String(active)?"selected":"")+'>'+text(label)+'</option>').join("");
}
function tag(label, warn = false) {
  return '<span class="badge '+(warn?"warn":"")+'">'+text(label)+'</span>';
}
async function catalog(preferLatest = false) {
  const catalog = await api("/api/catalog");
  token = catalog.token;
  if (!el("root").value) el("root").value = catalog.root;
  records = catalog.records;
  const dates = [...new Set(records.map(item => item.date))];
  if (preferLatest || !dates.includes(day)) day = dates[0] ?? "";
  el("day").innerHTML = options(dates.map(item=>[item,item]),day);
  el("day").disabled = !dates.length;
  listRuns();
  const selected = (!preferLatest && records.find(item => item.date===day && item.id===run?.id)) ||
    records.find(item => item.date===day);
  if (selected) await openRun(selected.id);
  else empty();
}
function listRuns() {
  const query=el("search").value.toLowerCase().trim();
  el("runs").innerHTML=records.filter(item=>item.date===day && item.name.toLowerCase().includes(query))
    .map(item=>'<button class="run" data-run="'+text(item.id)+'" aria-pressed="'+(item.id===run?.id)+'">'+text(item.name)+
      '<small>'+text(badges[item.status]??item.status)+'</small></button>').join("");
}
function empty() {
  run=null;
  el("detail").innerHTML=header("实验结果",'<p class="muted">当前范围还没有归档实验。</p>');
  el("feedback").hidden=true;
}
async function openRun(id, version = null) {
  const selection=++lastSelection;
  const data=await api("/api/run/"+encodeURIComponent(id)+(version?"?version="+version:""));
  if(selection!==lastSelection) return;
  run=data; revision=data.version; point=0; timing=null; stage="";
  resultTab="collective"; batchIndex=0; curveIndex=-1; state="";
  for(const button of el("runs").querySelectorAll("[data-run]"))
    button.setAttribute("aria-pressed",String(button.dataset.run===run.id));
  render();
  await openTiming();
}
async function openTiming() {
  if (!run?.report.snapshot_id) return;
  const id=run.id, selected=revision, offset=point;
  try {
    const data=await api(sourcePath()+"/timing?version="+selected+"&point="+offset);
    if (run?.id!==id || revision!==selected || point!==offset) return;
    timing=data;
    renderTiming();
  } catch(error) {
    if (run?.id===id && revision===selected && point===offset) el("timing-body").textContent=error.message;
  }
}
function planPanel(report) {
  const {axes,points,fixed}=report.plan;
  const interpretation=report.interpretation;
  const type=interpretation?types[interpretation.kind]:axes.length?axes.length+" 维扫描":"实验记录";
  const heading='<div class="row"><h2>'+text(run.name)+'</h2>'+
    tag(badges[report.status]??report.status,["needs_evidence","historical"].includes(report.status))+'</div>'+
    '<p class="muted">'+text(run.started)+" · "+text(type)+" · "+text(run.source.split(/[\\/]/).at(-1))+'</p>';
  let body="";
  if(axes.length) {
    body='<h3>扫描设置</h3>'+table(["变量","单位","范围／设值","步长","控制阶段"],axes.map(a=>{
      const values=(a.values??[]).map(item=>number(item));
      return [a.name,a.unit??"待核对",values.length>8?values[0]+" → "+values.at(-1)+"（"+values.length+" 个值）":values.join("、"),a.step??"—",
        [...new Set((a.bindings??[]).map(item=>item.stage))].join("、")||"—"];
    }))+details("实际设定点 · "+points.length,table(["顺序",...axes.map(a=>a.name)],points.map((p,i)=>
      [p.index??i+1,...axes.map(a=>p.values[a.target]??"—")])) );
  } else if(report.plan.scan_enabled) body='<p class="warnings">快照启用了扫描，包内缺少实际点表。</p>';
  if(Object.keys(fixed??{}).length) body+=details("固定变量",table(["变量","设置"],Object.entries(fixed)));
  if(interpretation) {
    const evidence=[...interpretation.evidence,...interpretation.limitations];
    body+=details("Codex 实验结构判读",'<p>'+text(interpretation.interpretation)+'</p>'+
      (evidence.length?'<ul>'+evidence.map(item=>'<li>'+text(item)+'</li>').join("")+'</ul>':""));
  } else body+='<p class="muted">Codex 判读待处理。</p>';
  const warnings=report.warnings??[];
  if(warnings.length) body+='<div class="warnings">'+details("质量与来源 · "+warnings.length,
    '<ul>'+warnings.map(item=>'<li>'+text(item)+'</li>').join("")+'</ul>')+'</div>';
  return '<section class="panel">'+heading+body+'</section>';
}
function groupsPanel(report) {
  const used=new Set(report.channels);
  const hasCounts = report.batches.some(batch=>batch.collective?.length);
  return header(hasCounts?"分析通道与分组":"通道配置",
    '<div class="channels" aria-label="00 至 23">'+Array.from({length:24},(_,i)=>
      '<span class="'+(used.has(i)?"on":"")+'">'+channel(i)+'</span>').join("")+'</div>'+
    '<div class="groups">'+Object.entries(report.groups).map(([name,members])=>
      '<span class="group">'+text(name)+" · "+members.map(channel).join(" / ")+"</span>").join("")+'</div>'+
    '<small>'+ (used.size?used.size+" / 24 个通道 · 集体图表中会列出该指标实际纳入的通道或组。":
      "当前记录没有可确认的分组选用信息。")+'</small>');
}
function circuitItems(parts, out = [], repeat = "") {
  for(const item of parts) {
    if(item.kind==="repeat") circuitItems(item.parts,out,repeat+item.name+" ×"+item.count+" / ");
    else out.push({...item,repeat});
  }
  return out;
}
function timingImage(url) {
  return '<section class="timing-view"><div class="timing-tools"><button type="button" data-zoom="out" aria-label="缩小时序图">−</button>'+
    '<button type="button" data-zoom="in" aria-label="放大时序图">+</button>'+
    '<button type="button" data-zoom="reset">全图</button><output>100%</output></div>'+
    '<div class="timing-viewport"><div class="timing-content"><img src="'+text(url)+'" loading="lazy" decoding="async" '+
    'draggable="false" alt="完整 FPGA 程序时序"><span class="timing-focus" hidden></span></div></div></section>';
}
function prepareTiming(root) {
  const view=root.querySelector(".timing-viewport");
  const inner=root.querySelector(".timing-content");
  const image=inner.querySelector("img");
  let scale=1, left=0, top=0, drag=null;
  function update() {
    left=Math.max((1-scale)*view.clientWidth,Math.min(0,left));
    top=Math.max((1-scale)*view.clientHeight,Math.min(0,top));
    inner.style.transform=scale===1?"":"translate("+left+"px,"+top+"px) scale("+scale+")";
    view.classList.toggle("zoomed",scale>1);
    root.querySelector("output").textContent=Math.round(scale*100)+"%";
    root.querySelector('[data-zoom="out"]').disabled=scale===1;
    root.querySelector('[data-zoom="in"]').disabled=scale===8;
  }
  function zoom(next, x=view.clientWidth/2, y=view.clientHeight/2) {
    const previous=scale;
    scale=Math.max(1,Math.min(8,next));
    left=x-(x-left)*scale/previous;
    top=y-(y-top)*scale/previous;
    if(scale===1) inner.querySelector(".timing-focus").hidden=true;
    update();
  }
  root.addEventListener("click",event=>{
    const action=event.target.dataset.zoom;
    if(action) zoom(action==="reset"?1:scale*(action==="in"?1.5:1/1.5));
  });
  view.addEventListener("pointerdown",event=>{
    if(scale===1 || event.button!==0 || event.pointerType==="touch") return;
    drag={x:event.clientX-left,y:event.clientY-top};
    view.setPointerCapture(event.pointerId);
  });
  view.addEventListener("pointermove",event=>{
    if(!drag) return;
    left=event.clientX-drag.x;top=event.clientY-drag.y;update();
  });
  view.addEventListener("lostpointercapture",()=>{drag=null;});
  root.focusStage=([a,b])=>{
    const focus=()=>{
      const marker=inner.querySelector(".timing-focus");
      marker.style.left=a*100+"%";
      marker.style.width=(b-a)*100+"%";
      marker.hidden=false;
      scale=Math.max(2,scale);
      left=view.clientWidth*(.5-(a+b)*scale/2);
      top=view.clientHeight*(.5-.48*scale);
      update();
    };
    if(image.complete && image.naturalWidth) focus();
    else image.addEventListener("load",focus,{once:true});
  };
  update();
}
function renderTiming() {
  if (!timing) return;
  const parts=circuitItems(timing.parts);
  const annotations=run.report.interpretation?.circuit??[];
  const accepted=new Map(annotations.map(item=>[item.stage,item]));
  const logicalStage = name => /^(MW(?!_IDLE)|X_|PSK|global_420|globe_420(?!_IDLE)|address|addres|z_phi)/i.test(name);
  const circuit=parts.filter(p=>p.trigger || accepted.has(p.name) || logicalStage(p.name));
  const roleNames={mid_measurement:"中途测量",final_measurement:"末端读出",trigger:"采集触发",
    gate:"操作",preparation:"制备",unknown:"待核对"};
  const measured=Math.max(0,...run.report.batches.flatMap(batch=>batch.collective.map(row=>
    row.readout??(row.metric.startsWith("bright_")?Number(row.metric.slice(7)):0))));
  const probes=circuit.filter(item=>item.trigger&&/^probe$/i.test(item.name));
  const resolvedProbes=run.report.readout==="repeated"&&measured>0&&measured===probes.length;
  const nodes=circuit.map((item,i)=>{
    const entry=accepted.get(item.name);
    let role=roleNames[item.trigger?"trigger":entry?.role==="preparation"?"preparation":"gate"];
    if(item.trigger&&/^detect_[12]$/i.test(item.name)) role="前置探测";
    if(item.trigger&&/^detect_3$/i.test(item.name)) role="末端检测";
    if(resolvedProbes&&probes.includes(item)) {
      role=parts.slice(parts.indexOf(item)+1).some(next=>logicalStage(next.name))?"中途态读出":"末端态读出";
    }
    const operation=item.name;
    const lane=item.trigger?3:/^(PSK|address|addres)/i.test(item.name)?2:1;
    return '<button data-stage="'+item.id+'" class="'+(item.trigger?"readout":"")+
      '" style="grid-row:'+lane+';grid-column:'+(i+2)+'" title="'+text(item.name+" · "+role)+'">'+
      text(operation+(item.trigger?" · "+role:""))+'</button>';
  }).join("");
  const rails=["全局操作","寻址控制","采集"].map((item,i)=>'<strong style="grid-row:'+(i+1)+'">'+item+
    '</strong><span aria-hidden="true" class="rail" style="grid-row:'+(i+1)+'"></span>').join("");
  const points=run.report.plan.points;
  el("timing-body").innerHTML=
    (nodes?'<h3>线路步骤与读出</h3><div class="scroll circuit" style="grid-template-columns:70px repeat('+circuit.length+
      ',minmax(88px,max-content))">'+rails+nodes+
      '</div><small>点击步骤定位对应时序。无法核对逻辑测量映射时，保留采集触发标记。</small>':"")+
    '<div class="row"><h3>完整编程时序</h3><small>'+parts.length+' 个阶段 · '+formatDuration(timing.duration)+'</small>'+
      (points.length?'<label>扫描点 <select id="point">'+options(points.map((p,i)=>[i,(p.index??i+1)+" · "+
        Object.entries(p.values).map(([k,v])=>k.split(".").slice(-2,-1)[0]+" "+v).join(" / ")]),point)+'</select></label>':"")+
    '</div>'+timingImage(sourcePath()+"/timing.png?version="+revision+"&point="+point)+
    '<p id="stage-info" class="muted">用按钮缩放。放大后可拖动，也可点击线路步骤定位。</p>';
  prepareTiming(el("timing-body").querySelector(".timing-view"));
  if(stage) highlight(stage);
}
function highlight(id) {
  const selected=timing?.stage_positions?.[id];
  if(!selected) return;
  stage=id;
  el("timing-body").querySelector(".timing-view")?.focusStage(selected);
  const item=circuitItems(timing.parts).find(item=>item.id===id);
  el("stage-info").textContent=item.repeat+item.name+" · "+formatDuration(item.duration);
}
function chart(values, errors, coords, axes, caption, fit = null, overlays = []) {
  const width=700,height=250, x0=58,y0=20,pw=619,ph=191;
  const available=values.flatMap((value,i)=>value===null||value===undefined?[]:[i]);
  if (!available.length) return '<p class="muted">这个指标没有有效样本。</p>';
  let xmin=Math.min(...available.map(i=>coords[i]?.[0]??i)), xmax=Math.max(...available.map(i=>coords[i]?.[0]??i));
  if (xmin===xmax) {xmin-=0.5;xmax+=0.5;}
  const sx=value=>x0+pw*(value-xmin)/(xmax-xmin);
  const two=axes.length>=2;
  let low=Math.min(0,...available.map(i=>values[i])), high=Math.max(1,...available.map(i=>values[i]));
  if(caption==="平均光子计数") high=Math.max(1,...available.map(i=>values[i]))*1.12;
  if(caption==="拟合残差") {
    high=Math.max(.02,...available.map(i=>Math.abs(values[i])))*1.1;
    low=-high;
  }
  const sy=value=>y0+ph*(1-(value-low)/(high-low));
  const dots=[];
  const lines=[];
  if(two) {
    let ymin=Math.min(...available.map(i=>coords[i][1])), ymax=Math.max(...available.map(i=>coords[i][1]));
    if(ymin===ymax) {ymin-=0.5;ymax+=0.5;}
    const ypos=v=>y0+ph*(1-(v-ymin)/(ymax-ymin));
    for(const i of available) {
      const alpha=0.15+0.85*(values[i]-low)/(high-low);
      dots.push('<rect x="'+(sx(coords[i][0])-6)+'" y="'+(ypos(coords[i][1])-6)+'" width="12" height="12" rx="2" fill="#247d75" opacity="'+alpha+'"><title>'+
        text(coords[i].join(", ")+" · "+number(values[i]))+'</title></rect>');
    }
    lines.push('<text x="4" y="25">'+text(axes[1].name)+" "+number(ymax)+'</text><text x="4" y="209">'+number(ymin)+'</text>');
    lines.push('<text x="520" y="16">颜色从 '+number(low)+' 到 '+number(high)+'</text>');
  } else {
    for(let i=0;i<5;i++){
      const value=low+(high-low)*i/4;
      const y=sy(value);
      lines.push('<path class="grid" d="M'+x0+' '+y+'h'+pw+'"/><text x="4" y="'+(y+4)+'">'+number(value)+'</text>');
    }
    const connected=available.length>1 && available.length===values.length;
    if(connected&&!overlays.length) lines.push('<polyline class="curve" points="'+available.map(i=>sx(coords[i]?.[0]??i)+","+sy(values[i])).join(" ")+'"/>');
    for(const [index, observed] of overlays.entries()) {
      const color=probabilityColor(index);
      const valid=available.filter(i=>observed[i]!==null);
      const ordered=[...valid].sort((a,b)=>coords[a][0]-coords[b][0]);
      if(ordered.length===values.length) lines.push('<polyline style="fill:none;stroke:'+color+';stroke-width:2" points="'+
        ordered.map(i=>sx(coords[i][0])+","+sy(observed[i])).join(" ")+'"/>');
      for(const i of valid) dots.push('<circle fill="'+color+'" cx="'+sx(coords[i][0])+'" cy="'+sy(observed[i])+'" r="2.5"><title>'+
        text(number(observed[i]))+'</title></circle>');
    }
    if(fit) lines.push('<polyline class="fit" points="'+fit.x.map((value,i)=>sx(value)+","+sy(fit.y[i])).join(" ")+'"/>');
    for(const i of overlays.length?[]:available) {
      const x=sx(coords[i]?.[0]??i), y=sy(values[i]), error=errors?.[i]??0;
      if(error) dots.push('<path class="error" d="M'+x+' '+sy(values[i]-error)+'V'+sy(values[i]+error)+'"/>');
      dots.push('<circle class="mark" cx="'+x+'" cy="'+y+'" r="3"><title>'+text(number(values[i]))+'</title></circle>');
    }
  }
  return '<svg viewBox="0 0 '+width+' '+height+'" role="img" aria-label="'+text(caption)+'" class="chart">'+lines.join("")+
    '<path class="axis" d="M'+x0+' '+y0+'v'+ph+'h'+pw+'" fill="none"/>'+dots.join("")+
    '<text x="'+x0+'" y="232">'+number(xmin)+'</text><text x="665" y="232" text-anchor="end">'+number(xmax)+'</text>'+
    '<text x="350" y="232" text-anchor="middle">'+text((axes[0]?.name??"记录")+(axes[0]?.unit?" ("+axes[0].unit+")":""))+
    '</text></svg>';
}
function jointDistribution(row, batch, report) {
  const joined = batch.axes.length===1 && batch.points.length>1 ?
    '<div class="result-legend">'+row.states.map((value,i)=>'<span style="color:'+probabilityColor(i)+'">● '+text(value)+'</span>').join("")+'</div>'+
    chart(row.probability.map(p=>p[0]),null,batch.points,batch.axes,"联合布居",null,row.states.map((_,i)=>row.probability.map(p=>p[i]))) : "";
  const layout = deferredDetails("逐点联合布居",()=>table([...batch.axes.map(axis=>axis.name),...row.states.map(value=>"P("+value+")")],
    row.probability.map((probabilities,i)=>[...batch.points[i],...probabilities.map(number)])));
  const convention = report.state_mapping || "沿用归档位串。单组的通道顺序对应位串从左到右。";
  return '<section class="science-result"><h3>'+row.states[0].length+' 比特联合布居</h3><p class="muted">'+text(convention)+
    (row.states.length===4?" 奇偶性 = P(00) + P(11) − P(01) − P(10)。":
      " 奇偶性以偶数个 1 为正，奇数个 1 为负。")+'</p>'+joined+layout+'</section>';
}
function adaptivePanel(analysis) {
  if(!analysis) return "";
  const model=analysis.fit;
  const notes=analysis.notes.map(message=>'<li>'+text(message)+'</li>').join("");
  const explanation='<h3>'+text(fitKinds[analysis.protocol])+' · 自适应拟合</h3>';
  if(!model) return '<section class="science-result">'+explanation+'<ul>'+notes+'</ul></section>';
  const rows=Object.entries(model.parameters).map(([key,value])=>[parameterNames[key]??key,number(value),model.units[key]??""]);
  return '<section class="science-result">'+explanation+'<p class="muted">'+text(modelNames[model.model])+' · '+
    model.points+' 个有效点 · 相位参考点 '+number(model.phase_origin)+' '+text(analysis.axis.unit??"")+
    '</p>'+table(["拟合参数","数值","单位"],rows)+'<ul>'+notes+'</ul>'+
    deferredDetails("拟合残差与候选模型",()=>'<p class="muted">相对常量模型的 AICc 改善 '+number(model.aicc_gain)+'</p>'+
      chart(model.residuals,null,model.residual_x.map(x=>[x]),[analysis.axis],"拟合残差")+
      table(["模型","AICc"],model.models.map(item=>[modelNames[item.model],number(item.score)])))+'</section>';
}
function series(batch) {
  if(resultTab!=="channels") return batch[resultTab];
  return batch.channels.flatMap(row=>Object.entries(row.metrics).map(([metric,data])=>
    ({label:row.label,metric,members:row.members,...data})));
}
function numericResults(report) {
  const batch=report.batches[batchIndex];
  if(!batch) return "";
  const chartSeries=series(batch);
  const preferred=report.interpretation?.metric;
  const adaptive=resultTab==="collective"?(report.adaptive??[]).filter(item=>item.batch===batch.id):[];
  const matches=(row,item)=>row.metric===item.metric&&row.label===item.label&&(row.readout??null)===item.readout;
  if(curveIndex<0) {
    const fitIndex=chartSeries.findIndex(row=>adaptive.some(item=>matches(row,item)));
    const preferredIndex=chartSeries.findIndex(row=>row.metric===preferred ||
      (row.metric==="states"&&["parity","ends"].includes(preferred)));
    const statesIndex=chartSeries.findIndex(row=>row.metric==="states");
    curveIndex=fitIndex>=0?fitIndex:statesIndex>=0?statesIndex:preferredIndex>=0?preferredIndex:0;
  }
  const tabs=[["collective","集体结果"],["groups","分组结果"],["channels","分通道结果"]];
  const selected=chartSeries[curveIndex];
  let output='<div class="row"><div class="tabs">'+tabs.map(([key,label])=>
    '<button data-tab="'+key+'" aria-pressed="'+(key===resultTab)+'">'+label+'</button>').join("")+
    '</div><label>批次 <select id="batch">'+options(report.batches.map((b,i)=>[i,b.id]),batchIndex)+'</select></label></div>';
  if(!selected) return output+'<p class="muted">这个批次没有可核对的此类统计。</p>';
  const recipe=adaptive.find(item=>matches(selected,item));
  const labelFor=row=>row.label+" · "+titleFor(row.metric)+(row.readout?" · 读出 "+row.readout:"");
  output+='<div class="row"><label>指标 <select id="series">'+options(chartSeries.map((row,i)=>[i,labelFor(row)]),curveIndex)+'</select></label>';
  let values=selected.value, errors=selected.stderr, display=labelFor(selected);
  if(selected.metric==="states") {
    const choices=[["parity","奇偶性"],["ends","端点布居"],...selected.states.map(letter=>[letter,"P("+letter+")"])];
    if(!choices.some(([key])=>key===state)) state=recipe?.observable??(preferred==="ends"?"ends":"parity");
    output+='<label>观测量 <select id="state">'+options(choices,state)+'</select></label>';
    values=state==="parity"?selected.parity:state==="ends"?selected.ends:selected.probability.map(row=>row[selected.states.indexOf(state)]);
    errors=state==="parity"?selected.parity_stderr:values.map((v,i)=>v===null||!selected.shots[i]?null:Math.sqrt(v*(1-v)/selected.shots[i]));
    display+=" · "+choices.find(([name])=>name===state)[1];
  }
  const activeRecipe=recipe?.observable===(selected.metric==="states"?state:selected.metric)?recipe:null;
  const fit=activeRecipe?.fit??(!adaptive.length?report.inference?.find(row=>
    row.batch===batch.id&&row.metric===(selected.metric==="states"?state:selected.metric))?.fit:null);
  output+='</div><small>'+text((selected.groups?.length?"分组 "+selected.groups.join("、")+" · ":"")+
    (selected.members.length?"通道 "+selected.members.map(channel).join("、")+" · ":"通道映射未保存 · ")+batch.source)+
    (resultTab==="collective"?" · 误差按独立观测近似。":"")+'</small>';
  output+=chart(values,errors,batch.points,batch.axes,display,resultTab==="collective"?fit:null);
  output+=adaptivePanel(activeRecipe);
  output+=deferredDetails("逐点结果与误差",()=>table([...batch.axes.map(axis=>axis.name),"数值","近似标准误"],values.map((value,i)=>
    [...batch.points[i],value===null?"—":number(value),errors?.[i]==null?"—":number(errors[i])])));
  if(selected.metric==="states") output+=jointDistribution(selected,batch,report);
  const deductions=(report.inference??[]).filter(item=>item.batch===batch.id);
  if(deductions.length&&!adaptive.length) output+=details("寻优候选与拟合",'<div class="scroll"><pre>'+text(JSON.stringify(deductions.map(d=>d.fit?
    {指标:d.metric,拟合参数:d.fit.parameters,参数单位:d.fit.parameter_unit}:d),null,2))+'</pre></div>');
  if(batch.warnings?.length) output+='<div class="warnings">'+details("批次质量信息",
    '<ul>'+batch.warnings.map(message=>'<li>'+text(message)+'</li>').join("")+'</ul>')+'</div>';
  return output;
}
function supplemental(report) {
  if(report.controller) {
    const data=report.controller, rows=report.measurements??[];
    const best=data.best??{};
    return '<p>控制器状态 '+text(data.status??"—")+' · '+text(data.reason??"")+'</p>'+
      (best.point?table(["记录的候选参数","设定"],Object.entries(best.point)):"")+
      deferredDetails("逐点寻优结果",()=>table(["点","双体评分","单体评分"],rows.map(row=>[
        Object.values(row.point??{}).join(" / "),number(row.pair?.rate),number(row.single?.rate)])));
  }
  const cal=report.calibration;
  if(cal?.combined?.counts) {
    const selected=cal.combined;
    return '<h3>光子计数直方图 · 汇总</h3>'+chart(selected.counts,[],selected.counts.map((_,i)=>[i]),
      [{name:"光子计数"}],"平均光子计数")+
      table(["通道","归档阈值"],(cal.histograms??[]).map(row=>[channel(row.channel),row.archive_threshold]));
  }
  const raw=report.diagnostic;
  if(raw) {
    return '<p class="warnings">'+text(raw.warning)+'</p>';
  }
  return "";
}
function confirmationPanel(report) {
  const check=report.confirmation;
  if(!check) return '<section class="science-result confirmation" aria-label="Codex 确认"><h3>等待 Codex 确认</h3>'+
    '<p class="muted">下方显示本地计算和测量记录。此版本的逐条确认尚未完成。</p></section>';
  const labels={supported:"实测结论有依据",limited:"已确认 · 有适用限制",needs_review:"已确认 · 待补证据"};
  const checked=check.evidence;
  const scope=checked?(check.aggregate?"核对包含全实验汇总和 ":"本次核对包含 ")+checked.batches+"/"+checked.batch_count+" 个批次明细摘要"+
    (checked.fit_count?"和 "+checked.fits+"/"+checked.fit_count+" 项拟合摘要":"") +"。":"";
  const time=check.checked_at?new Date(check.checked_at).toLocaleString("zh-CN"):"";
  return '<section class="science-result confirmation" aria-label="Codex 确认"><h3>Codex 确认 · '+text(labels[check.verdict])+
    '</h3><p>'+text(check.summary)+'</p>'+
    (check.limits.length?'<ul>'+check.limits.map(item=>'<li>'+text(item)+'</li>').join("")+'</ul>':"")+
    '<small class="muted">'+text(scope+(time?" 确认时间 "+time:""))+'</small></section>';
}
function measurementOverview(report) {
  if(!report.batches.length) return "";
  return deferredDetails("批次与读出概况",()=>table(["批次","采集来源","扫描点","集体指标","分组读出","通道数"],
    report.batches.map(batch=>[batch.id,batch.source??"—",batch.points.length,
      batch.collective.map(row=>titleFor(row.metric)+(row.readout?" "+row.readout:"")).join("、"),
      batch.groups.length,batch.channels.length])));
}
function fitOverview(report) {
  const analyses=report.adaptive??[];
  if(analyses.length<2) return "";
  return deferredDetails("各批次与读出的拟合参数", ()=>table(["批次","读出","协议","观测量","模型","有效点","拟合参数"],
    analyses.map(item=>{
      const model=item.fit;
      const params=model?Object.entries(model.parameters).map(([key,value])=>
        (parameterNames[key]??key)+" "+number(value)+(model.units[key]?" "+model.units[key]:"")).join(" · "):"";
      return [item.batch,item.readout??"—",fitKinds[item.protocol],item.observable,
        model?modelNames[model.model]:"保留实测点",model?.points??"—",params];
    })));
}
function renderResults() {
  lazySections.clear();
  const report=run.report;
  el("outputs").innerHTML='<h2>图文结果 · v'+revision+'</h2>'+confirmationPanel(report)+measurementOverview(report)+numericResults(report)+
    fitOverview(report)+supplemental(report)+(!report.batches.length&&!report.diagnostic&&!report.controller&&!report.calibration?
      '<p class="muted">没有可核对的定量结果。</p>':"");
}
function render() {
  const report=run.report;
  el("detail").innerHTML=planPanel(report)+groupsPanel(report)+
    header("线路与对应 FPGA 时序",'<div id="timing-body"><p class="muted">'+
      (report.snapshot_id?"正在重建完整时序…":"源记录没有可重建的快照。")+'</p></div>')+
    '<section class="panel" id="outputs"></section>';
  renderResults();
  const versions=run.versions;
  const note=versions.find(item=>item.version===revision)?.note;
  el("feedback").hidden=false;
  el("feedback").innerHTML='<h2>与 Codex 复核</h2><p class="muted">当前实验的意见和重算结果会保存为新版本。</p><div class="versions tabs">'+
    versions.map(item=>'<button data-version="'+item.version+'" aria-pressed="'+(item.version===revision)+'">v'+item.version+'</button>').join("")+
    '</div>'+(note?'<p class="note">'+text(note)+'</p>':"")+
    '<form id="review"><label for="note">你的意见 · 可选</label><textarea id="note" required maxlength="4000" placeholder="例如：请只保留能够核对的读取窗口。"></textarea>'+
    '<button class="primary" '+(jobOn?"disabled":"")+'>发送并复核</button></form>';
}
async function refreshJob() {
  const job=await api("/api/job");
  if(job.active) {
    lastJob=job.number; jobOn=true; el("start").disabled=true;
    const button=document.querySelector("#review button"); if(button) button.disabled=true;
    status(job.message);
    const preview=job.preflight;
    if(preview && preview.name!==preflightName) {
      preflightName=preview.name;
      el("preflight").hidden=false;
      el("preflight").innerHTML='<div class="row"><div><strong>分析前预览 · '+text(preview.name)+
        '</strong><p class="muted">'+(preview.axes.length?text(preview.axes.map(a=>a.name+(a.unit?" "+a.unit:"")).join(" × "))+
          " · "+preview.points+" 个实际设定点":"查看该实验的程序阶段与对应时序")+
        '</p></div><button id="preview-timing" type="button">查看编程时序</button></div><div id="preflight-timing"></div>';
    }
  } else if(jobOn||job.number>lastJob) {
    lastJob=job.number; jobOn=false; el("start").disabled=false;
    el("preflight").hidden=true;preflightName="";
    const result=job.outcome;
    if(result?.review_id) {
      day=records.find(item=>item.id===result.review_id)?.date??day;
      el("day").value=day;await openRun(result.review_id,result.version);
    }
    else await catalog(true);
    const counts=result?.counts;
    status(job.error??(counts?"批次结束 · 新归档 "+["imported","historical","recomputed","needs_evidence","controller","controller_linked"].reduce(
      (n,key)=>n+(counts[key]??0),0)+" · 已复用 "+(counts.reused??0)+" · 待核对 "+(counts.needs_evidence??0)+
      " · Codex 确认 "+(result.confirmation?.confirmed??0)+" · 等待确认 "+(result.confirmation?.pending??0)+
      " · 读取异常 "+(counts.errors??0):job.message),Boolean(job.error||counts?.errors||result?.confirmation?.pending));
  }
}

el("day").addEventListener("change",()=>{day=el("day").value;el("search").value="";listRuns();
  const item=records.find(entry=>entry.date===day); if(item) openRun(item.id).catch(error=>status(error.message,true));});
el("search").addEventListener("input",listRuns);
document.addEventListener("click",event=>{
  if(event.target.id==="preview-timing"){
    api("/api/job/preflight").then(entry=>{
      if(!el("preflight-timing")) return;
      el("preflight-timing").innerHTML=entry.timing?timingImage("/api/job/preflight/timing.png"):
        '<p class="muted">当前记录没有可重建的 FPGA 时序。</p>';
      if(entry.timing) prepareTiming(el("preflight-timing").querySelector(".timing-view"));
    }).catch(error=>status(error.message,true));
    return;
  }
  const element=event.target.closest("[data-run],[data-tab],[data-version],[data-stage]");
  if(!element) return;
  const d=element.dataset;
  if(d.run) openRun(d.run).catch(error=>status(error.message,true));
  if(d.version) openRun(run.id,Number(d.version)).catch(error=>status(error.message,true));
  if(d.tab){resultTab=d.tab;curveIndex=-1;state="";renderResults();}
  if(d.stage) highlight(d.stage);
});
document.addEventListener("change",event=>{
  const id=event.target.id, value=event.target.value;
  if(id==="batch"){batchIndex=Number(value);curveIndex=-1;state="";renderResults();}
  if(id==="series"){curveIndex=Number(value);state="";renderResults();}
  if(id==="state"){state=value;renderResults();}
  if(id==="point"){point=Number(value);stage="";openTiming();}
});
document.addEventListener("scroll",event=>{
  if(event.target.id==="wave") el("track-labels").setAttribute("transform","translate("+event.target.scrollLeft+" 0)");
},true);
document.addEventListener("submit",async event=>{
  event.preventDefault();
  try {
    if(event.target.id==="process") {
      await api("/api/process",{root:el("root").value,start:el("start-date").value});
      jobOn=true;
      if(run?.report) status("已开始处理。原始目录按只读访问。");
      await refreshJob();
    } else if(event.target.id==="review") {
      await api(sourcePath()+"/review",{version:revision,note:el("note").value});
      jobOn=true;await refreshJob();
    }
  } catch(error) {status(error.message,true);}
});
catalog().then(refreshJob).catch(error=>status(error.message,true));
setInterval(()=>refreshJob().catch(error=>status(error.message,true)),1800);
