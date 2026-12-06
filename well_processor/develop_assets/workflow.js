"use strict";
const $ = id => document.getElementById(id);
const stageTitles = {sections:"Целые разрезы",scale:"Масштаб",wells:"Скважины",contacts:"Пересечения слоёв",water:"Уровни воды и глубины",uranium:"Красные зоны урана",vlm:"Породы по легенде",excel:"Целевой Excel",model:"3D скважин"};
let drawing, busy=false, capabilities, result, jobId, native=false;
const fmt = value => typeof value === "number" && Number.isFinite(value) ? value.toLocaleString("ru-RU",{maximumFractionDigits:2}) : "—";
const wait = ms => new Promise(resolve=>setTimeout(resolve,ms));
function node(tag,text){const item=document.createElement(tag);if(text!=null)item.textContent=text;return item;}
function stages(states={}){$("stages").replaceChildren(...Object.entries(stageTitles).map(([id,title])=>{const li=node("li",title);li.dataset.state=states[id]||"pending";return li;}));}
function selectedMethod(){return document.querySelector('input[name="method"]:checked')?.value;}
function enabled(){
  const readerReady = !$("vlm").checked || capabilities?.vlm.available;
  $("run").disabled=busy||!drawing||!readerReady||!capabilities?.export_available||!capabilities.methods.some(m=>m.id===selectedMethod()&&m.available);
  for(const field of document.querySelectorAll('#upload input, #upload select'))field.disabled=busy;
  if(capabilities){for(const m of capabilities.methods){const input=document.querySelector(`input[value="${m.id}"]`);input.disabled=busy||!m.available;input.parentElement.title=m.reason||m.architecture;}}
}
function select(file){if(!file||busy)return;drawing=file;$("file-title").textContent=file.name;$("file-info").textContent=`${fmt(file.size/1024**2)} МиБ`;
  $("raster").value="";$("raster-field").hidden=!/\.pdf$/i.test(file.name);$("page-field").hidden=!/\.(pdf|tiff?)$/i.test(file.name);$("page").value=1;$("result").hidden=true;$("status").textContent="";enabled();}
async function json(url,options){const response=await fetch(url,options);const value=await response.json();if(!response.ok)throw new Error(value.error||"Ошибка сервера");return value;}
$("drawing").addEventListener("change",e=>select(e.target.files[0]));
$("drop").addEventListener("dragover",e=>e.preventDefault());$("drop").addEventListener("drop",e=>{e.preventDefault();select(e.dataTransfer.files[0]);});
document.querySelectorAll('input[name="method"]').forEach(input=>input.addEventListener("change",enabled));
$("vlm").addEventListener("change",enabled);
function download(){const link=node("a");link.href=$("excel").href;link.download="Разрез.xlsx";document.body.append(link);link.click();link.remove();}
function linkJob(id){
  jobId=id;
  const anchor="job="+id;
  $("result").querySelector("header").id=anchor;
  $("result-link").hash=anchor;
}
$("upload").addEventListener("submit",async event=>{
  event.preventDefault();if(!drawing||busy)return;busy=true;enabled();$("result").hidden=true;stages();$("status").textContent="Загружаем чертёж…";
  try{
    const query=new URLSearchParams({name:drawing.name,page:$("page").value,method:selectedMethod(),vlm:$("vlm").checked?"1":"0"});
    if ($("raster").value) query.set("raster",$("raster").value);
    const sent=await json("/api/jobs?"+query,{method:"POST",body:drawing});
    linkJob(sent.id);
    history.replaceState(null,"",$("result-link").hash);
    await watch(jobId,true);
  }catch(error){$("status").textContent=error.message;}finally{busy=false;enabled();}
});
async function watch(id,automatic){
  for(;;){const job=await json("/api/jobs/"+id);$("status").textContent=job.message;stages(job.stages);
    if(job.state==="error")throw new Error(job.message);
    if(job.state==="done"){await showResult(id,job);if(automatic)download();return;}await wait(1800);}
}
async function showResult(id,job){
  result=await json(`/api/jobs/${id}/result.json`);const base=`/api/jobs/${id}/`;
  $("excel").href=base+encodeURIComponent("Разрез.xlsx");$("model").href=base+encodeURIComponent("Разрез-3D.html");$("archive").href=base+"sections.zip";
  $("model").hidden=!result.scene;
  const s=result.summary;$("summary").textContent=`${capabilities.methods.find(m=>m.id===s.method)?.name||s.method}: разрезов ${s.sections}, скважин ${s.wells}, интервалов ${s.intervals}, отметок воды ${s.water}, красных интервалов ${s.uranium}.`;
  $("result-note").textContent=job.note||"Автоматическая оцифровка. Координаты, источники измерений и статусы интервалов сохранены в Excel.";
  $("issues").replaceChildren(...result.issues.map(i=>node("li",`${i.message}: ${i.count}.`)));
  $("issues-title").textContent=result.issues.length?"Диагностика обработки":"Автоматические проверки структуры пройдены";
  $("issues-panel").open=result.issues.length>0;
  $("section").replaceChildren(...result.extraction.sections.map((s,i)=>new Option(`Разрез ${i+1}${s.line?" · "+s.line:""}`,i)));
  $("result").hidden=false;changeSection();$("result-title").focus();
}
function currentSection(){return result.extraction.sections[Number($("section").value)];}
function sectionWells(){const parts=new Set(result.request.parts.filter(p=>p.section_id===currentSection().id).map(p=>p.id));return result.request.wells.filter(w=>parts.has(w.part_id));}
function changeSection(){if(!currentSection()){$("source-scene").hidden=true;$("well").replaceChildren();$("intervals").replaceChildren();return;} $("source-scene").hidden=false;native=false;$("native").textContent="1:1";$("source-scene").style.width="100%";$("section-image").src=`/api/jobs/${jobId}/image?section=${$("section").value}`;
  $("well").replaceChildren(...sectionWells().map(w=>new Option(w.number||"Без номера · "+w.id.split(":").at(-1),w.id)));drawWell();}
function drawWell(){
  const section=currentSection();const all=sectionWells();const well=all.find(w=>w.id===$("well").value);const svg=$("source-overlay");svg.replaceChildren();svg.setAttribute("viewBox",`0 0 ${section.image_size_px.join(" ")}`);
  function shape(tag,attributes){const el=document.createElementNS("http://www.w3.org/2000/svg",tag);for(const [k,v]of Object.entries(attributes))el.setAttribute(k,v);svg.append(el);}
  for(const w of all){const p=result.request.parts.find(p=>p.id===w.part_id);const x0=p.image_origin_px[0]-p.source_bbox_px[0],y0=p.image_origin_px[1]-p.source_bbox_px[1];const active=w===well;
    for(const i of w.intervals){const [x,y]=i.bottom.source_px;shape("circle",{cx:x+x0,cy:y+y0,r:active?5:3,fill:active?"#206a52":"#639b8d",stroke:"white","stroke-width":1});}
    if(w.water_point){const [x,y]=w.water_point.source_px;shape("path",{d:`M${x+x0} ${y+y0-7}l7 7-7 7-7-7z`,fill:"#057ab4",stroke:"white"});}
    for(const ore of w.red_ore_intervals||[]){shape("line",{x1:ore.source_top_px[0]+x0,y1:ore.source_top_px[1]+y0,x2:ore.source_bottom_px[0]+x0,y2:ore.source_bottom_px[1]+y0,stroke:"#c42d32","stroke-width":active?7:4,opacity:.8});}
  }
  $("intervals").replaceChildren();if(!well){$("well-info").textContent="Скважины не найдены.";return;}
  $("well-info").textContent=`Скважина ${well.number||"без номера"}. Устье: ${fmt(well.collar.elevation_m)} м. Глубина воды: ${fmt(well.water_depth_m)} м. Забой: ${well.toe?fmt(well.toe.depth_m)+" м":"не подтверждён"}.`;
  const labels=new Map(result.labels.labels.map(l=>[l.interval_id,l]));
  for(const i of well.intervals){const l=labels.get(i.id);const row=node("tr");const text=l?.geometry_review?"Граница не разрешена алгоритмом. ":l?.code?"Сопоставление с легендой. ":"Не определено. ";
    for(const cell of [i.order,`${fmt(i.top.depth_m)}–${fmt(i.bottom.depth_m)}`,fmt(i.bottom.elevation_m),`${fmt(i.top.source_px[1])}–${fmt(i.bottom.source_px[1])}`,l?.name||"Не определено",text+(l?.evidence||"")])row.append(node("td",cell));
    if(i.focus){
      const base=`/api/jobs/${jobId}/interval-view?id=${encodeURIComponent(i.id)}`;
      const addView=(title,view)=>{const a=node("a",title);a.href=base+"&view="+view;a.target="_blank";a.rel="noopener";row.lastElementChild.append(a);};
      row.lastElementChild.append(document.createElement("br"));
      addView("Кадр А–Б","overview");
      if(i.focus.detail){row.lastElementChild.append(" · ");addView("Штриховка ×2","detail");}
    }
    $("intervals").append(row);}
}
$("section").addEventListener("change",changeSection);$("well").addEventListener("change",drawWell);
$("overlay").addEventListener("change",()=>$("source-overlay").style.display=$("overlay").checked?"":"none");
$("native").addEventListener("click",()=>{native=!native;$("source-scene").style.width=native?currentSection().image_size_px[0]+"px":"100%";$("native").textContent=native?"Вписать":"1:1";});
stages();
const savedJob=location.hash.match(/^#job=([a-f0-9]{32})$/)?.[1];
if(savedJob)linkJob(savedJob);
(async()=>{try{capabilities=await json("/api/capabilities");
  $("vlm-note").textContent=capabilities.vlm.available
    ? "Модель получает вырезки слоёв и печатные образцы с ID. Названия в Excel берутся из справочника."
    : `${capabilities.vlm.reason}. Для автономной обработки снимите флажок DeepSeek.`;
  $("legend-note").textContent=`Справочник пород из первой папки, стр. ${capabilities.legend.page}. Всего позиций — ${capabilities.legend.count}.`;
  $("method-note").textContent=capabilities.methods.filter(m=>!m.available).map(m=>m.name+": "+m.reason).join(". ");
  if(!capabilities.methods.find(m=>m.id===selectedMethod())?.available){const first=capabilities.methods.find(m=>m.available);if(first)document.querySelector(`input[value="${first.id}"]`).checked=true;}
  $("status").textContent=capabilities.export_available?"":"На сервере требуется настройка экспорта Excel.";enabled();
  if(savedJob){busy=true;enabled();try{await watch(savedJob,false);}finally{busy=false;enabled();}}
}catch(error){$("status").textContent=error.message;}})();
