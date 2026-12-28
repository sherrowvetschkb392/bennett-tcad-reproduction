"use strict";
// All values come from the checked-in simulated examples. No API or telemetry.
const el = id => document.getElementById(id);
const set = (id, value) => { el(id).textContent = value; };
const query = new URLSearchParams(location.search);
let zh = query.get("lang") === "zh" || (!query.has("lang") && navigator.language.startsWith("zh"));
const t = (en, cn) => zh ? cn : en;
let id = 49, selected = [];
const title = i => String(i).padStart(5,"0");
const fmt = n => n.toFixed(2);
const num = n => n.toFixed(1).replace("-","−");
const key = a => a.join("");
const index = a => replay.triples.findIndex(b => key(a) === key(b));
const volt = i => num(replay.v[i]);

function draw(d) {
  const n = d.gates.length;
  const w = el("graph").clientWidth < 440 ? 370 : 570;
  el("graph").setAttribute("viewBox","0 0 "+w+" 232");
  const x = i => 33 + (replay.v[i]+6)*(w-54)/56;
  const y = a => 193-25*a;
  let svg = '<g font-size="12" fill="currentColor">';
  for (let j=0;j<=7;j++) {
    svg += `<path d="M25 ${y(j)}H${w-10}" stroke="#e2e9e7"/><text x="15" y="${y(j)+4}" text-anchor="end">${j}</text>`;
  }
  svg += `<path d="M25 ${y(Math.log10(5))}H${w-10}" stroke="#899895" stroke-dasharray="3 5"/>`;
  for (let j=0;j<=50;j+=10) {
    svg += `<text x="${33+(j+6)*(w-54)/56}" y="210" text-anchor="middle">${j}</text>`;
  }
  svg += `<text x="${w/2}" y="229" text-anchor="middle">${t("Gate voltage","栅压")} (V)</text>`;
  for (const i of selected) {
    svg += `<rect x="${x(i)-6}" width="12" y="12" height="181" rx="3" fill="#007768" opacity=".11"/><path d="M${x(i)} 12V193" stroke="#006559" stroke-dasharray="3 4"/>`;
  }
  for (const b of [0,1]) {
    const color=b?"#b5451f":"#006559";
    const pts=d.gates.map((i,j) => [x(i),y(d.logs[b*n+j])]);
    svg += `<polyline points="${pts.join(" ")}" fill="none" stroke="${color}" stroke-width="1.6" stroke-dasharray="4 3" opacity=".72"/>`;
    pts.forEach(([px,py],j)=>{
      const s=b?'<path d="M0 -5L5 0L0 5L-5 0Z"/>':'<circle r="4.6"/>';
      svg += `<g transform="translate(${px} ${py})" fill="${color}" stroke="white" stroke-width="1"><title>${volt(d.gates[j])} V · ${b?"1.0":"0.1"} V · ${d.logs[b*n+j].toFixed(4)}</title>${s}</g>`;
    });
  }
  el("graph").innerHTML=svg+"</g>";
  el("graph").setAttribute("aria-label",t("Initial and follow-up log currents relative to F. Table below.","初测和补测的对数电流，按 F 归一化。数据表见下方。"));
  el("table").innerHTML='<thead><tr><th>Vgs (V)</th><th>Vds 0.1 V</th><th>Vds 1.0 V</th></tr></thead><tbody>'+
    d.gates.map((i,j)=>`<tr><td>${volt(i)}</td><td>${d.logs[j].toFixed(4)}</td><td>${d.logs[j+n].toFixed(4)}</td></tr>`).join("")+"</tbody>";
}

function render(focus) {
  const d=replay.devices[id], up=!!d.chosen, model=up && key(selected)===key(d.chosen);
  const done=selected.length===3;
  document.documentElement.lang=zh?"zh-CN":"en";
  set("lang",t("中文","English"));
  set("caption",t("WS₂  /  100 SIMULATED TRANSISTORS","WS₂  /  100 颗仿真晶体管"));
  set("title",t("Which three voltages would you remeasure?","你会选哪三个栅压再测一次？"));
  set("lead",t("Spend six extra readings on a WS₂ transistor. See whether your choices beat the model’s barrier estimate.","每个栅压下再测两个电流。用同样的六次额外读数，比较你和模型各自选点后的势垒估计。"));
  set("sample",t("Device","器件编号"));
  el("device").value=id;
  el("prev").ariaLabel=t("Previous device","上一颗");
  el("next").ariaLabel=t("Next device","下一颗");
  document.querySelectorAll("[data-id]").forEach((b,i)=>{
    b.textContent=[t("Improves","误差变小"),t("Worsens","误差变大"),t("Stops at 8","初测即停")][i]+" · "+b.dataset.id;
    b.classList.toggle("active",Number(b.dataset.id)===id);
  });
  set("current",t("Log current · log₁₀(I/F)","对数电流 · log₁₀(I/F)"));
  set("choose",up?t("Gate voltage (V)","栅压 (V)")+" · "+selected.length+"/3":t("Stopped after eight readings","完成八次读数后停止"));
  set("reset",model?t("Try your own picks","自己选三个点"):t("Use model picks","使用模型选点"));
  el("reset").hidden=!up;
  el("gates").hidden=!up;
  el("gates").replaceChildren();
  if (up) replay.v.forEach((_,i)=>{
    const b=document.createElement("button");
    b.textContent=volt(i);
    b.setAttribute("aria-pressed",String(selected.includes(i)));
    b.onclick=()=>{
      if (selected.includes(i)) selected=selected.filter(j=>j!==i);
      else selected=done?[i]:[...selected,i].sort((a,b)=>a-b);
      render(i);
    };
    el("gates").append(b);
  });
  if (focus!==undefined) el("gates").children[focus].focus({preventScroll:true});
  set("note",!up?t("The policy requested no further measurements for this device.","原策略对这颗器件没有请求更多电流。"):done?t("Shaded columns mark selected voltages. Pick a new point to start again.","色带标出已选栅压。点击未选电压可重新开始。"):t("Select three voltages to see your estimate.","选满三个电压后显示你的估计值。"));
  draw(d);
  const y=done?d.after[index(selected)]:d.before;
  const base=Math.abs(d.before-d.reference), err=Math.abs(y-d.reference);
  set("badge",t("Readings","电流读数")+"   "+(!up?"8":done?"8 + 8 + 6 = 22":"8 + 8 = 16"));
  set("result",!done?t("Barrier estimate","势垒估计"):model?t("Barrier with model picks","模型选点后的势垒"):t("Barrier with your picks","你选点后的势垒"));
  set("estimate",fmt(y));
  set("ref",t("TCAD reference","TCAD 设定值"));set("truth",fmt(d.reference)+" meV");
  set("error",t("Absolute error (meV)","绝对误差 (meV)"));
  const bars=[[up?t("Before repeats","复测前"):t("Initial estimate","初测结果"),base,"#657b80"]];
  if(up) bars.push([t("Model picks","模型选点"),Math.abs(d.after[index(d.chosen)]-d.reference),"#006559"]);
  if(done&&!model) bars.push([t("Your picks","你的选点"),err,"#b5451f"]);
  const max=Math.max(1,...bars.map(a=>a[1]));
  el("bars").innerHTML=bars.map(([name,z,color])=>`<div class="line"><span>${name}</span><b>${fmt(z)}</b></div><div class="track"><div style="width:${z/max*100}%;background:${color}"></div></div>`).join("");
  set("summary",done?(err<=base?t("Error decreased by ","误差减少 "):t("Error increased by ","误差增加 "))+fmt(Math.abs(base-err))+" meV":up?t("Waiting for three gate voltages.","请选满三个栅压。"):t("No repeat budget used.","没有使用复测预算。"));
  set("tableTitle",t("View the readings before repeats · log₁₀(I/F)","查看复测前的读数 · log₁₀(I/F)"));
  set("method",t("Precomputed replay of the first 100 simulated WS₂ devices, with independent noise. The model picks the voltages where small changes in current move its estimate the most. F is the original current floor. A dashed horizontal line marks 5F. Lines between readings guide the eye. Overlapping symbols indicate equal or nearly equal readings.","基于前 100 颗 WS₂ 仿真器件预先计算，两次读数误差独立。模型优先复测电流稍有改变就会明显影响估计的栅压。F 为原电流下限，水平虚线标出 5F。点间连线仅供观察趋势，电流相近时标记会重叠。"));
  set("report",t("Results on 25,000 devices ↗","25,000 颗器件的结果 ↗"));
  set("data",t("Data sources ↗","数据来源 ↗"));set("star",t("Star on GitHub ☆","在 GitHub 收藏 ☆"));
  set("copy",t("Copy replay link","复制本次回放链接"));
  el("copy").hidden=up&&!done;
  el("link").hidden=true;
  const hash="#"+id+(done&&!model?"-"+key(selected):"");
  const route="?lang="+(zh?"zh":"en")+hash;
  if (location.protocol!=="file:") history.replaceState(null,"",location.pathname+route);
  el("link").value="https://sherrowvetschkb392.github.io/bennett-tcad-reproduction/"+route;
}
function openDevice(i, picks) {
  id=(i+100)%100;
  const def=replay.devices[id].chosen;
  selected=def && picks && index(picks)>=0?picks:(def||[]).slice();
  render();
}
replay.devices.forEach((_,i)=>el("device").add(new Option(title(i),i)));
el("device").onchange=e=>openDevice(Number(e.target.value));
el("reset").onclick=()=>{
  if(key(selected)===key(replay.devices[id].chosen)){ selected=[];render(); }
  else openDevice(id);
};
el("prev").onclick=()=>openDevice(id-1);
el("next").onclick=()=>openDevice(id+1);
el("lang").onclick=()=>{zh=!zh;render();};
document.querySelectorAll("[data-id]").forEach(b=>b.onclick=()=>openDevice(Number(b.dataset.id)));
window.addEventListener("resize",()=>draw(replay.devices[id]));
el("copy").onclick=async()=>{
  try {
    await navigator.clipboard.writeText(el("link").value);
    set("copy",t("Link copied","链接已复制"));
  } catch {
    el("link").ariaLabel=t("Replay link","回放链接");
    el("link").hidden=false;
    el("link").select();
  }
};
function fromLink(){
  const parts=location.hash.match(/^#(\d{1,2})(?:-([0-7]{3}))?$/);
  openDevice(parts?Number(parts[1]):49,parts?.[2]?.split("").map(Number));
}
window.addEventListener("hashchange",fromLink);
fromLink();
