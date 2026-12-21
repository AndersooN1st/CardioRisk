"use strict";
const byId = id => document.getElementById(id);
const design = {
  nhefs: {
    profiles: [
      [52,1,134,84,178,81,72,5.8,43,146],
      [41,0,116,76,165,61,74,4.7,45,138],
      [62,1,154,92,174,86,79,6.6,40,151]
    ],
    groups: [
      ["user","Общие данные",{age:"лет",male:["Женский","Мужской"],height:"см",weight:"кг"}],
      ["pulse","Осмотр",{systolic:"мм рт. ст.",diastolic:"мм рт. ст.",pulse:"уд/мин",bmi:"кг/м²"}],
      ["lab","Анализы крови",{cholesterol:"ммоль/л",albumin:"г/л",hemoglobin:"г/л"}]
    ],
    pageTitle: "Госпитализация за 10 лет",
    subtitle: "Прогноз по основному диагнозу в выписке. Только для вымышленных примеров.",
    formTitle: "Первый визит",
    formNote: "Диапазоны полей ограничивают ввод в демо. Они не определяют медицинскую норму.",
    scope: "США · 11 349 участников · Осмотры 1971–1975",
    warning: "Часть выписок отсутствует. Данные США, осмотры 1971–1975 годов.",
    credit: "NHANES I / NHEFS · National Center for Health Statistics",
    options: ["А · Мужчина, 52 года", "Б · Женщина, 41 год", "В · Мужчина, 62 года"],
    contrast: ["Холестерин к осмотру", "Все анализы к осмотру", "Ещё два анализа к холестерину"],
    labels: ["Осмотр", "С холестерином", "Со всеми тремя анализами"],
    ticks: [-0.006, -0.004, -0.002, 0, 0.002],
    digits: 5, precision: 2, sample: "cholesterol", step: 2
  },
  elips: {
    profiles: [
      [62,1,132,0,0,0,5.2,6.3],
      [55,0,120,0,0,0,4.7,5.6],
      [73,1,148,1,1,0,6.2,9.1]
    ],
    groups: [
      ["user","Общие данные",{age:"лет",male:["Женский","Мужской"]}],
      ["pulse","Осмотр и анамнез",{systolic:"мм рт. ст.",diabetes:["Нет","Да"],prior_mi:["Нет","Да"],prior_stroke:["Нет","Да"]}],
      ["lab","Анализы крови",{cholesterol:"ммоль/л",glucose:"ммоль/л"}]
    ],
    pageTitle: "Как ведёт себя модель ELIPS",
    subtitle: "Вымышленный профиль после ОКС. Чтобы оценить пользу глюкозы на всей группе, откройте «Эксперимент».",
    formTitle: "Данные к выписке",
    formNote: "Укажите показатели исходного обследования. Перенесённые заболевания относятся к периоду до этого поступления. Диапазоны ввода не задают медицинскую норму.",
    scope: "Швейцария · 2 439 участников · Набор 2009–2012",
    warning: "Срок наблюдения зависит от дня выписки. Данные Швейцарии за 2009–2012 годы.",
    credit: "ELIPS · Carballo et al. · PLOS ONE, 2019",
    options: ["А · Мужчина, 62 года", "Б · Женщина, 55 лет", "В · Мужчина, 73 года"],
    contrast: ["Добавили холестерин", "Добавили оба анализа", "Глюкоза сверх холестерина"],
    labels: ["Осмотр и анамнез", "С холестерином", "С холестерином и глюкозой"],
    ticks: [-0.0005, -0.00025, 0, 0.00025, 0.0005],
    digits: 6, precision: 4, sample: "glucose", step: 3
  }
};
const number = (n,d=2) => n.toFixed(d).replace(".", ",").replace("-", "−");
const pct = n => number(n*100) + "%";
const signed = (n,d=2) => (n>0?"+":"") + number(n,d);
const names = {mi:"Инфаркт",stroke:"Инсульт"};

const compact = byId("compact");
function compactMode() {
  const target = byId("output").hidden ? "error" : "cards";
  compact.hidden = (document.body.dataset.study==="elips" && !byId("output").hidden) || byId("demo").hidden || byId(target).getBoundingClientRect().bottom > 15;
}

function enableZoom() {
  for (const image of document.querySelectorAll(".paper img")) {
    const button = document.createElement("button");
    const frame = document.createElement("div");
    button.className = "figureZoom";
    frame.className = "figureFrame";
    button.textContent = "Увеличить график";
    button.setAttribute("aria-expanded", "false");
    image.before(button,frame);
    frame.append(image);
    button.onclick = () => {
      const zoom = frame.classList.toggle("zoom");
      frame.tabIndex = zoom ? 0 : -1;
      button.textContent = zoom ? "Уменьшить график" : "Увеличить график";
      button.setAttribute("aria-expanded", zoom);
    };
  }
}

// A mounted form only sees the selected engine, report and saved profile.
function mount(study, saved) {
  const {limits,titles,featureNames,convert,evaluate,EVIDENCE} = STUDIES[study];
  const ui = design[study];
  const {profiles,groups,precision,ticks,digits,sample,step} = ui;
  const units = Object.assign({}, ...groups.map(g=>g[2]));
  document.body.dataset.study = study;
  for (const id of ["pageTitle","subtitle","formTitle","formNote","warning"]) {
    byId(id).textContent = ui[id];
  }
  const elips = study === "elips";
  const outcomeLabels = elips ? names : {mi:"Код инфаркта",stroke:"Код инсульта"};
  byId("caution").hidden = !elips;
  byId("paradox").hidden = !elips;
  byId("demoTab").textContent = elips ? "Разбор модели" : "Расчёт";
  byId("studyTab").textContent = elips ? "Эксперимент" : "Результаты";
  const first = byId(elips?"studyTab":"demoTab");
  first.parentNode.prepend(first);
  byId("preset").replaceChildren(...ui.options.map((label,i)=>new Option(label,i)));
  const custom = new Option("Свой пример","custom");
  custom.hidden = true;
  byId("preset").add(custom);
  byId("study").replaceChildren(byId(study+"Report").content.cloneNode(true));
  byId("profile").querySelector("button").title = "Сбросить только " + study.toUpperCase();
  byId("output").querySelector("details").open = false;
  const keys = Object.keys(limits);
  let {selected="mi", expanded=false, pinned=null} = saved || {};
  let current, inputs;
  function control(k,unit) {
    let el;
    if (Array.isArray(unit)) {
      el = `<select id="${k}">${unit.map((s,i)=>`<option value="${i}">${s}</option>`).join("")}</select>`;
    } else if (k === "bmi") {
      el = '<output id="bmi" for="height weight"></output>';
    } else {
      const [lo,hi] = limits[k];
      const mode = ["weight","height","glucose","cholesterol"].includes(k) ? "decimal" : "numeric";
      el = `<input type="text" inputmode="${mode}" id="${k}" required maxlength="10" title="${lo}–${hi}">`;
    }
    return `<label class="field ${k}" for="${k}">${titles[k] || "Индекс массы тела"}<span class="entry">${el}<span>${typeof unit==="string" ? unit : ""}</span></span></label>`;
  }
  byId("fields").innerHTML = groups.map(([icon,title,group]) =>
    `<fieldset><legend><svg aria-hidden="true"><use href="#${icon}Icon"/></svg>${title}</legend><div class="grid">${Object.entries(group).map(pair=>control(...pair)).join("")}</div></fieldset>`).join("");

  function loadExample(i) {
    if (!profiles[i]) return;
    setInputs(Object.fromEntries(keys.map((k,j)=>[k,profiles[i][j]])),String(i));
  }
  function setInputs(data,preset) {
    for (const k of keys) byId(k).value = String(data[k]).replace(".",",");
    byId("preset").value = preset;
    update();
  }
  function update() {
    inputs = Object.fromEntries(keys.map(key => {
      const el = byId(key);
      el.removeAttribute("aria-invalid");
      const s = el.value.trim().replace(",",".");
      return [key, /^\d+(?:\.\d+)?$/.test(s) ? Number(s) : NaN];
    }));
    try {
      const raw = convert(inputs);
      current = evaluate(raw);
      if (byId("bmi")) byId("bmi").value = number(raw.BMI,1);
      byId("output").hidden = false;
      byId("error").hidden = true;
    } catch (e) {
      current = null;
      for (const id of ["bars","cards","diffList"]) byId(id).replaceChildren();
      if (byId("bmi")) byId("bmi").value = "—";
      byId("output").hidden = true;
      byId("error").hidden = false;
      byId("error").textContent = e.message;
      byId("compact").innerHTML = '<span class="fault"></span>';
      byId("compact").firstChild.textContent = e.message;
      for (const k of keys) {
        if (e.message.startsWith(titles[k]+" —") ||
            (e.message.startsWith("Верхнее давление") && ["systolic","diastolic"].includes(k)) ||
            (e.message.startsWith("ИМТ") && ["height","weight"].includes(k))) {
          byId(k).setAttribute("aria-invalid","true");
        }
      }
      compactMode();
      return;
    }
    byId("compact").innerHTML = Object.entries(outcomeLabels).map(([k,title]) =>
      `<span class="${k}">${title} <b>${pct(current[k].probability)}</b></span>`).join("");
    byId("cards").innerHTML = Object.entries(outcomeLabels).map(([key,title]) => {
      const risk = current[key].probability;
      const prev = pinned ? pinned.result[key].probability : EVIDENCE[key].rate;
      const delta = 100*(risk-prev);
      const change = Math.abs(delta)<1e-10 ? "Без изменений" :
        (Math.abs(delta)<0.005 ? (delta>0 ? "Рост" : "Снижение")+" < 0,01" : signed(delta))+" п. п.";
      return `<article class="outcome ${key}">${elips?"":anatomy[key]}<h2>${title}</h2>
        <strong>${number(100*risk)}<small>%</small></strong>
        <p>${pinned? "Было" : "Частота на тесте"} <b>${pct(prev)}</b>${pinned ? `<em>${change}</em>` : ""}</p>
        </article>`;
    }).join("");
    byId("pin").querySelector("span").textContent = pinned ? "Убрать сравнение" : "Зафиксировать для сравнения";
    byId("hint").querySelector("p").textContent = pinned ?
      "Разница в прогнозах не показывает эффект лечения." : "Сравнить на примере";
    const direction = inputs[sample] + step <= limits[sample][1] ? 1 : -1;
    const next = Number((inputs[sample] + direction * step).toFixed(9));
    byId("sample").hidden = Boolean(pinned);
    byId("sample").textContent = titles[sample] + " " + String(inputs[sample]).replace(".",",") +
      " → " + String(next).replace(".",",") + " ммоль/л";
    byId("sample").onclick = () => {
      pinned = {values:inputs,result:current,preset:byId("preset").value};
      expanded = false;
      setInputs({...inputs,[sample]:next},"custom");
    };
    byId("difference").hidden = !pinned;
    if (pinned) {
      const changed = keys.filter(k=>inputs[k]!==pinned.values[k]);
      const fmt = (k,v) => Array.isArray(units[k]) ? units[k][v] : String(v).replace(".",",");
      byId("diffList").innerHTML = changed.map(k=>`<span>${titles[k]} <b>${fmt(k,pinned.values[k])} → ${fmt(k,inputs[k])}</b></span>`).join("") || "Значения обоих профилей совпадают.";
      byId("restore").hidden = !changed.length;
    }
    renderFactors();
    compactMode();
  }
  function renderFactors() {
    for (const k of Object.keys(names)) byId(k).setAttribute("aria-pressed",k===selected);
    const items = Object.entries(current[selected].log_odds_shap)
      .map(([k,v])=>[k,v-(pinned ? pinned.result[selected].log_odds_shap[k] : 0)])
      .sort((a,b)=>Math.abs(b[1])-Math.abs(a[1]));
    const nonzero = pinned ? items.filter(([,v])=>v!==0) : items;
    const max = Math.max(...items.map(item => Math.abs(item[1])),0.000001);
    byId("factorTitle").textContent = pinned ? "Что изменилось" : "Вклад признаков";
    byId("context").textContent = pinned ? "Разница с исходным профилем в логарифмах шансов." :
      "Относительно среднего по обучению, в логарифмах шансов.";
    byId("bars").innerHTML = nonzero.slice(0,expanded ? items.length : 5).map(([k,v]) => {
      const width = Math.abs(v)/max*49;
      const label = v===0 ? "0" : Math.abs(v)<0.5*10**(-precision) ?
        (v<0?"−":"+")+"&lt;"+number(10**(-precision),precision) : signed(v,precision);
      return `<div class="bar"><span>${featureNames[k]}</span><div class="axis"><i class="${v<0?"negative":"positive"}" style="width:${width}%"></i></div><b>${label}</b></div>`;
    }).join("") || '<p class="empty">Измените показатели или выберите другой профиль.</p>';
    byId("more").hidden = nonzero.length<=5;
    byId("more").textContent = expanded ? "Оставить 5 главных" : "Все признаки ("+nonzero.length+")";
    byId("more").setAttribute("aria-expanded", expanded);
  }

  function showStudyData() {
    const pos = n => 100*(n-ticks[0])/(ticks[4]-ticks[0]);
    byId("intervals").innerHTML = Object.entries(outcomeLabels).map(([k,title])=>
      `<div class="forest ${k}"><h3>${title}</h3>${EVIDENCE[k].deltas.map(([v,lo,hi],i)=>
        `<div class="comparison">
           <div>${ui.contrast[i]}</div>
           <div class="line" aria-hidden="true"><i style="left:${pos(lo)}%;width:${pos(hi)-pos(lo)}%"></i><b style="left:${pos(v)}%"></b></div>
           <div class="estimate"><strong>${signed(v,digits)}</strong> [${signed(lo,digits)} … ${signed(hi,digits)}]</div>
         </div>`).join("")}
         <div class="ruler">${ticks.map(t=>`<span>${t ? signed(t,5).replace(/0+$/,"") : "0"}</span>`).join("")}</div>
       </div>`).join("");
    byId("lossTable").innerHTML = ui.labels.map((label,i)=>
      `<tr><th scope="row">${label}</th>${Object.keys(names).map(k=>`<td>${number(EVIDENCE[k].loss[i],digits)}</td>`).join("")}</tr>`).join("");
  }
  function switchViews(sections) {
    for (const section of sections) byId(section+"Tab").onclick = () => {
      for (const key of sections) {
        byId(key).hidden = key!==section;
        byId(key+"Tab").setAttribute("aria-pressed",key===section);
      }
    };
  }
  byId("preset").onchange = e => loadExample(e.target.value);
  byId("profile").oninput = () => { byId("preset").value = "custom"; update(); };
  byId("profile").onsubmit = e => e.preventDefault();
  byId("profile").onreset = e => {
    e.preventDefault(); pinned = null; expanded = false; selected = "mi"; loadExample(0);
  };
  byId("pin").onclick = () => {
    pinned = pinned ? null : {values:inputs,result:current,preset:byId("preset").value};
    expanded = false;
    update();
  };
  byId("restore").onclick = () => setInputs(pinned.values,pinned.preset);
  byId("more").onclick = () => { expanded = !expanded; renderFactors(); };
  for (const k of Object.keys(names)) byId(k).onclick = () => { selected = k; renderFactors(); };
  switchViews(["cal","err"]);
  // A controlled one-variable change, separate from the paired model comparison.
  function priorExample() {
    selected = "stroke";
    expanded = false;
    pinned = null;
    loadExample(0);
    pinned = {values:inputs,result:current,preset:"0"};
    setInputs({...inputs, prior_stroke:1},"custom");
    if (!byId("demo").hidden) byId("cards").scrollIntoView({block:"center"});
  }
  byId("priorExample").onclick = elips ? priorExample : null;
  byId("back").onclick = () => {
    if (elips) priorExample();
    byId("demoTab").click();
    byId("demoTab").focus();
  };
  if (elips) renderExperiment(EVIDENCE.experiment);
  renderExtra(study,STUDIES[study].SUPPLEMENT);
  showStudyData();
  enableZoom();
  if (saved) {
    for (const k of keys) byId(k).value = saved.values[k];
    byId("preset").value = saved.preset;
    if (saved.errors) byId("errTab").click();
    update();
  } else loadExample(0);

  // Preserve the literal strings, including an incomplete decimal or invalid value.
  return () => ({
    values: Object.fromEntries(keys.map(k => [k,byId(k).value])),
    preset: byId("preset").value, selected, expanded, pinned, errors: !byId("err").hidden
  });
}

const views = ["demo","study","about"];
const landing = {nhefs:"demo",elips:"study"};
const sessions = new Map();
let active, view, snapshot;

function navigate() {
  const [id,part] = location.hash.slice(1).split("/");
  const study = Object.hasOwn(design,id) ? id : "nhefs";
  view = views.includes(part) ? part : landing[study];
  if (study !== active) {
    if (snapshot) sessions.set(active,snapshot());
    snapshot = mount(study,sessions.get(study));
    active = study;
  }
  for (const key of Object.keys(design)) byId(key).setAttribute("aria-pressed",key===study);
  for (const key of views) {
    byId(key).hidden = key !== view;
    byId(key+"Tab").setAttribute("aria-pressed",key===view);
  }
  const both = view === "about";
  byId("scope").textContent = both ? "Два независимых исследования" : design[study].scope;
  byId("credit").textContent = both ? "NCHS · Carballo et al., PLOS ONE (2019)" : design[study].credit;
  byId("printTitle").textContent = both ? "NHEFS / ELIPS" : study.toUpperCase();
  document.title = "CardioRisk · " + byId("printTitle").textContent + " · " + byId(view+"Tab").textContent;
  window.scrollTo(0,0);
  compactMode();
}

// The overview compares fixed-C models within a cohort, never two patient scores.
for (const id of Object.keys(design)) {
  const ref = id === "nhefs" ? 0 : 1;
  byId(id+"Loss").innerHTML = Object.entries(names).map(([k,title]) => {
    const {loss} = STUDIES[id].EVIDENCE[k];
    const label = id === "nhefs" ? "Код " + (k === "mi" ? "инфаркта" : "инсульта") : title;
    return `<tr><th scope="row">${label}</th><td>${number(loss[ref],design[id].digits)}</td>
      <td>${number(loss[2],design[id].digits)}</td></tr>`;
  }).join("");
  byId(id).onclick = () => { location.hash = id + "/" + landing[id]; };
}
for (const part of views) {
  byId(part+"Tab").onclick = () => { location.hash = active + "/" + part; };
}
for (const link of document.querySelectorAll("[data-results]")) {
  link.onclick = () => { location.hash = link.dataset.results + "/study"; byId("studyTab").focus(); };
}
byId("print").onclick = () => window.print();
addEventListener("hashchange", navigate);
addEventListener("scroll", compactMode, {passive:true});
addEventListener("resize", compactMode);
navigate();
