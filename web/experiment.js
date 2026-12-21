"use strict";

// Only aggregate, precomputed results. Profile inputs never enter the experiment.
function renderExperiment(data) {
  const keys = Object.keys(names);
  const count = n => n.toLocaleString("ru-RU");
  const pair = (key,c) => data.pairs.find(p=>p.endpoint===key && p.C===c);
  const primary = keys.map(k=>pair(k,data.primary_C));
  const span = 0.00045;
  const pos = n => 50 + 50*n/span;
  byId("primaryPairs").innerHTML = primary.map(row=>{
    const key = row.endpoint;
    const [lo,hi] = data.outcomes[key].delta_interval;
    return `<div class="labPair ${key}">
      <div class="labKey"><h3>${names[key]}</h3><b>${signed(row.delta,6)}</b></div>
      <div class="labCI">
        <div class="ciTrack" aria-hidden="true">
          <i style="left:${pos(lo)}%;width:${pos(hi)-pos(lo)}%"></i>
          <b style="left:${pos(row.delta)}%"></b>
        </div>
        <div class="ciRange">95% ДИ &nbsp; ${signed(lo,6)} … ${signed(hi,6)}</div>
      </div>
      <div class="labValues"><span>Без глюкозы <b>${number(row.without,6)}</b></span>
        <span>С глюкозой <b>${number(row.with_glucose,6)}</b></span></div>
    </div>`;
  }).join("");
  const phases = [["Ранняя фаза","2009–2010",data.early],["Тест","2011–2012",data.late]];
  byId("phaseDots").innerHTML = phases.map(([label,years,phase])=>`
    <div class="phase"><h3>${label} · ${years}<span>n = ${count(phase.n)}</span></h3>
      ${keys.map(k=>`<div class="dotRow ${k}">
        <span>${names[k]}</span><b>${phase.events[k]}</b>
        <div aria-hidden="true">${"<i></i>".repeat(phase.events[k])}</div>
      </div>`).join("")}
    </div>`).join("");
  byId("availability").innerHTML = phases.map(([label,,phase])=>{
    const missing = (1-phase.fasting/phase.n)*100;
    return `<div><div class="missingText"><b>${label}</b>
      <span>${count(phase.fasting)} из ${count(phase.n)} натощак</span></div>
      <div class="missingTrack" aria-hidden="true"><i style="width:${100-missing}%"></i></div>
      <div class="finePrint">Пропуски · ${number(missing,1)}% (${phase.n-phase.fasting}), из них случайных измерений ${phase.random}</div>
      </div>`;
  }).join("");

  function subset() {
    const key = byId("subset").value;
    const a = data.outcomes.mi.sensitivity[key];
    const later = ["both_labs","all_features","complete365"].includes(key);
    byId("subsetResult").innerHTML = `<p>${count(a.n)} участников, исходы до дня ${key==="day330" ? 330 : 365}. Те же прогнозы при C = 0,01.${later?" Проверка после просмотра теста.":""}</p>
      <table class="numbers" aria-label="Подгруппа тестовой выборки">
      <thead><tr><th>Исход</th><th>События</th><th>Δ log loss</th></tr></thead>
      <tbody>${keys.map(k=>{
        const row = data.outcomes[k].sensitivity[key];
        return `<tr><th scope="row">${names[k]}</th><td>${row.events}</td><td>${signed(row.with_glucose-row.without,6)}</td></tr>`;
      }).join("")}</tbody></table>`;
  }
  byId("subset").onchange = subset;
  subset();
  const coverage = phase => number(100*phase.fasting/phase.n,1)+"%";
  const centres = ["Берн","Женева","Лозанна","Цюрих"];
  byId("siteResults").innerHTML = `
    <div><h3>Доступность анализа</h3>
    <p>Доля участников с измеренной глюкозой натощак до заполнения пропусков.</p>
    <table class="numbers" aria-label="Доступность анализа по больницам">
    <thead><tr><th>Больница</th><th>Ранняя фаза</th><th>Тест</th></tr></thead>
    <tbody>${data.sites.map(s=>`<tr><th scope="row">${centres[s.site-1]}</th><td>${coverage(s.early)}</td><td>${coverage(s.late)}</td></tr>`).join("")}</tbody></table>
    </div><div><h3>Проверка без одной больницы</h3>
    <label class="groupChoice" for="omitSite">Исключить из оценки на тесте</label>
    <select id="omitSite">${data.sites.map(s=>`<option value="${s.site}">${centres[s.site-1]}</option>`).join("")}</select>
    <div id="siteDelta" aria-live="polite"></div>
    <p>Анализ после просмотра теста. Модели обучены на всей ранней фазе. Меняется только состав теста. Сравнение не оценивает качество помощи.</p></div>`;
  function showSite() {
    const site = data.sites.find(s=>s.site===Number(byId("omitSite").value));
    byId("siteDelta").innerHTML = `<p>Осталось участников — ${count(data.late.n-site.late.n)}. Δ log loss при добавлении глюкозы, C = 0,01.</p>
      ${keys.map(k=>`<div class="pairLine">${names[k]} <b>${signed(site.omitted[k],7)}</b></div>`).join("")}`;
  }
  byId("omitSite").onchange = showSite;
  showSite();
  const levels = [...new Set(data.pairs.map(row=>row.C))];
  byId("pairsByC").innerHTML = levels.map(c=>`<tr class="${c===data.primary_C?"mainContrast":""}">
    <th scope="row">${String(c).replace(".",",")}${c===data.primary_C?" <small>основное</small>":""}</th>
    ${keys.map(k=>`<td>${signed(pair(k,c).delta,6)}</td>`).join("")}</tr>`).join("");

  function audit(k) {
    const o = data.outcomes[k], m = o.models[o.selected];
    byId("auditStroke").setAttribute("aria-pressed",k==="stroke");
    byId("auditMi").setAttribute("aria-pressed",k==="mi");
    const display = {Prior:"Константа",AgeSex:"Возраст и пол",Forest:"Случайный лес",
      [o.selected]:"Полная регрессия"};
    const aucs = [["Средняя на валидации",m.cv_auc],["На тесте",m.test_auc]];
    const [low,high] = o.auc_interval;
    byId("auditResult").innerHTML = `<div>
      <h3>ROC-AUC · ${names[k].toLowerCase()}</h3>
      ${aucs.map(([text,auc])=>`<div class="aucRow"><span>${text}</span>
        <div class="aucTrack" aria-hidden="true"><i style="width:${100*auc}%"></i></div>
        <b>${number(auc,3)}</b></div>`).join("")}
      <p class="finePrint">Шкала от 0 до 1. Черта отмечает 0,5 — случайное ранжирование. На тесте 95% ДИ от ${number(low,3)} до ${number(high,3)}.</p>
      <p>Если по очереди убирать один из ${data.late.events[k]} случаев, ROC-AUC меняется от <b>${number(o.auc_minus_one[0],3)}</b> до <b>${number(o.auc_minus_one[1],3)}</b>. Это диапазон при удалении одной записи. Проверку провели после просмотра теста.</p>
    </div><div>
      <h3>Log loss · меньше лучше</h3>
      <table class="numbers"><thead><tr><th>Модель</th><th>Валидация</th><th>Тест</th></tr></thead>
      <tbody>${Object.entries(o.models).map(([id,row])=>`<tr class="${id===o.selected?"mainContrast":""}">
        <th scope="row">${display[id]}</th><td>${number(row.cv_loss,5)}</td><td>${number(row.test_loss,5)}</td></tr>`).join("")}
      </tbody></table>
      <p>Лидер валидации среди девяти вариантов — ${display[o.cv_winner].toLowerCase()}. Для разбора выбрана полная регрессия с C = ${o.selected.split("-")[1].replace(".",",")}.
      ${k==="stroke"?"На тесте её ошибка выше, чем у константы.":"На тесте выигрыш над константой мал. По возрасту и полу ошибка немного ниже."}</p>
    </div>`;
  }
  byId("auditMi").onclick = ()=>audit("mi");
  byId("auditStroke").onclick = ()=>audit("stroke");
  audit("stroke");
}


// Keep the exploratory contrasts independent of all profile and selection controls.
function renderExtra(study, data) {
  function nhefs(row,k) {
    const labels = ["Возраст и пол","+ давление, ИМТ и пульс","+ холестерин","+ альбумин и гемоглобин"];
    const values = row.deltas.slice().sort((a,b)=>a-b);
    const change = row.steps[3].loss - row.steps[1].loss;
    const format = x => signed(x,6);
    return `<p>Госпитализация с кодом ${k==="mi"?"инфаркта":"инсульта"}. Для сравнения анализов и повторов C = 0,1. Чем ниже log loss, тем лучше.</p>
    <div class="extraGrid">
      <div>
        <h3>Четыре набора признаков · тест</h3>
        <p>Число справа — log loss. Длина полосы — снижение ошибки относительно возраста и пола по шкале от 0 до 0,0045.</p>
        <div class="stepPlot">${row.steps.map((item,i)=>`
          <div class="stepName"><span>${labels[i]}</span><b>${number(item.loss,6)}</b></div>
          <div class="stepTrack" aria-hidden="true"><i style="width:${100*(row.steps[0].loss-item.loss)/0.0045}%"></i></div>`).join("")}</div>
        <p>${k==="mi"?`Три анализа снизили log loss на <b>${number(100*row.relative_reduction)}%</b> относительно осмотра. Основную часть снижения дал холестерин. Процент относится к ошибке модели.`:"Основное снижение ошибки дал осмотр. После добавления анализов она почти не изменилась."}</p>
      </div>
      <div>
        <h3>Что меняется при смене разбиения?</h3>
        <p>Три анализа против осмотра. Каждая точка — один повтор пятикратной проверки на 8 511 участниках.</p>
        <div class="dotScale" aria-hidden="true"><span>−0,002</span><span>−0,001</span><span>0</span></div>
        <div class="repeatPlot" aria-hidden="true">${values.map((v,i)=>`<i style="left:${(v+.002)*50000}%;top:${6+(i%5)*10}px"></i>`).join("")}</div>
        <div class="extraLine">${row.improved} из ${values.length} повторов с меньшей ошибкой</div>
        <div class="pairLine">Медиана Δ log loss <b>${format(row.median)}</b></div>
        <div class="pairLine">Δ на тесте, 2 838 человек <b>${format(change)}</b></div>
        <p>${k==="mi"?"На тесте выигрыш сохранился.":"На тесте выигрыш не подтвердился."} Повторы используют одних и тех же людей. Диапазон от ${format(values[0])} до ${format(values.at(-1))} отражает смену разбиения.</p>
      </div>
    </div>
    ${k==="stroke"?`<div class="labelCheck">
      <h3>Что изменится без кода 436?</h3>
      <p>Дополнительная проверка модели из демо, C = 1. При том же пороге выделены те же ${row.definitions[0].selected} человека. Меняется только определение события.</p>
      <table class="numbers"><thead><tr><th>Метка</th><th>ROC-AUC</th><th>Найдено</th><th>Precision</th></tr></thead>
      <tbody>${row.definitions.map((v,i)=>`<tr><th scope="row">${i?"Без 436":"С учётом 436"}</th><td>${number(v.auc,5)}</td><td>${v.tp} из ${v.events}</td><td>${pct(v.ppv)}</td></tr>`).join("")}</tbody></table>
      <p>ROC-AUC оценивает порядок прогнозов в парах. Precision показывает долю людей с подходящей записью среди всех выделенных. При более узкой метке эта доля уменьшилась более чем вдвое.</p>
    </div>`:""}`;
  }
  function elips(row,k) {
    const labels = ["С холестерином","+ есть ли анализ натощак","+ значение глюкозы"];
    const offset = v => 50+50*v/.00115;
    return `<p>${names[k]}. К базовым признакам добавляли сначала отметку о наличии глюкозы натощак, затем само значение. Та же поздняя фаза, 1 254 человека, C = 0,01.</p>
      <div class="extraGrid">
        <div><h3>Что знала модель</h3>
          <table class="numbers"><thead><tr><th>Набор</th><th>Log loss</th><th>ROC-AUC</th></tr></thead>
          <tbody>${Object.entries(row.models).map(([m,o],i)=>`<tr><th scope="row">${m} · ${labels[i]}</th><td>${number(o.logloss,6)}</td><td>${number(o.auc,3)}</td></tr>`).join("")}</tbody></table>
          <p>Отметку о наличии анализа определили до заполнения пропусков. В основном эксперименте этой отметки нет, поэтому модель C здесь другая.</p>
          <p>Без подходящего измерения в ранней фазе зарегистрировано событий — ${row.groups[0].events} из ${row.groups[0].n}, в поздней — ${row.groups[2].events} из ${row.groups[2].n}.</p>
        </div>
        <div><h3>Изменение log loss и 95% интервалы</h3>
          <div class="dotScale" aria-hidden="true"><span>← Лучше</span><span>0</span><span>Хуже →</span></div>
          ${Object.entries(row.contrasts).map(([key,[v,lo,hi]])=>`<div class="abcRow">
          <div class="ciTrack" aria-hidden="true"><i style="left:${offset(lo)}%;width:${offset(hi)-offset(lo)}%"></i><b style="left:${offset(v)}%"></b></div>
          <div><b>${key.replace("-"," − ")} &nbsp; ${signed(v,6)}</b><span>${signed(lo,6)} … ${signed(hi,6)}</span></div></div>`).join("")}
          <p>Все три интервала включают ноль. Убедительного выигрыша от отметки или от самого значения не видно.</p>
        </div>
      </div>`;
  }
  const plot = study==="nhefs" ? nhefs : elips;
  function refresh(k) {
    byId("extraMi").setAttribute("aria-pressed",k==="mi");
    byId("extraStroke").setAttribute("aria-pressed",k==="stroke");
    byId("extraResult").className = k;
    byId("extraResult").innerHTML = plot(data[k],k);
  }
  byId("extraMi").onclick = ()=>refresh("mi");
  byId("extraStroke").onclick = ()=>refresh("stroke");
  refresh("mi");
}
