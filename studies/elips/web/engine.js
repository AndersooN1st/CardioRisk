"use strict";
const limits = {
  age:[27,95], male:[0,1], systolic:[80,210], diabetes:[0,1],
  prior_mi:[0,1], prior_stroke:[0,1], cholesterol:[2,10], glucose:[3,25]
};
const titles = {
  age:"Возраст", male:"Пол", systolic:"Верхнее АД", diabetes:"Диабет",
  prior_mi:"Инфаркт ранее", prior_stroke:"Инсульт ранее",
  cholesterol:"Общий холестерин", glucose:"Глюкоза натощак"
};
const featureNames = {...titles, cholesterol:"Холестерин",glucose:"Глюкоза"};
function convert(profile) {
  if (Object.keys(profile).length !== Object.keys(limits).length)
    throw Error("Проверьте поля профиля");
  for (const [k,[lo,hi]] of Object.entries(limits)) {
    const v = profile[k];
    const whole = !["glucose","cholesterol"].includes(k);
    if (!Number.isFinite(v) || v < lo || v > hi || (whole && !Number.isInteger(v)))
      throw Error(`${titles[k]} — ${whole ? "целое число" : "число"} от ${lo} до ${hi}`);
  }
  return {...profile};
}

function evaluate(raw) {
  const output = {};
  for (const [key, model] of Object.entries(CARDIO.targets)) {
    let logit = model.base;
    const phi = {};
    CARDIO.features.forEach((name, i) => {
      const value = raw[name] === null ? model.medians[i] : raw[name];
      if (!Number.isFinite(value)) throw Error("Проверьте числовые поля");
      phi[name] = (value - model.center[i]) * model.coef[i];
      logit += phi[name];
    });
    output[key] = {probability: 1 / (1 + Math.exp(-logit)), log_odds_shap: phi};
  }
  return output;
}
