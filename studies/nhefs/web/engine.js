"use strict";
// The same units and input limits as src/predict.py. No network or storage.
const limits = {
  age:[25,74], male:[0,1], systolic:[84,240], diastolic:[48,140],
  height:[140,210], weight:[40,160], pulse:[44,140], cholesterol:[3,12], albumin:[27,57], hemoglobin:[60,200]
};
const titles = {
  age:"Возраст", male:"Пол", systolic:"Верхнее АД", diastolic:"Нижнее АД",
  height:"Рост", weight:"Вес", pulse:"Пульс", cholesterol:"Общий холестерин", albumin:"Альбумин", hemoglobin:"Гемоглобин"
};
const featureNames = {
  AGE:"Возраст", SEX:"Пол", SYSBP:"Верхнее АД", DIABP:"Нижнее АД",
  BMI:"ИМТ", HEARTRTE:"Пульс", TOTCHOL:"Холестерин", ALBUMIN:"Альбумин", HGB:"Гемоглобин"
};
function convert(profile) {
  if (Object.keys(profile).length !== Object.keys(limits).length)
    throw Error("Проверьте поля профиля");
  for (const [k,[lo,hi]] of Object.entries(limits)) {
    const v = profile[k];
    const whole = !["weight","height","cholesterol"].includes(k);
    if (!Number.isFinite(v) || v < lo || v > hi || (whole && !Number.isInteger(v)))
      throw Error(`${titles[k]} — ${whole ? "целое число" : "число"} от ${lo} до ${hi}`);
  }
  if (profile.systolic <= profile.diastolic) throw Error("Верхнее давление должно превышать нижнее");
  const bmi = profile.weight / ((profile.height / 100) ** 2);
  if (bmi < 15 || bmi > 50) throw Error("ИМТ вне диапазона демо (15–50). Проверьте рост и вес.");
  return {
    AGE: profile.age, SEX: profile.male, SYSBP: profile.systolic, DIABP: profile.diastolic,
    BMI: bmi, HEARTRTE: profile.pulse, TOTCHOL: profile.cholesterol * 38.67,
    ALBUMIN: profile.albumin, HGB: profile.hemoglobin
  };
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
