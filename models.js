// FurEver Fund — moteur de prédiction dans le navigateur (aucun serveur).
// Évalue des modèles XGBoost exportés en JSON et le coach photo (ONNX + coefficients).
const FF = {};
FF.baseScore = (s) => parseFloat(String(s).replace(/[\[\]]/g, ''));
FF.loadXgb = (m) => {
  const L = m.learner;
  return { trees: L.gradient_booster.model.trees, base: FF.baseScore(L.learner_model_param.base_score),
           objective: L.objective.name };
};
FF.margin = (model, x) => {
  let s = 0;
  for (const t of model.trees) {
    let n = 0;
    while (t.left_children[n] !== -1) {
      const v = x[t.split_indices[n]];
      if (v === null || v === undefined || Number.isNaN(v)) n = t.default_left[n] ? t.left_children[n] : t.right_children[n];
      else n = v < t.split_conditions[n] ? t.left_children[n] : t.right_children[n];
    }
    s += t.split_conditions[n];
  }
  return s;
};
FF.predict = (model, x) => {
  const m = FF.margin(model, x);
  if (model.objective === 'binary:logistic') {
    const b = Math.log(model.base / (1 - model.base));
    return 1 / (1 + Math.exp(-(m + b)));
  }
  if (model.objective === 'survival:aft') return Math.exp(m + Math.log(model.base));
  return m + model.base;
};
if (typeof module !== 'undefined') module.exports = FF;
