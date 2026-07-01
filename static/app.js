(function () {
  const sliderTime = document.getElementById('slider-time');
  const sliderElo  = document.getElementById('slider-elo');
  const sliderMove = document.getElementById('slider-move');

  const labelTime  = document.getElementById('label-time');
  const labelElo   = document.getElementById('label-elo');
  const labelMove  = document.getElementById('label-move');

  const probDisplay    = document.getElementById('prob-display');
  const riskBadge      = document.getElementById('risk-badge');
  const interpretation = document.getElementById('interpretation');
  const probBar        = document.getElementById('prob-bar');

  function updateSliderLabels() {
    labelTime.querySelector('span').textContent = sliderTime.value;
    labelElo.querySelector('span').textContent  = sliderElo.value;
    labelMove.querySelector('span').textContent = sliderMove.value;
  }

  function fetchPredict() {
    const t = sliderTime.value;
    const e = sliderElo.value;
    const m = sliderMove.value;
    fetch(`/predict?time_remaining=${t}&elo=${e}&move_number=${m}`)
      .then(r => r.json())
      .then(data => {
        probDisplay.textContent    = data.percent;
        probDisplay.style.color    = data.risk_color;
        interpretation.textContent = data.interpretation;

        const label = data.risk_level.toUpperCase() + ' RISK';
        riskBadge.textContent         = label;
        riskBadge.style.background    = data.risk_color + '22';
        riskBadge.style.color         = data.risk_color;
        riskBadge.style.border        = `1px solid ${data.risk_color}`;

        probBar.style.width      = (data.probability * 100) + '%';
        probBar.style.background = data.risk_color;
      })
      .catch(() => {
        probDisplay.textContent = '—';
      });
  }

  function fetchStats() {
    fetch('/stats')
      .then(r => r.json())
      .then(data => {
        const bar = document.getElementById('stat-bar');
        bar.innerHTML =
          `<strong>${data.games_analyzed.toLocaleString()}</strong> games analyzed · ` +
          `<strong>${data.total_moves.toLocaleString()}</strong> moves · ` +
          `<strong>${(data.blunder_rate * 100).toFixed(1)}%</strong> average blunder rate`;
      })
      .catch(() => {});
  }

  sliderTime.addEventListener('input', () => { updateSliderLabels(); fetchPredict(); });
  sliderElo.addEventListener('input',  () => { updateSliderLabels(); fetchPredict(); });
  sliderMove.addEventListener('input', () => { updateSliderLabels(); fetchPredict(); });

  // Initial load
  updateSliderLabels();
  fetchStats();
  fetchPredict();
})();
