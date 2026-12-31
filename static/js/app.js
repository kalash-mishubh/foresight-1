// ---------------------------------------------------------
// Foresight — frontend interactivity
// ---------------------------------------------------------

function qs(sel, root) { return (root || document).querySelector(sel); }
function qsa(sel, root) { return Array.from((root || document).querySelectorAll(sel)); }

// ---------- AI Insights (dashboard) ----------
(function setupAiInsights() {
  const runBtn = qs('#ai-run');
  if (!runBtn) return;

  const tickerSel = qs('#ai-ticker');
  const horizonSel = qs('#ai-horizon');
  const customDays = qs('#ai-custom-days');
  const resultsEl = qs('#ai-results');
  let chart = null;

  // Preselect ticker from ?ticker=XYZ in the URL, if present
  const params = new URLSearchParams(window.location.search);
  const presetTicker = params.get('ticker');
  if (presetTicker && tickerSel) {
    const opt = Array.from(tickerSel.options).find(o => o.value === presetTicker);
    if (opt) tickerSel.value = presetTicker;
  }

  async function runPrediction() {
    const ticker = tickerSel.value;
    const horizon = customDays.value ? customDays.value : horizonSel.value;

    resultsEl.innerHTML = '<div class="ai-empty">Crunching numbers…</div>';
    runBtn.disabled = true;

    try {
      const res = await fetch(`/api/predict/${encodeURIComponent(ticker)}?horizon=${encodeURIComponent(horizon)}`);
      const data = await res.json();
      if (data.error) {
        resultsEl.innerHTML = `<div class="ai-empty">${data.error}</div>`;
        return;
      }
      renderResults(data);
      await renderChart(ticker, data);
    } catch (err) {
      resultsEl.innerHTML = '<div class="ai-empty">Something went wrong fetching the prediction. Try again.</div>';
      console.error(err);
    } finally {
      runBtn.disabled = false;
    }
  }

  function renderResults(data) {
    const dirClass = `ai-direction-${data.direction}`;
    const currency = data.ticker.includes('.NS') ? '₹' : '$';
    resultsEl.innerHTML = `
      <div class="ai-result-grid">
        <div class="ai-result-card">
          <div class="ai-result-label">Current price</div>
          <div class="ai-result-value">${currency}${data.current_price.toFixed(2)}</div>
        </div>
        <div class="ai-result-card">
          <div class="ai-result-label">Predicted (${data.horizon_days}d out)</div>
          <div class="ai-result-value">${currency}${data.predicted_price.toFixed(2)}</div>
        </div>
        <div class="ai-result-card">
          <div class="ai-result-label">Expected move</div>
          <div class="ai-result-value ${dirClass}">${data.change_pct > 0 ? '+' : ''}${data.change_pct.toFixed(2)}%</div>
        </div>
        <div class="ai-result-card">
          <div class="ai-result-label">Direction</div>
          <div class="ai-result-value ${dirClass}">${data.direction[0].toUpperCase() + data.direction.slice(1)}</div>
        </div>
        <div class="ai-result-card">
          <div class="ai-result-label">Confidence</div>
          <div class="ai-result-value">${data.confidence.toFixed(0)}%</div>
        </div>
        <div class="ai-result-card">
          <div class="ai-result-label">Recent volatility</div>
          <div class="ai-result-value">${data.volatility.toFixed(2)}%</div>
        </div>
      </div>
    `;
  }

  async function renderChart(ticker, prediction) {
    const histRes = await fetch(`/api/history/${encodeURIComponent(ticker)}?period=6mo`);
    const hist = await histRes.json();
    if (hist.error) return;

    const historyLabels = hist.labels;
    const historyCloses = hist.closes;

    // Build forecast labels continuing from the last historical date
    const lastDate = new Date(historyLabels[historyLabels.length - 1]);
    const forecastLabels = prediction.path.map((_, i) => {
      const d = new Date(lastDate);
      d.setDate(d.getDate() + i);
      return d.toISOString().slice(0, 10);
    });

    const allLabels = historyLabels.concat(forecastLabels.slice(1));
    const historyData = historyCloses.concat(new Array(forecastLabels.length - 1).fill(null));
    const forecastData = new Array(historyCloses.length - 1).fill(null)
      .concat(prediction.path);

    const ctx = qs('#ai-chart').getContext('2d');
    if (chart) chart.destroy();

    chart = new Chart(ctx, {
      type: 'line',
      data: {
        labels: allLabels,
        datasets: [
          {
            label: 'Historical close',
            data: historyData,
            borderColor: '#5c8bff',
            backgroundColor: 'rgba(92,139,255,0.08)',
            pointRadius: 0,
            borderWidth: 2,
            fill: true,
            tension: 0.25,
          },
          {
            label: 'AI forecast',
            data: forecastData,
            borderColor: '#2ce0ff',
            borderDash: [6, 4],
            pointRadius: 0,
            borderWidth: 2,
            fill: false,
            tension: 0.25,
          },
        ],
      },
      
    options: {
        responsive: true,
        interaction: { mode: 'index', intersect: false },
        plugins: {
          legend: { labels: { color: '#8390ac', font: { family: 'Inter' } } },
        },
        scales: {
          x: { ticks: { color: '#ffffff', maxTicksLimit: 8 }, grid: { color: 'rgba(129,162,255,0.06)' } },
          y: { ticks: { color: '#ffffff' }, grid: { color: 'rgba(129,162,255,0.06)' } },
        },
      },
    });
  }

  runBtn.addEventListener('click', runPrediction);
  if (presetTicker) runPrediction();
})();

// ---------- Watchlist toggle ----------
qsa('.watch-toggle').forEach(btn => {
  btn.addEventListener('click', async () => {
    const ticker = btn.dataset.ticker;
    btn.disabled = true;
    try {
      const res = await fetch('/api/watchlist/toggle', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ticker }),
      });
      const data = await res.json();
      if (data.status === 'added') {
        btn.textContent = '★ On watchlist';
        btn.classList.add('is-watching');
      } else if (data.status === 'removed') {
        // On the watchlist page itself, just remove the card from view
        const card = btn.closest('.ticker-card');
        if (card && window.location.pathname === '/watchlist') {
          card.remove();
        } else {
          btn.textContent = '☆ Add to watchlist';
          btn.classList.remove('is-watching');
        }
      }
    } catch (err) {
      console.error(err);
    } finally {
      btn.disabled = false;
    }
  });
});

// ---------- Buy modal ----------
(function setupBuyModal() {
  const backdrop = qs('#buy-modal-backdrop');
  if (!backdrop) return;

  const tickerLabel = qs('#buy-modal-ticker');
  const priceLabel = qs('#buy-modal-price');
  const qtyInput = qs('#buy-quantity');
  const confirmBtn = qs('#buy-confirm');
  const cancelBtn = qs('#buy-cancel');
  let activeTicker = null;

  qsa('.buy-open').forEach(btn => {
    btn.addEventListener('click', () => {
      activeTicker = btn.dataset.ticker;
      const price = parseFloat(btn.dataset.price || '0');
      const currency = activeTicker.includes('.NS') ? '₹' : '$';
      tickerLabel.textContent = activeTicker;
      priceLabel.textContent = `${currency}${price.toFixed(2)}`;
      qtyInput.value = 1;
      backdrop.classList.add('open');
    });
  });

  cancelBtn.addEventListener('click', () => backdrop.classList.remove('open'));
  backdrop.addEventListener('click', (e) => { if (e.target === backdrop) backdrop.classList.remove('open'); });

  confirmBtn.addEventListener('click', async () => {
    const quantity = parseFloat(qtyInput.value || '0');
    if (!activeTicker || quantity <= 0) return;
    confirmBtn.disabled = true;
    try {
      const res = await fetch('/api/portfolio/buy', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ticker: activeTicker, quantity }),
      });
      const data = await res.json();
      if (data.status === 'bought') {
        backdrop.classList.remove('open');
        window.location.href = '/portfolio';
      } else {
        alert(data.error || 'Could not complete purchase.');
      }
    } catch (err) {
      console.error(err);
    } finally {
      confirmBtn.disabled = false;
    }
  });
})();

// ---------- Sell holding ----------
qsa('.sell-btn').forEach(btn => {
  btn.addEventListener('click', async () => {
    if (!confirm('Sell this holding?')) return;
    const id = btn.dataset.id;
    btn.disabled = true;
    try {
      await fetch(`/api/portfolio/sell/${id}`, { method: 'POST' });
      window.location.reload();
    } catch (err) {
      console.error(err);
      btn.disabled = false;
    }
  });
});
