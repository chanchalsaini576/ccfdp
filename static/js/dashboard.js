(function () {
  const ledgerBody = document.getElementById("ledger-body");
  if (!ledgerBody) return; // not on the dashboard page

  const liveToggle = document.getElementById("live-toggle");
  const btnLegit = document.getElementById("btn-legit");
  const btnFraud = document.getElementById("btn-fraud");
  const statTotal = document.getElementById("stat-total");
  const statFlagged = document.getElementById("stat-flagged");
  const statConfirmed = document.getElementById("stat-confirmed");
  const statFP = document.getElementById("stat-fp");

  const detailEmpty = document.getElementById("detail-empty");
  const detailBody = document.getElementById("detail-body");
  const detailScore = document.getElementById("detail-score");
  const detailId = document.getElementById("detail-id");
  const detailAmount = document.getElementById("detail-amount");
  const detailMerchant = document.getElementById("detail-merchant");
  const detailVerdict = document.getElementById("detail-verdict");
  const gaugeFill = document.getElementById("gauge-fill");
  const tugContainer = document.getElementById("tug-of-war");
  const btnConfirmFraud = document.getElementById("btn-confirm-fraud");
  const btnMarkFP = document.getElementById("btn-mark-fp");

  let pollTimer = null;
  let selectedRow = null;
  let currentTxn = null;
  const MAX_ROWS = 60;

  function fmtMoney(v) {
    return "Rs. " + Number(v).toLocaleString("en-IN", { maximumFractionDigits: 2 });
  }

  function renderLedgerRow(data) {
    const empty = ledgerBody.querySelector(".ledger-empty");
    if (empty) empty.remove();

    const row = document.createElement("div");
    row.className = "ledger-row " + (data.is_alert ? "alert" : "safe");
    row.dataset.payload = JSON.stringify(data);

    row.innerHTML = `
      <span class="ledger-time mono">${data.timestamp}</span>
      <span class="ledger-main">
        <span class="ledger-id">${data.transaction_id}</span>
        <span class="ledger-sub">${data.merchant_category}${data.is_online ? " · online" : " · in-store"}${data.is_foreign_country ? " · foreign" : ""}</span>
      </span>
      <span class="ledger-amount">${fmtMoney(data.amount)}</span>
      <span class="ledger-badge ${data.is_alert ? "alert" : "safe"}">${data.is_alert ? "Flagged" : "Clear"}</span>
    `;
    row.addEventListener("click", () => selectRow(row, data));

    ledgerBody.prepend(row);
    while (ledgerBody.children.length > MAX_ROWS) {
      ledgerBody.removeChild(ledgerBody.lastChild);
    }
    return row;
  }

  function selectRow(row, data) {
    if (selectedRow) selectedRow.classList.remove("selected");
    row.classList.add("selected");
    selectedRow = row;
    currentTxn = data;
    showDetail(data);
  }

  function showDetail(data) {
    detailEmpty.classList.add("hidden");
    detailBody.classList.remove("hidden");

    detailScore.textContent = data.risk_score + "%";
    detailId.textContent = data.transaction_id;
    detailAmount.textContent = fmtMoney(data.amount);
    detailMerchant.textContent = data.merchant_category;
    detailVerdict.innerHTML = data.is_alert
      ? '<span style="color:var(--accent-risk)">Flagged for review</span>'
      : '<span style="color:var(--accent-safe)">Clear</span>';

    const circumference = 157; // matches path length in the SVG arc
    const offset = circumference * (1 - data.risk_score / 100);
    gaugeFill.style.strokeDashoffset = offset;
    gaugeFill.style.stroke = data.risk_score >= data.threshold ? "var(--accent-risk)" : "var(--accent-safe)";

    tugContainer.innerHTML = "";
    const maxAbs = Math.max(...data.contributions.map(c => Math.abs(c.contribution)), 0.001);
    data.contributions.forEach(c => {
      const pct = Math.min(Math.abs(c.contribution) / maxAbs, 1) * 50; // half-track max
      const isRisk = c.contribution > 0;
      const rowEl = document.createElement("div");
      rowEl.className = "tug-row";
      rowEl.innerHTML = `
        <span class="tug-label">${c.feature}</span>
        <span class="tug-track">
          <span class="tug-center"></span>
          <span class="tug-bar ${isRisk ? "risk" : "safe"}" style="width:${pct}%"></span>
        </span>
        <span class="tug-val">${c.contribution > 0 ? "+" : ""}${c.contribution}</span>
      `;
      tugContainer.appendChild(rowEl);
      const valEl = document.createElement("div");
      valEl.className = "tug-featval";
      valEl.textContent = c.value;
      tugContainer.appendChild(valEl);
    });
  }

  function updateStats(s) {
    statTotal.textContent = s.total;
    statFlagged.textContent = s.flagged;
    statConfirmed.textContent = s.confirmed_fraud;
    statFP.textContent = s.false_positive;
  }

  async function fetchNewTransaction(force) {
    const url = "/api/new_transaction" + (force ? `?force=${force}` : "");
    try {
      const res = await fetch(url);
      const data = await res.json();
      const row = renderLedgerRow(data);
      if (force || !selectedRow) selectRow(row, data);
      refreshStats();
    } catch (e) {
      console.error("Failed to fetch transaction", e);
    }
  }

  async function refreshStats() {
    try {
      const res = await fetch("/api/stats");
      const s = await res.json();
      updateStats(s);
    } catch (e) { /* ignore */ }
  }

  function startPolling() {
    stopPolling();
    pollTimer = setInterval(() => fetchNewTransaction(null), 2200);
  }
  function stopPolling() {
    if (pollTimer) clearInterval(pollTimer);
    pollTimer = null;
  }

  liveToggle.addEventListener("change", () => {
    if (liveToggle.checked) startPolling(); else stopPolling();
  });
  btnLegit.addEventListener("click", () => fetchNewTransaction("legit"));
  btnFraud.addEventListener("click", () => fetchNewTransaction("fraud"));

  btnConfirmFraud.addEventListener("click", () => sendFeedback("confirmed_fraud"));
  btnMarkFP.addEventListener("click", () => sendFeedback("false_positive"));

  async function sendFeedback(verdict) {
    if (!currentTxn) return;
    try {
      const res = await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ verdict, transaction_id: currentTxn.transaction_id }),
      });
      const s = await res.json();
      updateStats(s);
    } catch (e) { /* ignore */ }
  }

  // bootstrap: first couple of transactions immediately, then start polling
  fetchNewTransaction(null);
  setTimeout(() => fetchNewTransaction(null), 500);
  startPolling();
})();
