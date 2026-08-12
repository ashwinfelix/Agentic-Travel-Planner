// app.js — terminal-driven front end for the Stravl recommender + itinerary AI

const output = document.getElementById("output");
const form = document.getElementById("input-form");
const input = document.getElementById("cmd-input");

let inputResolver = null;

form.addEventListener("submit", (e) => {
  e.preventDefault();
  if (!inputResolver) return;
  const val = input.value;
  input.value = "";
  printLine(escapeHtml(`traveler@stravl:~$ ${val}`), "echo");
  const resolve = inputResolver;
  inputResolver = null;
  resolve(val);
});

function getInput() {
  input.disabled = false;
  input.focus();
  return new Promise((resolve) => {
    inputResolver = (val) => {
      input.disabled = true;
      resolve(val);
    };
  });
}

function scrollToBottom() {
  output.scrollTop = output.scrollHeight;
}

function printLine(html, cls = "") {
  const div = document.createElement("div");
  div.className = `line ${cls}`;
  div.innerHTML = html;
  output.appendChild(div);
  scrollToBottom();
  return div;
}

function printRaw(text, cls = "") {
  printLine(escapeHtml(text), cls);
}

function escapeHtml(s) {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function withSpinner(label, task) {
  const line = printLine(`${escapeHtml(label)} <span class="spinner">.</span>`, "system");
  const spinnerEl = line.querySelector(".spinner");
  let dots = 1;
  const timer = setInterval(() => {
    dots = (dots % 3) + 1;
    spinnerEl.textContent = ".".repeat(dots);
  }, 400);
  try {
    return await task();
  } finally {
    clearInterval(timer);
    line.remove();
  }
}

function printOptions(options) {
  options.forEach((o, i) => {
    printLine(`  <span class="idx">[${i + 1}]</span>  ${escapeHtml(o)}`, "option-row");
  });
}

async function askSingle(label, options) {
  printRaw(`\n${label}`, "system");
  printOptions(options);
  while (true) {
    const raw = (await getInput()).trim();
    const n = parseInt(raw, 10);
    if (!isNaN(n) && n >= 1 && n <= options.length) return n - 1;
    printRaw(`  Please enter a number between 1 and ${options.length}`, "error");
  }
}

async function askMulti(label, options) {
  printRaw(`\n${label}`, "system");
  printOptions(options);
  printRaw("  (enter one or more numbers, comma-separated, e.g. 1,3)", "system");
  while (true) {
    const raw = (await getInput()).trim();
    const picks = raw
      .split(",")
      .map((p) => p.trim())
      .filter(Boolean);
    const valid = picks.every((p) => {
      const n = parseInt(p, 10);
      return !isNaN(n) && n >= 1 && n <= options.length;
    });
    if (picks.length && valid) {
      return [...new Set(picks.map((p) => parseInt(p, 10) - 1))];
    }
    printRaw(`  Enter one or more numbers between 1 and ${options.length}`, "error");
  }
}

async function askNumber(label, min, max) {
  printRaw(`\n${label}`, "system");
  while (true) {
    const raw = (await getInput()).trim();
    const n = parseInt(raw, 10);
    if (!isNaN(n) && n >= min && n <= max) return n;
    printRaw(`  Please enter a whole number between ${min} and ${max}`, "error");
  }
}

// ── minimal markdown -> HTML renderer ─────────────────────────────────
function renderMarkdown(md) {
  const inline = (text) => {
    let t = escapeHtml(text);
    t = t.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    t = t.replace(/(?<!\*)\*(?!\*)([^*]+)\*(?!\*)/g, "<em>$1</em>");
    return t;
  };

  const lines = md.split("\n");
  let html = "";
  let inUl = false;
  let inOl = false;
  const closeLists = () => {
    if (inUl) { html += "</ul>"; inUl = false; }
    if (inOl) { html += "</ol>"; inOl = false; }
  };
  const isTableRow = (l) => /^\|.*\|$/.test(l);
  const isTableSep = (l) => /^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$/.test(l);
  const splitRow = (l) => l.replace(/^\||\|$/g, "").split("|").map((c) => c.trim());

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (line === "") { closeLists(); continue; }

    let m;
    if ((m = line.match(/^###\s+(.*)/))) { closeLists(); html += `<h3>${inline(m[1])}</h3>`; continue; }
    if ((m = line.match(/^##\s+(.*)/)))  { closeLists(); html += `<h2>${inline(m[1])}</h2>`; continue; }
    if ((m = line.match(/^#\s+(.*)/)))   { closeLists(); html += `<h1>${inline(m[1])}</h1>`; continue; }

    if (isTableRow(line) && i + 1 < lines.length && isTableSep(lines[i + 1].trim())) {
      closeLists();
      const header = splitRow(line);
      let j = i + 2;
      const rows = [];
      while (j < lines.length && isTableRow(lines[j].trim())) {
        rows.push(splitRow(lines[j].trim()));
        j++;
      }
      html += "<table><thead><tr>" +
        header.map((c) => `<th>${inline(c)}</th>`).join("") +
        "</tr></thead><tbody>" +
        rows.map((r) => `<tr>${r.map((c) => `<td>${inline(c)}</td>`).join("")}</tr>`).join("") +
        "</tbody></table>";
      i = j - 1;
      continue;
    }

    if ((m = line.match(/^[-*]\s+(.*)/))) {
      if (inOl) { html += "</ol>"; inOl = false; }
      if (!inUl) { html += "<ul>"; inUl = true; }
      html += `<li>${inline(m[1])}</li>`;
      continue;
    }
    if ((m = line.match(/^\d+\.\s+(.*)/))) {
      if (inUl) { html += "</ul>"; inUl = false; }
      if (!inOl) { html += "<ol>"; inOl = true; }
      html += `<li>${inline(m[1])}</li>`;
      continue;
    }
    closeLists();
    html += `<p>${inline(line)}</p>`;
  }
  closeLists();
  return html;
}

function renderItinerary(plan) {
  const card = document.createElement("div");
  card.className = "itinerary-card";
  card.innerHTML = `
    <div class="ticket-header">🎫 BOARDING PASS — YOUR AI ITINERARY</div>
    <div class="ticket-stats">
      <div class="stat"><span class="label">DESTINATION</span><span class="value">🌍 ${escapeHtml(plan.destination)}</span></div>
      <div class="stat"><span class="label">DATES</span><span class="value">🗓️ ${escapeHtml(plan.travel_dates)}</span></div>
      <div class="stat"><span class="label">BUDGET</span><span class="value">💵 $${plan.budget}</span></div>
    </div>
    <div class="itinerary-body">${renderMarkdown(plan.itinerary_markdown)}</div>
  `;
  output.appendChild(card);
  scrollToBottom();
}

// ── main flow ──────────────────────────────────────────────────────────
async function boot() {
  printRaw("┌──────────────────────────────────────────────────┐", "banner");
  printRaw("│   ✈️   S T R A V L   T R A V E L   A I   🧳       │", "banner");
  printRaw("└──────────────────────────────────────────────────┘", "banner");
  printRaw("Booting travel recommender engine...", "system");

  const options = await withSpinner("Loading model", () =>
    fetch("/api/options").then((r) => r.json())
  );

  printRaw("Engine ready. Let's plan your trip.\n", "system");
  await runSession(options);
}

async function runSession(options) {
  const age_idxs = await askMulti("WHAT AGE RANGES ARE IN YOUR TRAVEL GROUP?", options.age_options);
  const budget_idx = await askSingle("TRIP BUDGET (per person, per night)", options.budget_options);
  const season_idx = await askSingle("WHAT SEASON ARE YOU PLANNING TO TRAVEL?", options.season_options);
  const exp_idxs = await askMulti("WHAT ARE YOU LOOKING TO EXPERIENCE?", options.experience_options);
  const scenery_idxs = await askMulti("WHAT SCENERY ARE YOU SEEKING?", options.scenery_options);
  const activity_idx = await askSingle("ACTIVITY LEVEL", options.activity_options);
  const safety_idx = await askSingle("SAFETY CONSCIOUSNESS", options.safety_options);
  const popularity_idx = await askSingle("DESTINATION POPULARITY PREFERENCE", options.popularity_options);

  const region_choice = await askSingle("WHERE DO YOU WANT TO GO?", ["Anywhere", "Specific Region(s)"]);
  let region_mode_idx = 0;
  let region_codes = [];
  if (region_choice === 1) {
    region_mode_idx = 1;
    const labels = options.regions.map((r) => r.label);
    const picks = await askMulti("WHICH REGIONS?", labels);
    region_codes = picks.map((i) => options.regions[i].code);
  }

  const duration = await askNumber("TRIP DURATION (nights) — e.g. 7", 1, 365);

  const { ranked } = await withSpinner("🔍 Finding best destinations from swipe history", () =>
    fetch("/api/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        age_idxs, budget_idx, season_idx, exp_idxs, scenery_idxs,
        activity_idx, safety_idx, popularity_idx, region_mode_idx,
        region_codes, duration,
      }),
    }).then((r) => r.json())
  );

  printRaw("\n🌍 TOP DESTINATIONS FOR YOU", "banner");
  const destLabels = ranked.map(
    (d) => `${d.city_country}  —  👍 ${(d.yes_rate * 100).toFixed(0)}% approval, match ${(d.model_confidence * 100).toFixed(0)}%`
  );
  const chosenIdx = await askSingle("Select a destination", destLabels);
  const chosen = ranked[chosenIdx];

  const plan = await withSpinner("✈️  Generating your AI itinerary (agents at work)", () =>
    fetch("/api/plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        city_country: chosen.city_country,
        season_idx, budget_idx, duration,
        n_travelers: age_idxs.length,
      }),
    }).then((r) => r.json())
  );

  renderItinerary(plan);

  const again = await askSingle("Plan another trip?", ["Yes", "No"]);
  if (again === 0) {
    printRaw("\n──────────────────────────────────────────────────\n", "system");
    await runSession(options);
  } else {
    printRaw("\n🌟 Happy travels! Refresh the page to start over.\n", "banner");
  }
}

boot();
