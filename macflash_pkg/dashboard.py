"""Zero-build-dependency embedded Web Dashboard HTML/CSS/JS for MacFlash Daemon."""

from __future__ import annotations


def render_dashboard_html(port: int) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>MacFlash — Apple Silicon MoE Console</title>
<style>
  :root {{
    --bg: #0b0d12; --card: #131720; --border: #232a3a;
    --text: #e8edf7; --muted: #8b96ad; --accent: #56a8ff;
    --ok: #38d39f; --warn: #f5b942; --bad: #ff6b6b;
    --mono: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif; background: var(--bg); color: var(--text); }}
  .wrap {{ max-width: 1120px; margin: 0 auto; padding: 28px 20px 60px; }}
  header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 24px; gap: 16px; flex-wrap: wrap; }}
  h1 {{ font-size: 22px; margin: 0; letter-spacing: -0.02em; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-top: 4px; }}
  .pill {{ padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; border: 1px solid var(--border); background: var(--card); }}
  .pill.ok {{ color: var(--ok); border-color: rgba(56,211,159,.35); }}
  .pill.warn {{ color: var(--warn); border-color: rgba(245,185,66,.35); }}
  .pill.bad {{ color: var(--bad); border-color: rgba(255,107,107,.35); }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 22px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px 18px; }}
  .kpi-label {{ font-size: 12px; color: var(--muted); margin-bottom: 8px; }}
  .kpi-val {{ font-size: 22px; font-weight: 700; font-variant-numeric: tabular-nums; }}
  .kpi-sub {{ font-size: 12px; color: var(--muted); margin-top: 4px; }}
  section h2 {{ font-size: 15px; margin: 22px 0 10px; color: #cfd7e8; display: flex; justify-content: space-between; align-items: center; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 11px 10px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 500; font-size: 12px; }}
  button {{ background: #1d2536; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 6px 11px; font-size: 12px; cursor: pointer; }}
  button:hover {{ border-color: var(--accent); }}
  button.primary {{ background: rgba(86,168,255,.16); border-color: rgba(86,168,255,.5); color: #9ecbff; }}
  .mono {{ font-family: var(--mono); font-size: 12px; }}
  .tag {{ display: inline-block; padding: 2px 7px; border-radius: 6px; font-size: 11px; background: #1b2231; color: var(--muted); margin-right: 4px; }}
  .tag.loaded {{ background: rgba(56,211,159,.15); color: var(--ok); }}
  .tag.pin {{ background: rgba(86,168,255,.15); color: #8bc4ff; }}
  .snippets {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px; }}
  pre {{ background: #0d1017; border: 1px solid var(--border); border-radius: 10px; padding: 12px; overflow-x: auto; font-family: var(--mono); font-size: 11.5px; color: #c7d5f0; margin: 8px 0 0; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>MacFlash Console</h1>
      <div class="sub" id="hw-line">Loading Apple Silicon telemetry…</div>
    </div>
    <div style="display:flex;gap:8px;align-items:center;">
      <span class="pill ok" id="pressure-pill">Pressure: Normal</span>
      <button onclick="rescan()">Rescan Models</button>
    </div>
  </header>

  <div class="grid">
    <div class="card">
      <div class="kpi-label">Active Workers Footprint</div>
      <div class="kpi-val" id="kpi-phys">0.00 GiB</div>
      <div class="kpi-sub" id="kpi-ram-sub">—</div>
    </div>
    <div class="card">
      <div class="kpi-label">System Swap Delta</div>
      <div class="kpi-val" id="kpi-dswap">+0.0 MiB</div>
      <div class="kpi-sub" id="kpi-swap-sub">—</div>
    </div>
    <div class="card">
      <div class="kpi-label">MoE Cache Hit Rate</div>
      <div class="kpi-val" id="kpi-moe-hit">—</div>
      <div class="kpi-sub" id="kpi-la-sub">Look-ahead: —</div>
    </div>
    <div class="card">
      <div class="kpi-label">SSD Prefix Cache</div>
      <div class="kpi-val" id="kpi-ssd">0 entries</div>
      <div class="kpi-sub" id="kpi-ssd-sub">0 restores / 0 spills</div>
    </div>
  </div>

  <section>
    <h2><span>Models &amp; Runtime Plans</span><span class="sub" id="model-count">0 discovered</span></h2>
    <div class="card" style="padding:4px 12px;overflow-x:auto;">
      <table>
        <thead>
          <tr><th>Model</th><th>Role / Arch</th><th>Disk</th><th>Mode / Context</th><th>Status</th><th>Footprint</th><th>Actions</th></tr>
        </thead>
        <tbody id="models-body"><tr><td colspan="7" class="sub">Scanning…</td></tr></tbody>
      </table>
    </div>
  </section>

  <section>
    <h2><span>Quick Client Connect</span></h2>
    <div class="snippets">
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <strong>Claude Code / Anthropic SDK</strong>
          <button onclick="copyText('snip-anth')">Copy</button>
        </div>
        <pre id="snip-anth">export ANTHROPIC_BASE_URL=http://127.0.0.1:{port}
export ANTHROPIC_API_KEY=macflash
# Endpoint: POST /v1/messages</pre>
      </div>
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <strong>OpenAI SDK / Cursor / OpenCode</strong>
          <button onclick="copyText('snip-oai')">Copy</button>
        </div>
        <pre id="snip-oai">export OPENAI_BASE_URL=http://127.0.0.1:{port}/v1
export OPENAI_API_KEY=macflash
# Endpoints: /v1/chat/completions, /v1/embeddings, /v1/rerank</pre>
      </div>
    </div>
  </section>
</div>
<script>
function escHtml(v) {{
  return String(v ?? '').replace(/[&<>"']/g, ch => ({{
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }}[ch]));
}}
async function fetchStatus() {{
  const r = await fetch('/api/status');
  const d = await r.json();
  document.getElementById('hw-line').textContent =
    `${{d.hardware.chip}} · macOS ${{d.hardware.macos_version}} · ${{d.hardware.ram_gib.toFixed(1)}} GiB RAM (${{(d.hardware.available_ram_gib||0).toFixed(1)}} GiB avail / ${{(d.hardware.os_reserve_gib||0).toFixed(1)}} GiB OS floor) · Metal Rec ${{(d.hardware.metal_rec_mib/1024).toFixed(2)}} GiB`;
  const pp = document.getElementById('pressure-pill');
  const lv = d.hardware.vm_pressure_level;
  pp.textContent = lv >= 4 ? 'Pressure: Critical' : (lv >= 2 ? 'Pressure: Warn' : 'Pressure: Normal');
  pp.className = 'pill ' + (lv >= 4 ? 'bad' : (lv >= 2 ? 'warn' : 'ok'));

  const totalPhys = d.workers.reduce((a,w) => a + (w.phys_footprint_gib || 0), 0);
  document.getElementById('kpi-phys').textContent = `${{totalPhys.toFixed(2)}} GiB`;
  document.getElementById('kpi-ram-sub').textContent = `${{d.workers.length}} active worker(s)`;
  const ds = d.swap_delta_mib || 0;
  document.getElementById('kpi-dswap').textContent = `${{ds >= 0 ? '+' : ''}}${{ds.toFixed(1)}} MiB`;
  document.getElementById('kpi-swap-sub').textContent = `Current swap: ${{d.hardware.swap_used_mib.toFixed(0)}} MiB`;

  let h = 0, m = 0, laH = 0, laL = 0, ssdEnt = 0, ssdRest = 0, ssdSpill = 0;
  for (const w of d.workers) {{
    const tm = w.metrics || {{}};
    h += tm.macflash_moe_hits_small_total || 0;
    m += tm.macflash_moe_misses_small_total || 0;
    laH += tm.macflash_lookahead_hits_total || 0;
    laL += tm.macflash_lookahead_launched_total || 0;
    ssdEnt += tm.macflash_prompt_cache_ssd_entries || 0;
    ssdRest += tm.macflash_prompt_cache_ssd_restores_total || 0;
    ssdSpill += tm.macflash_prompt_cache_ssd_spills_total || 0;
  }}
  document.getElementById('kpi-moe-hit').textContent = (h+m) > 0 ? `${{(100*h/(h+m)).toFixed(1)}}%` : '—';
  document.getElementById('kpi-la-sub').textContent = laL > 0 ? `Look-ahead: ${{(100*laH/laL).toFixed(1)}}% prec (${{laH}}/${{laL}})` : 'Look-ahead: waiting';
  document.getElementById('kpi-ssd').textContent = `${{ssdEnt}} entries`;
  document.getElementById('kpi-ssd-sub').textContent = `${{ssdRest}} restores / ${{ssdSpill}} spills`;

  const wMap = {{}};
  for (const w of d.workers) wMap[w.model_id] = w;
  document.getElementById('model-count').textContent = `${{d.models.length}} discovered`;
  const tbody = document.getElementById('models-body');
  if (!d.models.length) {{
    tbody.innerHTML = '<tr><td colspan="7" class="sub">No GGUF models found. Run <code>macflash pull qwen4-35b</code>.</td></tr>';
    return;
  }}
  tbody.innerHTML = d.models.map(md => {{
    const w = wMap[md.id];
    const st = w ? '<span class="tag loaded">loaded</span>' : '<span class="tag">unloaded</span>';
    const pinTag = md.pinned ? '<span class="tag pin">pinned</span>' : '';
    const mode = md.use_cmoe ? `cmoe ${{md.moe_cache_mib}}M` : (md.use_fit_on ? 'fit-on' : 'full-gpu');
    const fp = w ? `${{w.phys_footprint_gib.toFixed(2)}} GiB` : `~${{md.est_phys_gib.toFixed(2)}} GiB`;
    const idAttr = escHtml(md.id);
    const btn = w
      ? `<button data-action="unload" data-model="${{idAttr}}">Unload</button>`
      : `<button class="primary" data-action="load" data-model="${{idAttr}}">Load</button>`;
    const pinBtn = `<button data-action="pin" data-model="${{idAttr}}" data-pin="${{!md.pinned}}">${{md.pinned ? 'Unpin' : 'Pin'}}</button>`;
    return `<tr>
      <td><div class="mono">${{idAttr}}</div><div class="sub">${{escHtml(md.source)}} · ${{md.shards}} shard(s)</div></td>
      <td>${{escHtml(md.role)}}<div class="sub">${{escHtml(md.arch)}}</div></td>
      <td>${{md.disk_gib.toFixed(2)}} GiB</td>
      <td class="mono">${{escHtml(mode)}}<div class="sub">ctx ${{(md.ctx_size/1024)|0}}K · K=${{md.pinned_layers_count}}</div></td>
      <td>${{st}}${{pinTag}}</td>
      <td class="mono">${{fp}}</td>
      <td style="display:flex;gap:6px;">${{btn}}${{pinBtn}}</td>
    </tr>`;
  }}).join('');
}}
document.getElementById('models-body').addEventListener('click', (ev) => {{
  const btn = ev.target.closest('button[data-action]');
  if (!btn) return;
  const action = btn.dataset.action;
  const model = btn.dataset.model;
  if (action === 'load') apiPost('/api/models/load', {{model}});
  else if (action === 'unload') apiPost('/api/models/unload', {{model}});
  else if (action === 'pin') apiPost('/api/models/pin', {{model, pin: btn.dataset.pin === 'true'}});
}});
async function apiPost(url, body) {{
  await fetch(url, {{method:'POST', headers:{{'Content-Type':'application/json'}}, body: JSON.stringify(body)}});
  await fetchStatus();
}}
async function rescan() {{
  await apiPost('/api/models/rescan', {{}});
}}
function copyText(id) {{
  navigator.clipboard.writeText(document.getElementById(id).textContent);
}}
fetchStatus();
setInterval(fetchStatus, 3000);
</script>
</body>
</html>
"""
