#pragma once

// Embedded single-file dashboard served at GET /dashboard when `serve --dashboard` is enabled.
// No external assets: polls the existing /metrics JSON endpoint once per second and renders
// performance, cache, and hardware statistics plus derived warnings/errors.
//
// Data contract: reads ONLY the fields /metrics already exposes (gpu, guardrails,
// radix_prefix_cache, expert_cache, speculative, kv_pager, recent_requests, ...).
// EWMA/max aggregates are computed client-side from the recent_requests window.
// Every server-derived string interpolated into innerHTML goes through escapeHtml().
// The shell itself carries no telemetry; /metrics stays auth-gated — on 401 the page
// prompts for the API key (sessionStorage) and attaches it as X-Api-Key.

namespace extensa::server {

inline constexpr const char* kDashboardHtml = R"EXTDASH(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Extensa Dashboard</title>
<style>
  :root{
    --bg:#0a0a0a; --panel:#141414; --panel-2:#1e1e1e; --border:#2b2b2b; --hair:#1b1b1b;
    --text:#f0f0ee; --muted:#8c8c8a; --dim:#7e7e7c;
    --accent:#c8505a; --accent-dim:#6e2a31;
    --ok:#5cb87a; --ok-dim:#274d38;
    --warn:#e8b34b; --error:#e5646c; --info:#5b9dd9;
    --radius:2px;
    --serif:Georgia,"Times New Roman",serif;
    --mono:"Cascadia Mono","SF Mono",Consolas,"JetBrains Mono",monospace;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  [hidden]{display:none!important}
  body{background:var(--bg);color:var(--text);font:14px/1.5 -apple-system,"Segoe UI",Roboto,"Helvetica Neue",sans-serif;min-height:100vh;display:flex;flex-direction:column}
  ::selection{background:var(--accent-dim);color:var(--text)}

  header{display:flex;align-items:center;gap:16px;padding:15px 24px;border-bottom:1px solid var(--border);background:var(--panel)}
  .brand{font-family:var(--serif);font-weight:700;font-size:19px;letter-spacing:.16em;color:var(--text);white-space:nowrap}
  .brand em{font-family:var(--mono);font-style:normal;font-size:10px;font-weight:600;letter-spacing:.1em;color:var(--accent);vertical-align:2px;margin-left:8px}
  .pill{display:inline-flex;align-items:center;gap:7px;padding:3px 12px;border-radius:999px;font-family:var(--mono);font-size:11px;font-weight:600;letter-spacing:.08em;border:1px solid var(--border);background:var(--panel-2);color:var(--muted)}
  .pill .dot{width:7px;height:7px;border-radius:50%;background:var(--muted)}
  .pill.ok{color:var(--ok);border-color:var(--ok-dim)}
  .pill.ok .dot{background:var(--ok);box-shadow:0 0 8px var(--ok)}
  .pill.warn{color:var(--warn);border-color:#6b5527}
  .pill.warn .dot{background:var(--warn)}
  .pill.error{color:var(--error);border-color:#6b2f34}
  .pill.error .dot{background:var(--error);box-shadow:0 0 8px var(--error)}
  .live{display:flex;align-items:center;gap:7px;color:var(--muted);font-family:var(--mono);font-size:11px;letter-spacing:.1em;text-transform:uppercase}
  .live .dot{width:6px;height:6px;border-radius:50%;background:var(--ok);animation:pulse 1.6s ease-in-out infinite}
  .live.dead .dot{background:var(--error);animation:none}
  @keyframes pulse{0%,100%{opacity:1}50%{opacity:.25}}
  .model{color:var(--dim);font-family:var(--mono);font-size:12px;margin-left:auto;letter-spacing:.02em}

  .tabs{display:flex;gap:2px;padding:0 18px;background:var(--panel);border-bottom:1px solid var(--border)}
  .tabs button{appearance:none;background:none;border:none;border-bottom:2px solid transparent;color:var(--muted);font-family:var(--mono);font-size:11px;text-transform:uppercase;letter-spacing:.14em;padding:11px 16px;cursor:pointer;transition:color .15s}
  .tabs button:hover{color:var(--text)}
  .tabs button.active{color:var(--accent);border-bottom-color:var(--accent)}
  .tabpage[hidden]{display:none}

  main{flex:1;padding:20px 24px;display:flex;flex-direction:column;gap:16px;max-width:1280px;width:100%;margin:0 auto}

  #alerts{display:flex;flex-direction:column;gap:8px}
  .alert{display:flex;align-items:center;gap:12px;padding:9px 14px;border-radius:var(--radius);border:1px solid var(--border);background:var(--panel);font-size:13px}
  .alert .tag{font-family:var(--mono);font-size:10px;font-weight:700;letter-spacing:.1em;padding:2px 8px;border-radius:999px;flex:none}
  .alert.error{border-color:#6b2f34}
  .alert.error .tag{background:rgba(229,100,108,.15);color:var(--error)}
  .alert.warn{border-color:#6b5527}
  .alert.warn .tag{background:rgba(232,179,75,.13);color:var(--warn)}
  .alert.ok{color:var(--muted);border-color:var(--hair)}
  .alert.ok .tag{background:rgba(92,184,122,.13);color:var(--ok)}

  .kpis{display:grid;gap:12px}
  .kpis-3{grid-template-columns:repeat(3,1fr)}
  .kpis-4{grid-template-columns:repeat(4,1fr)}
  .card{position:relative;background:var(--panel);border:1px solid var(--border);border-radius:var(--radius);padding:16px 18px;display:flex;flex-direction:column;gap:7px;transition:border-color .15s}
  .card:hover{border-color:#3a3a3a}
  .card .label{font-family:var(--mono);color:var(--muted);font-size:10.5px;text-transform:uppercase;letter-spacing:.12em}
  .card .value{font-family:var(--mono);font-size:25px;font-weight:600;font-variant-numeric:tabular-nums;letter-spacing:-.02em;line-height:1.1}
  .card .value small{font-size:12px;color:var(--muted);font-weight:400;letter-spacing:0}
  .card .sub{color:var(--dim);font-size:11px;font-family:var(--mono);margin-top:auto;letter-spacing:.01em}
  .card.hero .value{color:var(--accent);font-size:40px;letter-spacing:-.03em}
  .card.hero .spark{margin-top:6px}
  .card.hero .sub{margin-top:2px}
  .value.sm{font-size:15px;line-height:1.35}

  .framed::before,.framed::after{content:"";position:absolute;width:11px;height:11px;border-style:solid;border-color:var(--muted);opacity:.45;pointer-events:none}
  .framed::before{top:-1px;left:-1px;border-width:1px 0 0 1px}
  .framed::after{bottom:-1px;right:-1px;border-width:0 1px 1px 0}

  .bar{height:6px;border-radius:999px;background:var(--panel-2);border:1px solid var(--hair);overflow:hidden}
  .bar>i{display:block;height:100%;background:var(--accent);border-radius:999px;transition:width .4s ease}
  .bar>i.warn{background:var(--warn)}
  .bar>i.error{background:var(--error)}

  .panels{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
  .panel{background:var(--panel);border:1px solid var(--border);border-radius:var(--radius);padding:18px 20px}
  .panel h2{font-family:var(--mono);font-size:11px;text-transform:uppercase;letter-spacing:.12em;color:var(--muted);margin-bottom:14px;font-weight:600;display:flex;align-items:baseline;gap:8px}
  .row{display:flex;justify-content:space-between;align-items:baseline;gap:12px;padding:8px 0;border-bottom:1px solid var(--hair);font-size:13px}
  .row:last-child{border-bottom:none;padding-bottom:0}
  .row .k{color:var(--muted)}
  .row .v{font-family:var(--mono);font-variant-numeric:tabular-nums;color:var(--text)}
  .row .v.good{font-weight:600;color:var(--ok)}
  .row .v.bad{color:var(--warn)}
  .row .v.note{color:var(--dim);font-size:12px}

  .ring-wrap{display:flex;align-items:center;gap:18px;margin-bottom:14px}
  .ring{transform:rotate(-90deg)}
  .ring .track{stroke:var(--panel-2)}
  .ring .fill{stroke:var(--accent);transition:stroke-dashoffset .5s ease}
  .ring-label{font-family:var(--mono);font-size:24px;font-weight:600;font-variant-numeric:tabular-nums}
  .ring-sub{color:var(--muted);font-size:11px;font-family:var(--mono);text-transform:uppercase;letter-spacing:.1em}

  svg.spark{width:100%;height:44px;display:block}
  svg.spark .base{stroke:var(--hair);stroke-width:1}
  svg.spark .line{fill:none;stroke:var(--accent);stroke-width:1.75;stroke-linejoin:round;stroke-linecap:round}
  svg.spark .line.alt{stroke:var(--muted)}
  svg.spark .area{fill:rgba(200,80,90,.10);stroke:none}

  .ledger-wrap{max-height:440px;overflow:auto;border-top:1px solid var(--hair)}
  table.ledger{width:100%;border-collapse:collapse;font-family:var(--mono);font-size:12px}
  table.ledger th{text-align:left;color:var(--muted);font-weight:600;text-transform:uppercase;letter-spacing:.1em;font-size:10px;padding:8px;border-bottom:1px solid var(--border);position:sticky;top:0;background:var(--panel);z-index:1}
  table.ledger td{padding:7px 8px;border-bottom:1px solid var(--hair);font-variant-numeric:tabular-nums;color:var(--text)}
  table.ledger td.num,table.ledger th.num{text-align:right}
  table.ledger tbody tr:hover td{background:var(--panel-2)}
  .ledger-controls{display:flex;gap:8px;align-items:center;margin-bottom:10px;flex-wrap:wrap}
  .ledger-controls button,.ledger-controls select{appearance:none;background:var(--panel-2);border:1px solid var(--border);color:var(--muted);font-family:var(--mono);font-size:11px;padding:4px 10px;border-radius:var(--radius);cursor:pointer;letter-spacing:.06em}
  .ledger-controls button:hover,.ledger-controls select:hover{color:var(--text);border-color:#3a3a3a}
  .ledger-controls button.active{color:var(--accent);border-color:var(--accent-dim)}
  .ledger-controls .spacer{margin-left:auto}
  .ledger-controls .count{color:var(--dim);font-family:var(--mono);font-size:11px}
  .mp{display:grid;grid-template-columns:max-content 1fr max-content;gap:9px 14px;align-items:center}
  .mp .k{color:var(--muted);font-family:var(--mono);font-size:11px;text-transform:uppercase;letter-spacing:.08em;white-space:nowrap}
  .mp .v{font-family:var(--mono);font-variant-numeric:tabular-nums;color:var(--text);font-size:12px;text-align:right;min-width:78px}
  .mp .bar{height:7px}

  .hw-empty{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px;padding:48px 20px;text-align:center}
  .hw-empty .glyph{font-family:var(--mono);font-size:34px;color:var(--dim)}
  .hw-empty .msg{color:var(--muted);font-family:var(--mono);font-size:12px;letter-spacing:.04em}

  #auth-overlay{position:fixed;inset:0;background:rgba(10,10,10,.85);display:flex;align-items:center;justify-content:center;z-index:100}
  .auth-box{background:var(--panel);border:1px solid var(--border);border-radius:var(--radius);padding:26px 28px;max-width:430px;width:calc(100% - 40px);display:flex;flex-direction:column;gap:12px}
  .auth-title{font-family:var(--mono);font-size:13px;text-transform:uppercase;letter-spacing:.12em;color:var(--accent)}
  .auth-msg{color:var(--muted);font-size:13px}
  #auth-input{background:var(--panel-2);border:1px solid var(--border);color:var(--text);font-family:var(--mono);font-size:13px;padding:8px 10px;border-radius:var(--radius)}
  #auth-input:focus{outline:none;border-color:var(--accent-dim)}
  .auth-actions{display:flex;justify-content:flex-end}
  .auth-actions button{appearance:none;background:var(--accent-dim);border:1px solid var(--accent);color:var(--text);font-family:var(--mono);font-size:12px;letter-spacing:.08em;text-transform:uppercase;padding:7px 16px;border-radius:var(--radius);cursor:pointer}
  .auth-note{color:var(--dim);font-size:11px}

  footer{padding:11px 24px;border-top:1px solid var(--border);color:var(--muted);font-size:11.5px;display:flex;gap:22px;align-items:center;background:var(--panel);font-family:var(--mono);flex-wrap:wrap}
  footer .mono{font-family:var(--mono)}
  footer .poll{display:inline-flex;align-items:center;gap:7px}
  footer .poll::before{content:"";width:6px;height:6px;border-radius:50%;background:var(--accent);animation:pulse 1.6s ease-in-out infinite}
  footer .right{margin-left:auto;color:var(--dim)}
  body::after{content:"";position:fixed;inset:8px;pointer-events:none;z-index:50;
    background:
      linear-gradient(var(--muted),var(--muted)) top left / 16px 1px,
      linear-gradient(var(--muted),var(--muted)) top left / 1px 16px,
      linear-gradient(var(--muted),var(--muted)) top right / 16px 1px,
      linear-gradient(var(--muted),var(--muted)) top right / 1px 16px,
      linear-gradient(var(--muted),var(--muted)) bottom left / 16px 1px,
      linear-gradient(var(--muted),var(--muted)) bottom left / 1px 16px,
      linear-gradient(var(--muted),var(--muted)) bottom right / 16px 1px,
      linear-gradient(var(--muted),var(--muted)) bottom right / 1px 16px;
    background-repeat:no-repeat}

  @media (max-width:980px){
    .kpis-3,.kpis-4{grid-template-columns:repeat(2,1fr)}
    .panels{grid-template-columns:1fr}
  }
  @media (max-width:640px){
    .kpis-3,.kpis-4{grid-template-columns:1fr}
    header{flex-wrap:wrap}
    .model{margin-left:0;width:100%}
  }
</style>)EXTDASH" R"EXTDASH(
</head>
<body>
<header>
  <div class="brand">EXTENSA<em>@@VER@@</em></div>
  <div class="pill" id="status-pill"><span class="dot"></span><span id="status-text">connecting…</span></div>
  <div class="live" id="live"><span class="dot"></span><span id="live-text">live</span></div>
  <div class="model" id="model">—</div>
</header>

<nav class="tabs" role="tablist" aria-label="Dashboard sections">
  <button data-tab="overview" class="active" role="tab" id="tabbtn-overview" aria-controls="tab-overview" aria-selected="true">Overview</button>
  <button data-tab="prefill" role="tab" id="tabbtn-prefill" aria-controls="tab-prefill" aria-selected="false" tabindex="-1">Prefill</button>
  <button data-tab="requests" role="tab" id="tabbtn-requests" aria-controls="tab-requests" aria-selected="false" tabindex="-1">Requests</button>
  <button data-tab="hw" role="tab" id="tabbtn-hw" aria-controls="tab-hw" aria-selected="false" tabindex="-1">Hardware</button>
</nav>

<main>
  <section id="tab-overview" class="tabpage" role="tabpanel" aria-labelledby="tabbtn-overview" tabindex="0">
  <section id="alerts" role="status" aria-live="polite"></section>

  <section class="kpis kpis-3">
    <div class="card hero framed">
      <div class="label">Decode throughput</div>
      <div class="value"><span id="tps">—</span> <small>tok/s</small></div>
      <div class="sub" id="tps-range">—</div>
      <svg class="spark" id="spark" viewBox="0 0 240 44" preserveAspectRatio="none" aria-hidden="true">
        <line class="base" x1="0" y1="40" x2="240" y2="40"></line>
        <polygon class="area" id="spark-area" points=""></polygon>
        <polyline class="line" id="spark-line" points=""></polyline>
      </svg>
    </div>
    <div class="card">
      <div class="label">Prefill throughput</div>
      <div class="value"><span id="pf-tps2">—</span> <small>tok/s</small></div>
      <div class="sub" id="pf-tps2-sub">no request yet</div>
      <svg class="spark" id="spark-pf" viewBox="0 0 240 44" preserveAspectRatio="none" aria-hidden="true">
        <line class="base" x1="0" y1="40" x2="240" y2="40"></line>
        <polyline class="line alt" id="spark-pf-line" points=""></polyline>
      </svg>
    </div>
    <div class="card">
      <div class="label">Time to first token</div>
      <div class="value"><span id="ttft2">—</span> <small>s</small></div>
      <div class="sub" id="ttft2-sub">no request yet</div>
      <svg class="spark" id="spark-ttft" viewBox="0 0 240 44" preserveAspectRatio="none" aria-hidden="true">
        <line class="base" x1="0" y1="40" x2="240" y2="40"></line>
        <polyline class="line alt" id="spark-ttft-line" points=""></polyline>
      </svg>
    </div>
  </section>

  <section class="kpis kpis-4">
    <div class="card">
      <div class="label">Requests</div>
      <div class="value" id="requests">—</div>
      <div class="sub" id="req-sub">lifetime counter</div>
    </div>
    <div class="card">
      <div class="label">Decode tokens</div>
      <div class="value" id="tokens">—</div>
      <div class="sub" id="tok-sub">lifetime · decode-only</div>
    </div>
    <div class="card">
      <div class="label">Context usage</div>
      <div class="value"><span id="ctx-pos">—</span> <small>/ <span id="ctx-max">—</span></small></div>
      <div class="bar"><i id="ctx-bar" style="width:0%"></i></div>
      <div class="sub" id="ctx-sub">—</div>
    </div>
    <div class="card">
      <div class="label">KV spill</div>
      <div class="value" id="kv-spill">—</div>
      <div class="sub" id="kv-pct">—</div>
      <div class="sub" id="kv-sub">Δ per poll: —</div>
    </div>
  </section>

  <section class="panel framed" id="mem-pressure">
    <h2>Memory pressure</h2>
    <div class="mp">
      <span class="k">KV VRAM cap</span>
      <div class="bar"><i id="mp-kv-bar" style="width:0%"></i></div>
      <span class="v" id="mp-kv">—</span>
      <span class="k">KV spill</span>
      <div class="bar"><i id="mp-spill-bar" style="width:0%"></i></div>
      <span class="v" id="mp-spill">—</span>
      <span class="k">Disk cache</span>
      <div class="bar"><i id="mp-disk-bar" style="width:0%"></i></div>
      <span class="v" id="mp-disk">—</span>
    </div>
  </section>

  <section class="panels">
    <div class="panel framed">
      <h2>Prefix cache</h2>
      <div class="ring-wrap">
        <svg class="ring" width="96" height="96" viewBox="0 0 72 72" aria-hidden="true">
          <circle class="track" cx="36" cy="36" r="30" fill="none" stroke-width="6"></circle>
          <circle class="fill" id="ring-prefix" cx="36" cy="36" r="30" fill="none" stroke-width="6"
                  stroke-dasharray="188.5" stroke-dashoffset="188.5" stroke-linecap="round"></circle>
        </svg>
        <div>
          <div class="ring-label" id="prefix-hit">—</div>
          <div class="ring-sub">hit ratio</div>
        </div>
      </div>
      <div class="row"><span class="k">Hits / misses</span><span class="v" id="prefix-hm">—</span></div>
      <div class="row"><span class="k">Windowed hit ratio</span><span class="v" id="prefix-win">—</span></div>
      <div class="row"><span class="k">Tokens saved</span><span class="v" id="prefix-saved">—</span></div>
      <div class="row"><span class="k">Dedup saved</span><span class="v" id="prefix-dedup">—</span></div>
      <div class="row"><span class="k">Disk hits / saves</span><span class="v" id="prefix-diskhits">—</span></div>
      <div class="row"><span class="k">Evictions</span><span class="v" id="prefix-evict">—</span></div>
      <div class="row"><span class="k">Disk cache</span><span class="v" id="prefix-disk">—</span></div>
    </div>

    <div class="panel framed">
      <h2>Expert cache</h2>
      <div class="ring-wrap">
        <svg class="ring" width="96" height="96" viewBox="0 0 72 72" aria-hidden="true">
          <circle class="track" cx="36" cy="36" r="30" fill="none" stroke-width="6"></circle>
          <circle class="fill" id="ring-expert" cx="36" cy="36" r="30" fill="none" stroke-width="6"
                  stroke-dasharray="188.5" stroke-dashoffset="188.5" stroke-linecap="round"></circle>
        </svg>
        <div>
          <div class="ring-label" id="expert-hit">—</div>
          <div class="ring-sub">decode hit ratio</div>
        </div>
      </div>
      <div class="row"><span class="k">Hits / misses</span><span class="v" id="expert-hm">—</span></div>
      <div class="row"><span class="k">Decode hits / misses</span><span class="v" id="expert-dec">—</span></div>
      <div class="row"><span class="k">Overall hit ratio</span><span class="v" id="expert-dec-hr">—</span></div>
      <div class="row"><span class="k">Windowed hit ratio</span><span class="v" id="expert-win">—</span></div>
      <div class="row"><span class="k">Active expert slots</span><span class="v" id="expert-slots">—</span></div>
      <div class="row"><span class="k">Host pin ratio</span><span class="v" id="expert-pin">—</span></div>
      <div class="row"><span class="k">Miss semantics</span><span class="v note">miss = expert streamed from host RAM / NVMe</span></div>
    </div>

    <div class="panel framed">
      <h2>Speculative decoding</h2>
      <div class="row"><span class="k">Drafter</span><span class="v" id="spec-enabled">—</span></div>
      <div class="row"><span class="k">Rounds</span><span class="v" id="spec-rounds">—</span></div>
      <div class="row"><span class="k">Drafted → accepted</span><span class="v" id="spec-acc">—</span></div>
      <div class="row"><span class="k">Acceptance rate</span><span class="v" id="spec-rate">—</span></div>
      <div class="row"><span class="k">Windowed acceptance</span><span class="v" id="spec-win">—</span></div>
      <div class="row"><span class="k">Wasted drafts / round</span><span class="v" id="spec-waste">—</span></div>
      <div class="row"><span class="k">Branch-B wins</span><span class="v" id="spec-bwins">—</span></div>
      <div class="row"><span class="k">Avg tokens / round</span><span class="v" id="spec-al">—</span></div>
      <div class="row"><span class="k">Grammar-forced tokens</span><span class="v" id="spec-grammar">—</span></div>
    </div>
  </section>
  </section>
)EXTDASH" R"EXTDASH(

  <section id="tab-prefill" class="tabpage" role="tabpanel" aria-labelledby="tabbtn-prefill" tabindex="0" hidden>
    <section class="kpis kpis-4">
      <div class="card">
        <div class="label">Prefill throughput</div>
        <div class="value"><span id="pf-tps">—</span> <small>tok/s</small></div>
        <div class="sub" id="pf-tps-sub">EWMA · uncached prompt tokens / s</div>
      </div>
      <div class="card">
        <div class="label">Time to first token</div>
        <div class="value"><span id="ttft">—</span> <small>s</small></div>
        <div class="sub" id="ttft-sub">EWMA from request dispatch</div>
      </div>
      <div class="card">
        <div class="label">Prefill latency</div>
        <div class="value"><span id="pf-sec">—</span> <small>s</small></div>
        <div class="sub" id="pf-sec-sub">EWMA · derived from prefill_tps</div>
      </div>
      <div class="card">
        <div class="label">Decode throughput</div>
        <div class="value"><span id="dec-tps">—</span> <small>tok/s</small></div>
        <div class="sub" id="dec-tps-sub">EWMA</div>
      </div>
    </section>
    <section class="panels">
      <div class="panel framed">
        <h2>Latency ledger · EWMA / max</h2>
        <div class="row"><span class="k">Prefill</span><span class="v" id="pf-ledger">—</span></div>
        <div class="row"><span class="k">Time to first token</span><span class="v" id="ttft-ledger">—</span></div>
        <div class="row"><span class="k">Decode</span><span class="v" id="dec-ledger">—</span></div>
      </div>
      <div class="panel framed">
        <h2>How these are measured</h2>
        <div class="row"><span class="k">Prefill tok/s</span><span class="v note">uncached prompt / prefill_sec (server)</span></div>
        <div class="row"><span class="k">TTFT</span><span class="v note">dispatch → first streamed token (server)</span></div>
        <div class="row"><span class="k">Prefill / decode sec</span><span class="v note">derived: tokens ÷ tok/s</span></div>
        <div class="row"><span class="k">EWMA</span><span class="v note">alpha 0.2 over the recent_requests window</span></div>
        <div class="row"><span class="k">Cache effect</span><span class="v note">prefix hits shrink prefill</span></div>
      </div>
    </section>
  </section>

  <section id="tab-requests" class="tabpage" role="tabpanel" aria-labelledby="tabbtn-requests" tabindex="0" hidden>
    <section class="kpis kpis-4">
      <div class="card">
        <div class="label">Requests</div>
        <div class="value" id="rq-requests">—</div>
        <div class="sub">lifetime counter</div>
      </div>
      <div class="card">
        <div class="label">Decode tokens</div>
        <div class="value" id="rq-tokens">—</div>
        <div class="sub">lifetime · decode-only</div>
      </div>
      <div class="card">
        <div class="label">Ledger window</div>
        <div class="value" id="rq-window">—</div>
        <div class="sub">finished requests kept by the server</div>
      </div>
      <div class="card">
        <div class="label">Cached share</div>
        <div class="value" id="rq-cache-frac">—</div>
        <div class="sub">cached ÷ prompt tokens (window)</div>
      </div>
    </section>
    <section class="panels">
      <div class="panel framed" style="grid-column:1/-1">
        <h2>Recent requests</h2>
        <div class="ledger-controls">
          <button id="ledger-pause" type="button" aria-pressed="false">pause</button>
          <select id="ledger-filter" aria-label="Filter requests by cache mode">
            <option value="all">all cache modes</option>
            <option value="prefix-hit">prefix-hit</option>
            <option value="cold">cold</option>
            <option value="msg-continue">msg-continue</option>
            <option value="turn-rewind">turn-rewind</option>
          </select>
          <button id="ledger-sort" type="button" aria-label="Toggle sort order">sort: recent</button>
          <span class="spacer"></span>
          <span class="count" id="ledger-count"></span>
        </div>
        <div class="ledger-wrap">
          <table class="ledger">
            <thead>
              <tr>
                <th>time</th><th>protocol</th><th class="num">prompt</th><th class="num">cached</th>
                <th class="num">gen</th><th>cache</th><th class="num">pf tok/s</th><th class="num">dec tok/s</th>
                <th class="num">ttft s</th>
              </tr>
            </thead>
            <tbody id="ledger-body"></tbody>
          </table>
        </div>
      </div>
    </section>
  </section>

  <section id="tab-hw" class="tabpage" role="tabpanel" aria-labelledby="tabbtn-hw" tabindex="0" hidden>
    <section class="panel framed hw-empty" id="hw-none" hidden>
      <div class="glyph">—</div>
      <div class="msg">NVML unavailable on this host · no GPU telemetry</div>
    </section>
    <section class="panel framed" id="guardrails-panel" hidden>
      <h2>Guardrails</h2>
      <div class="row"><span class="k">VRAM pressure</span><span class="v" id="gr-vram">—</span></div>
      <div class="row"><span class="k">RAM pressure</span><span class="v" id="gr-ram">—</span></div>
      <div class="row"><span class="k">CPU pressure</span><span class="v" id="gr-cpu">—</span></div>
      <div class="row"><span class="k">CPU throttle</span><span class="v" id="gr-throttle">—</span></div>
    </section>
    <section class="kpis kpis-3" id="hw-cards" hidden>
      <div class="card">
        <div class="label">GPU</div>
        <div class="value sm" id="hw-name">—</div>
        <div class="sub" id="hw-temp">—</div>
        <div class="sub" id="hw-throttle">—</div>
        <div class="sub" id="hw-clocks">—</div>
      </div>
      <div class="card">
        <div class="label">Power draw</div>
        <div class="value"><span id="hw-power">—</span> <small>W</small></div>
        <div class="sub" id="hw-pcie">—</div>
      </div>
      <div class="card">
        <div class="label">VRAM</div>
        <div class="value"><span id="hw-vram">—</span> <small>/ <span id="hw-vram-max">—</span> GiB</small></div>
        <div class="bar"><i id="hw-vram-bar" style="width:0%"></i></div>
        <div class="sub" id="hw-vram-sub">—</div>
      </div>
      <div class="card">
        <div class="label">Host RAM</div>
        <div class="value"><span id="hw-ram">—</span> <small>/ <span id="hw-ram-max">—</span> GiB</small></div>
        <div class="bar"><i id="hw-ram-bar" style="width:0%"></i></div>
        <div class="sub" id="hw-ram-sub">—</div>
      </div>
      <div class="card">
        <div class="label">KV pager</div>
        <div class="value sm" id="hw-kv">—</div>
        <div class="sub" id="hw-kv-sub">—</div>
      </div>
      <div class="card">
        <div class="label">CPU</div>
        <div class="value sm" id="hw-cpu">—</div>
        <div class="sub" id="hw-cpu-sub">—</div>
      </div>
    </section>
  </section>
</main>

<footer>
  <span>updated <span class="mono" id="updated">—</span></span>
  <span class="poll">polling <span class="mono">/metrics</span> every 1 s</span>
  <span class="right" id="cuda-state"></span>
</footer>

<div id="auth-overlay" hidden role="dialog" aria-modal="true" aria-labelledby="auth-title">
  <div class="auth-box">
    <div class="auth-title" id="auth-title">API key required</div>
    <div class="auth-msg" id="auth-msg">This server requires an API key. Enter it to load metrics.</div>
    <input id="auth-input" type="password" autocomplete="off" placeholder="API key" aria-label="API key">
    <div class="auth-actions"><button id="auth-go" type="button">connect</button></div>
    <div class="auth-note">Stored in this browser tab only (sessionStorage) and sent only to this server's /metrics as X-Api-Key.</div>
  </div>
</div>

<script>
"use strict";
const $ = (id) => document.getElementById(id);
const fmt = (n) => (n === null || n === undefined || isNaN(n)) ? "—" : Number(n).toLocaleString("en-US");
const pct = (x) => (x === null || x === undefined || isNaN(x)) ? "—" : (100 * x).toFixed(1) + "%";
const fNum = (v, d) => (typeof v === "number" && isFinite(v) && v > 0) ? v.toFixed(d) : "—";
const RING_C = 188.5;
)EXTDASH" R"EXTDASH(
let prevTok = null, prevT = 0, lastTps = null;
const tpsHist = [];
const pfHist = [];
const ttftHist = [];
let lastOk = 0;
let prevSnap = null;
let evictDelta = 0, decodeMissRate = null;
let lastMetrics = null;
let ledgerPaused = false, ledgerFilter = "all", ledgerSortDesc = true, lastLedgerSig = "";
let lastAlertSig = "";

// Client-side EWMA (alpha 0.2) + window max over the recent_requests ledger.
// Updated only for records the page has not seen before (ts_ms > agg.lastTs).
const agg = { pf: null, ttft: null, dec: null, pfSec: null, decSec: null,
              pfMax: 0, ttftMax: 0, decMax: 0, pfSecMax: 0, decSecMax: 0, n: 0, lastTs: 0 };
function updateAgg(rr) {
  const fresh = rr.filter((r) => (r.ts_ms || 0) > agg.lastTs).sort((a, b) => (a.ts_ms || 0) - (b.ts_ms || 0));
  const ew = (cur, v) => cur === null ? v : cur + 0.2 * (v - cur);
  for (const r of fresh) {
    if (r.prefill_tps > 0) { agg.pf = ew(agg.pf, r.prefill_tps); if (r.prefill_tps > agg.pfMax) agg.pfMax = r.prefill_tps; }
    if (r.ttft_ms > 0) { agg.ttft = ew(agg.ttft, r.ttft_ms); if (r.ttft_ms > agg.ttftMax) agg.ttftMax = r.ttft_ms; }
    if (r.decode_tps > 0) { agg.dec = ew(agg.dec, r.decode_tps); if (r.decode_tps > agg.decMax) agg.decMax = r.decode_tps; }
    const uncached = (r.prompt_toks || 0) - (r.cached_toks || 0);
    if (r.prefill_tps > 0 && uncached > 0) { const s = uncached / r.prefill_tps; agg.pfSec = ew(agg.pfSec, s); if (s > agg.pfSecMax) agg.pfSecMax = s; }
    if (r.decode_tps > 0 && r.gen_toks > 0) { const s = r.gen_toks / r.decode_tps; agg.decSec = ew(agg.decSec, s); if (s > agg.decSecMax) agg.decSecMax = s; }
    agg.n++;
    agg.lastTs = Math.max(agg.lastTs, r.ts_ms || 0);
  }
}

function fSec(v) {
  if (typeof v !== "number" || !(v > 0)) return "—";
  if (v >= 120) return (v / 60).toFixed(1) + " min";
  return v.toFixed(v < 10 ? 2 : 1) + " s";
}
function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// --- Auth UX: /metrics is auth-gated when the server runs with --api-key-file.
// The /dashboard shell itself is public and carries no telemetry; on 401 we prompt
// for the key, keep it in sessionStorage for this tab, and attach it as X-Api-Key.
let apiKey = "";
try { apiKey = sessionStorage.getItem("extensa_api_key") || ""; } catch (e) { apiKey = ""; }
let pollTimer = null, stopPoll = false;
function metricsHeaders() { return apiKey ? { "X-Api-Key": apiKey } : {}; }
function showAuth(msg) {
  $("auth-msg").textContent = msg;
  $("auth-overlay").hidden = false;
  $("auth-input").value = "";
  $("auth-input").focus();
}
function submitKey() {
  const v = $("auth-input").value.trim();
  if (!v) return;
  apiKey = v;
  try { sessionStorage.setItem("extensa_api_key", v); } catch (e) { /* private mode */ }
  $("auth-overlay").hidden = true;
  if (pollTimer) clearTimeout(pollTimer);
  tick();
}
$("auth-go").addEventListener("click", submitKey);
$("auth-input").addEventListener("keydown", (e) => { if (e.key === "Enter") submitKey(); });

const TAB_RENDER = { prefill: renderPrefill, requests: renderRequests, hw: renderHw };
const TAB_IDS = ["overview", "prefill", "requests", "hw"];
function selectTab(id) {
  document.querySelectorAll(".tabs button").forEach((x) => {
    const on = x.dataset.tab === id;
    x.classList.toggle("active", on);
    x.setAttribute("aria-selected", on ? "true" : "false");
    x.tabIndex = on ? 0 : -1;
  });
  for (const t of TAB_IDS) $("tab-" + t).hidden = t !== id;
  const fn = TAB_RENDER[id];
  if (fn && lastMetrics) fn(lastMetrics);
}
document.querySelectorAll(".tabs button").forEach((b) => {
  b.addEventListener("click", () => selectTab(b.dataset.tab));
  b.addEventListener("keydown", (e) => {
    const i = TAB_IDS.indexOf(b.dataset.tab);
    let j = -1;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") j = (i + 1) % TAB_IDS.length;
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") j = (i - 1 + TAB_IDS.length) % TAB_IDS.length;
    else if (e.key === "Home") j = 0;
    else if (e.key === "End") j = TAB_IDS.length - 1;
    if (j >= 0) { e.preventDefault(); const nb = document.querySelector('.tabs button[data-tab="' + TAB_IDS[j] + '"]'); if (nb) { nb.focus(); selectTab(TAB_IDS[j]); } }
  });
});

(function wireLedger() {
  const pauseBtn = $("ledger-pause"), filterSel = $("ledger-filter"), sortBtn = $("ledger-sort");
  if (pauseBtn) pauseBtn.addEventListener("click", () => {
    ledgerPaused = !ledgerPaused;
    pauseBtn.textContent = ledgerPaused ? "resume" : "pause";
    pauseBtn.classList.toggle("active", ledgerPaused);
    pauseBtn.setAttribute("aria-pressed", ledgerPaused ? "true" : "false");
    lastLedgerSig = "";
    if (lastMetrics) renderRequests(lastMetrics);
  });
  if (filterSel) filterSel.addEventListener("change", () => { ledgerFilter = filterSel.value; lastLedgerSig = ""; if (lastMetrics) renderRequests(lastMetrics); });
  if (sortBtn) sortBtn.addEventListener("click", () => {
    ledgerSortDesc = !ledgerSortDesc;
    sortBtn.textContent = ledgerSortDesc ? "sort: recent" : "sort: oldest";
    lastLedgerSig = "";
    if (lastMetrics) renderRequests(lastMetrics);
  });
})();

function setRing(id, ratio) {
  const el = $(id);
  if (ratio === null || ratio === undefined || isNaN(ratio)) { el.setAttribute("stroke-dashoffset", RING_C); return; }
  const r = Math.max(0, Math.min(1, ratio));
  el.setAttribute("stroke-dashoffset", String(RING_C * (1 - r)));
  el.style.stroke = r >= 0.5 ? "var(--accent)" : (r >= 0.2 ? "var(--warn)" : "var(--error)");
}

function drawLineSpark(id, hist) {
  const el = $(id);
  if (hist.length < 2) { el.setAttribute("points", ""); return; }
  let lo = Math.min(...hist), hi = Math.max(...hist);
  if (hi - lo < 1e-9) { lo -= 1; hi += 1; } else { const pad = (hi - lo) * 0.3; lo -= pad; hi += pad; }
  const W = 240, H = 44;
  const step = W / (hist.length - 1);
  el.setAttribute("points", hist.map((v, i) =>
    (i * step).toFixed(1) + "," + (H - 4 - ((v - lo) / (hi - lo)) * (H - 8)).toFixed(1)).join(" "));
}

function drawSpark() {
  const W = 240, H = 44;
  if (tpsHist.length < 2) { $("spark-line").setAttribute("points", ""); $("spark-area").setAttribute("points", ""); return; }
  let lo = Math.min(...tpsHist), hi = Math.max(...tpsHist);
  if (hi - lo < 1e-9) { lo -= 1; hi += 1; } else { const pad = (hi - lo) * 0.3; lo -= pad; hi += pad; }
  const step = W / (tpsHist.length - 1);
  const pts = tpsHist.map((v, i) => (i * step).toFixed(1) + "," + (H - 4 - ((v - lo) / (hi - lo)) * (H - 8)).toFixed(1));
  $("spark-line").setAttribute("points", pts.join(" "));
  $("spark-area").setAttribute("points", "0," + H + " " + pts.join(" ") + " " + W + "," + H);
}
)EXTDASH" R"EXTDASH(
function renderAlerts(m) {
  const alerts = [];
  const status = m.status || "unknown";
  const gpu = m.gpu || {};
  const gr = m.guardrails || {};
  const cap = m.capabilities || {};
  const rc = m.radix_prefix_cache || {};

  if (status === "error" || m.cuda_healthy === false) {
    alerts.push(["error", "ERROR", "CUDA unhealthy — engine teardown failed — check server logs; /metrics may return 503 until recovered"]);
  } else if (status === "sleeping") {
    alerts.push(["warn", "SLEEP", "Engine asleep — idle sleep released VRAM — send an inference request to wake it"]);
  }

  if (gpu.nvml_ok) {
    const total = gpu.vram_phys_total_mib || 0, used = gpu.vram_phys_used_mib || 0;
    const vfrac = total > 0 ? used / total : 0;
    if (vfrac > 0.95) alerts.push(["error", "VRAM", "VRAM at " + (100 * vfrac).toFixed(0) + "% (" + (gpu.vram_phys_free_mib || 0).toFixed(0) + " MiB free) — OOM risk — reduce --ctx or KV mode"]);
    else if (vfrac > 0.9) alerts.push(["warn", "VRAM", "VRAM at " + (100 * vfrac).toFixed(0) + "% — headroom low"]);
    if (typeof gpu.temp_c === "number" && gpu.temp_c >= 90) alerts.push(["error", "TEMP", "GPU at " + gpu.temp_c.toFixed(0) + "°C — thermal throttling likely — check cooling / power limit"]);
    else if (typeof gpu.temp_c === "number" && gpu.temp_c >= 80) alerts.push(["warn", "TEMP", "GPU at " + gpu.temp_c.toFixed(0) + "°C — running hot — monitor cooling"]);
    if ((gpu.throttle_reasons || 0) !== 0) alerts.push(["warn", "THROTTLE", "GPU throttle bitmask " + gpu.throttle_reasons + " — sustained perf reduced — check cooling / power limit"]);
  }

  if (gr.enabled) {
    const stateAlert = (name, st) => {
      if (st === "hard") alerts.push(["error", name.toUpperCase(), "Host " + name + " pressure hard — server is shedding work — check host resources"]);
      else if (st === "soft") alerts.push(["warn", name.toUpperCase(), "Host " + name + " pressure soft — headroom shrinking"]);
    };
    stateAlert("vram", gr.vram_state);
    stateAlert("ram", gr.ram_state);
    stateAlert("cpu", gr.cpu_state);
    if (gr.cpu_throttled) alerts.push(["warn", "CPU", "CPU throttled by guardrails (" + (gr.cpu_threads_active || 0) + " threads active)"]);
  }

  if (m.kv_spill_pages > 0) alerts.push(["warn", "KV", m.kv_spill_pages + " KV page(s) spilled to host RAM / NVMe — decode is paying spill I/O — reduce context or raise KV VRAM"]);
  const ctxDenom = cap.kv_vram_cap_pages > 0 ? cap.kv_vram_cap_pages * (cap.kv_page_tokens || 1024) : (m.max_ctx || 0);
  if (ctxDenom > 0 && m.current_pos / ctxDenom > 0.9) {
    alerts.push(["warn", "CTX", "Context above 90% of KV capacity (" + fmt(m.current_pos) + " / " + fmt(ctxDenom) + " tokens) — reduce --ctx or accept spill"]);
  }

  if (decodeMissRate !== null && decodeMissRate >= 0.42) alerts.push(["warn", "MOE", "Expert cache miss rate " + (100 * decodeMissRate).toFixed(0) + "% (windowed) — experts streaming from host — consider more slots or a warmer cache"]);

  if (rc.disk_corrupt_deleted > 0) alerts.push(["warn", "DISK", rc.disk_corrupt_deleted + " corrupt disk-cache page(s) detected and deleted — disk cache may be unreliable"]);
  if (rc.disk_skipped_low_space > 0) alerts.push(["warn", "DISK", rc.disk_skipped_low_space + " disk-cache write(s) skipped — low free space — free up disk"]);
  if (rc.disk_enabled && rc.disk_budget_mib > 0 && rc.disk_mib / rc.disk_budget_mib > 0.9) {
    alerts.push(["warn", "DISK", "Disk cache above 90% of budget (" + rc.disk_mib.toFixed(0) + " / " + rc.disk_budget_mib.toFixed(0) + " MiB) — evictions imminent — raise budget or clear cache"]);
  }
  if (evictDelta > 5) alerts.push(["warn", "CACHE", "Eviction storm: " + evictDelta + " prefix-cache evictions in the last poll — prefix cache may be too small"]);

  if (alerts.length === 0) alerts.push(["ok", "OK", status === "awake" ? "No active warnings — engine awake, no pressure detected" : "No active warnings"]);

  const sig = alerts.map(a => a[0] + a[1] + a[2]).join("|");
  if (sig !== lastAlertSig) {
    lastAlertSig = sig;
    $("alerts").innerHTML = alerts.map(a =>
      '<div class="alert ' + a[0] + '"><span class="tag">' + escapeHtml(a[1]) + "</span><span>" + escapeHtml(a[2]) + "</span></div>").join("");
  }
}

function renderPrefill(m) {
  $("pf-tps").textContent = fNum(agg.pf, 1);
  $("pf-tps-sub").textContent = "max " + fNum(agg.pfMax, 1) + " tok/s · window " + agg.n;
  $("ttft").textContent = agg.ttft !== null ? (agg.ttft / 1000).toFixed(2) : "—";
  $("ttft-sub").textContent = "max " + (agg.ttftMax > 0 ? (agg.ttftMax / 1000).toFixed(2) : "—") + " s · window " + agg.n;
  $("pf-sec").textContent = fNum(agg.pfSec, 2);
  $("pf-sec-sub").textContent = "max " + fSec(agg.pfSecMax) + " · derived";
  $("dec-tps").textContent = fNum(agg.dec, 1);
  $("dec-tps-sub").textContent = "max " + fNum(agg.decMax, 1) + " tok/s · window " + agg.n;
  $("pf-ledger").textContent = fNum(agg.pfSec, 2) + " / " + fNum(agg.pfSecMax, 2) + " s";
  $("ttft-ledger").textContent = (agg.ttft !== null ? (agg.ttft / 1000).toFixed(2) : "—") + " / " + (agg.ttftMax > 0 ? (agg.ttftMax / 1000).toFixed(2) : "—") + " s";
  $("dec-ledger").textContent = fNum(agg.decSec, 2) + " / " + fNum(agg.decSecMax, 2) + " s";
}

function renderRequests(m) {
  const rr = m.recent_requests || [];
  $("rq-requests").textContent = fmt(m.requests_total);
  $("rq-tokens").textContent = fmt(m.tokens_processed);
  $("rq-window").textContent = rr.length + " / 20";
  let cachedSum = 0, promptSum = 0;
  for (const r of rr) { cachedSum += r.cached_toks || 0; promptSum += r.prompt_toks || 0; }
  $("rq-cache-frac").textContent = promptSum > 0 ? (100 * cachedSum / promptSum).toFixed(0) + "%" : "—";

  if (ledgerPaused) return;
  let rows = rr;
  if (ledgerFilter !== "all") rows = rr.filter((r) => r.cache_mode === ledgerFilter);
  if (!ledgerSortDesc) rows = rows.slice().reverse();
  const sig = rr.length + ":" + ledgerFilter + ":" + ledgerSortDesc + ":" + (rr[0] ? rr[0].ts_ms : 0);
  $("ledger-count").textContent = rows.length + " shown";
  if (sig === lastLedgerSig) return;
  lastLedgerSig = sig;
  $("ledger-body").innerHTML = rows.map((r) => {
    const t = new Date(r.ts_ms || 0).toLocaleTimeString("en-US", { hour12: false });
    return "<tr><td>" + t + "</td>" +
      "<td>" + escapeHtml(String(r.protocol === undefined ? "" : r.protocol)) + "</td>" +
      '<td class="num">' + fmt(r.prompt_toks) + '</td><td class="num">' + fmt(r.cached_toks) + '</td><td class="num">' + fmt(r.gen_toks) + "</td>" +
      "<td>" + escapeHtml(String(r.cache_mode === undefined ? "" : r.cache_mode)) + "</td>" +
      '<td class="num">' + fNum(r.prefill_tps, 1) + '</td><td class="num">' + fNum(r.decode_tps, 1) + "</td>" +
      '<td class="num">' + (typeof r.ttft_ms === "number" && isFinite(r.ttft_ms) ? (r.ttft_ms / 1000).toFixed(2) : "—") + "</td></tr>";
  }).join("");
}

function renderHw(m) {
  const gpu = m.gpu || {};
  const gr = m.guardrails || {};
  const kp = m.kv_pager || {};
  const hasHw = !!gpu.nvml_ok;
  $("hw-none").hidden = hasHw;
  $("hw-cards").hidden = !hasHw;
  $("guardrails-panel").hidden = !gr.enabled;
  if (!hasHw) return;
  const mibToGib = (v) => (typeof v === "number" && isFinite(v)) ? (v / 1024).toFixed(1) : "n/a";

  $("hw-name").textContent = "GPU" + (gpu.nvml_ok ? "" : " (NVML off)");
  const tempEl = $("hw-temp");
  if (typeof gpu.temp_c === "number" && isFinite(gpu.temp_c)) {
    tempEl.textContent = "temp " + gpu.temp_c.toFixed(0) + "°C";
    tempEl.style.color = gpu.temp_c >= 90 ? "var(--error)" : gpu.temp_c >= 80 ? "var(--warn)" : "";
  } else {
    tempEl.textContent = "temp n/a";
    tempEl.style.color = "var(--dim)";
  }
  const tr = gpu.throttle_reasons || 0;
  $("hw-throttle").textContent = tr !== 0 ? "throttle bitmask " + tr : "throttle: none";
  $("hw-throttle").style.color = tr !== 0 ? "var(--warn)" : "";
  $("hw-clocks").textContent = "sm " + (gpu.sm_clock_mhz || 0) + " MHz · mem " + (gpu.mem_clock_mhz || 0) + " MHz";

  $("hw-power").textContent = (typeof gpu.power_w === "number" && isFinite(gpu.power_w)) ? gpu.power_w.toFixed(0) : "n/a";
  $("hw-pcie").textContent = "PCIe gen " + (gpu.pcie_gen || 0) + " · width " + (gpu.pcie_width || 0);

  const vTotal = gpu.vram_phys_total_mib || 0, vUsed = gpu.vram_phys_used_mib || 0;
  $("hw-vram").textContent = mibToGib(vUsed);
  $("hw-vram-max").textContent = mibToGib(vTotal);
  const vfrac = vTotal > 0 ? vUsed / vTotal : 0;
  const vbar = $("hw-vram-bar");
  vbar.style.width = Math.min(100, vfrac * 100).toFixed(1) + "%";
  vbar.className = vfrac > 0.9 ? "error" : vfrac > 0.7 ? "warn" : "";
  $("hw-vram-sub").textContent = mibToGib(gpu.vram_phys_free_mib) + " GiB free";

  const rAvail = gr.ram_avail_mib || 0, rTotal = gr.ram_total_mib || 0;
  const rUsed = Math.max(0, rTotal - rAvail);
  $("hw-ram").textContent = mibToGib(rUsed);
  $("hw-ram-max").textContent = mibToGib(rTotal);
  const rfrac = rTotal > 0 ? rUsed / rTotal : 0;
  const rbar = $("hw-ram-bar");
  rbar.style.width = Math.min(100, rfrac * 100).toFixed(1) + "%";
  rbar.className = rfrac > 0.9 ? "error" : rfrac > 0.7 ? "warn" : "";
  $("hw-ram-sub").textContent = mibToGib(rAvail) + " GiB avail · " + (gr.ram_state || "?");

  $("hw-kv").textContent = fmt(kp.vram_kv_pages) + " vram · " + fmt(kp.host_kv_pages) + " host · " + fmt(kp.nvme_kv_pages) + " nvme";
  $("hw-kv-sub").textContent = "KV bytes: " + mibToGib((kp.vram_kv_bytes || 0) / (1024 * 1024)) + " GiB vram";

  $("hw-cpu").textContent = (typeof gr.cpu_loadavg_1m === "number" ? gr.cpu_loadavg_1m.toFixed(2) : "n/a") + " load / " + (gr.cpu_phys_cores || 0) + " cores";
  $("hw-cpu-sub").textContent = (gr.cpu_threads_active || 0) + " threads active" + (gr.cpu_throttled ? " · throttled" : "");

  const stateChip = (id, st) => {
    const el = $(id);
    el.textContent = st || "?";
    el.className = "v " + (st === "hard" ? "bad" : st === "soft" ? "bad" : "good");
  };
  stateChip("gr-vram", gr.vram_state);
  stateChip("gr-ram", gr.ram_state);
  stateChip("gr-cpu", gr.cpu_state);
  $("gr-throttle").textContent = gr.cpu_throttled ? "yes" : "no";
  $("gr-throttle").className = "v " + (gr.cpu_throttled ? "bad" : "good");
}
)EXTDASH" R"EXTDASH(

function render(m) {
  lastMetrics = m;
  const status = m.status || "unknown";
  const pill = $("status-pill");
  const cudaBad = m.cuda_healthy === false;
  pill.className = "pill " + (cudaBad || status === "error" ? "error" : status === "awake" ? "ok" : "warn");
  $("status-text").textContent = cudaBad ? "CUDA ERROR" : status === "awake" ? "AWAKE" : status === "sleeping" ? "SLEEPING" : status === "error" ? "ERROR" : status.toUpperCase();
  $("model").textContent = m.model || "—";
  $("cuda-state").textContent = m.cuda_healthy === undefined ? "" : (m.cuda_healthy ? "cuda: healthy" : "cuda: UNHEALTHY");
  $("cuda-state").style.color = cudaBad ? "var(--error)" : "var(--dim)";

  updateAgg(m.recent_requests || []);

  const now = performance.now();
  if (prevTok !== null && typeof m.tokens_processed === "number" && m.tokens_processed >= prevTok && now > prevT) {
    lastTps = (m.tokens_processed - prevTok) / ((now - prevT) / 1000);
    if (lastTps > 0) { tpsHist.push(lastTps); if (tpsHist.length > 90) tpsHist.shift(); }
  }
  prevTok = m.tokens_processed; prevT = now;
  const rr0 = (m.recent_requests || [])[0] || null;
  const idle = (lastTps === null || lastTps === 0) && rr0 && rr0.decode_tps > 0;
  $("tps").textContent = !idle && lastTps !== null ? lastTps.toFixed(1) : (idle ? rr0.decode_tps.toFixed(1) : "—");
  if (idle) $("tps-range").textContent = "last req";
  else if (tpsHist.length) $("tps-range").textContent = "range " + Math.min(...tpsHist).toFixed(0) + "–" + Math.max(...tpsHist).toFixed(0) + " tok/s";
  drawSpark();

  $("pf-tps2").textContent = fNum(agg.pf, 1);
  $("pf-tps2-sub").textContent = agg.pf === null ? "no request yet" : "max " + fNum(agg.pfMax, 1) + " tok/s · window " + agg.n;
  if (agg.pf !== null) { pfHist.push(agg.pf); if (pfHist.length > 90) pfHist.shift(); }
  drawLineSpark("spark-pf-line", pfHist);
  const ttftS = agg.ttft !== null ? agg.ttft / 1000 : null;
  $("ttft2").textContent = ttftS === null ? "—" : ttftS.toFixed(2);
  $("ttft2-sub").textContent = ttftS === null ? "no request yet" : "max " + (agg.ttftMax > 0 ? (agg.ttftMax / 1000).toFixed(2) : "—") + " s";
  if (ttftS !== null) { ttftHist.push(ttftS); if (ttftHist.length > 90) ttftHist.shift(); }
  drawLineSpark("spark-ttft-line", ttftHist);

  $("requests").textContent = fmt(m.requests_total);
  $("tokens").textContent = fmt(m.tokens_processed);

  const rc = m.radix_prefix_cache || {};
  const cap = m.capabilities || {};
  const capPages = cap.kv_vram_cap_pages || 0;
  const pageTok = cap.kv_page_tokens || 1024;
  const ctxDenom = capPages > 0 ? capPages * pageTok : (m.max_ctx || 0);
  if (ctxDenom) {
    $("ctx-pos").textContent = fmt(m.current_pos);
    $("ctx-max").textContent = fmt(ctxDenom);
    const frac = m.current_pos / ctxDenom;
    const bar = $("ctx-bar");
    bar.style.width = Math.min(100, frac * 100).toFixed(1) + "%";
    bar.className = frac > 0.9 ? "error" : frac > 0.7 ? "warn" : "";
    $("ctx-sub").textContent = pct(frac) + (capPages > 0 ? " of KV VRAM cap" : " of max context");
  }
  $("kv-spill").textContent = fmt(m.kv_spill_pages);
  $("kv-spill").parentElement.querySelector(".value").style.color = m.kv_spill_pages > 0 ? "var(--warn)" : "";
  $("kv-pct").textContent = capPages > 0 ? (100 * m.kv_spill_pages / capPages).toFixed(1) + "% of VRAM KV cap" : "—";

  const kvFrac = ctxDenom > 0 ? m.current_pos / ctxDenom : 0;
  const spillFrac = capPages > 0 ? m.kv_spill_pages / capPages : 0;
  const diskFrac = (rc.disk_enabled && rc.disk_budget_mib > 0) ? rc.disk_mib / rc.disk_budget_mib : 0;
  const mpSet = (barId, valId, frac, text) => {
    const bar = $(barId);
    if (bar) { bar.style.width = Math.min(100, frac * 100).toFixed(1) + "%"; bar.className = frac > 0.9 ? "error" : frac > 0.7 ? "warn" : ""; }
    $(valId).textContent = text;
  };
  mpSet("mp-kv-bar", "mp-kv", kvFrac, fmt(m.current_pos) + " / " + fmt(ctxDenom) + " tok");
  mpSet("mp-spill-bar", "mp-spill", spillFrac, fmt(m.kv_spill_pages) + " pg" + (capPages > 0 ? " / " + fmt(capPages) : ""));
  mpSet("mp-disk-bar", "mp-disk", diskFrac, rc.disk_enabled ? ((rc.disk_mib !== undefined ? rc.disk_mib.toFixed(0) : "?") + " / " + (rc.disk_budget_mib !== undefined ? rc.disk_budget_mib.toFixed(0) : "?") + " MiB") : "off");

  const hr = m.prefix_cache_hit_ratio;
  setRing("ring-prefix", hr);
  $("prefix-hit").textContent = pct(hr);
  $("prefix-hm").textContent = fmt(rc.hits) + " / " + fmt(rc.misses);
  $("prefix-saved").textContent = fmt(rc.tokens_saved) + " tok";
  $("prefix-dedup").textContent = rc.dedup_saved_mib !== undefined ? rc.dedup_saved_mib.toFixed(0) + " MiB" : "—";
  $("prefix-diskhits").textContent = fmt(rc.disk_hits) + " / " + fmt(rc.disk_saves);
  $("prefix-evict").textContent = fmt(rc.evictions);
  $("prefix-disk").textContent = rc.disk_enabled
    ? (rc.disk_mib !== undefined ? rc.disk_mib.toFixed(0) : "?") + " / " + (rc.disk_budget_mib !== undefined ? rc.disk_budget_mib.toFixed(0) : "?") + " MiB"
    : "off";

  const ec = m.expert_cache || {};
  const ehr = ec.decode_hit_rate_pct !== undefined ? ec.decode_hit_rate_pct / 100 : null;
  setRing("ring-expert", ehr);
  $("expert-hit").textContent = pct(ehr);
  $("expert-hm").textContent = fmt(ec.hits) + " / " + fmt(ec.misses);
  $("expert-dec").textContent = fmt(ec.decode_hits) + " / " + fmt(ec.decode_misses);
  $("expert-dec-hr").textContent = ec.hit_rate_pct !== undefined ? ec.hit_rate_pct.toFixed(1) + "%" : "—";
  $("expert-slots").textContent = m.active_expert_slots !== undefined ? fmt(m.active_expert_slots) : "—";
  $("expert-pin").textContent = (m.host_pin_ratio !== undefined && m.host_pin_ratio !== null) ? pct(m.host_pin_ratio) : "—";

  const sp = m.speculative || {};
  $("spec-enabled").textContent = sp.enabled ? "enabled" : "disabled";
  $("spec-enabled").className = "v " + (sp.enabled ? "good" : "");
  $("spec-rounds").textContent = fmt(sp.rounds);
  $("spec-acc").textContent = fmt(sp.drafted) + " → " + fmt(sp.accepted);
  $("spec-rate").textContent = sp.drafted > 0 ? (100 * sp.accepted / sp.drafted).toFixed(1) + "%" : "—";
  $("spec-al").textContent = sp.avg_tokens_per_round !== undefined ? sp.avg_tokens_per_round.toFixed(2) : "—";
  $("spec-waste").textContent = sp.rounds > 0 ? ((sp.drafted - sp.accepted) / sp.rounds).toFixed(1) : "—";
  $("spec-bwins").textContent = fmt(sp.branch_b_wins);
  $("spec-grammar").textContent = fmt(sp.grammar_forced_tokens);

  evictDelta = 0; decodeMissRate = null;
  if (prevSnap) {
    const dph = (rc.hits || 0) - prevSnap.ph, dpm = (rc.misses || 0) - prevSnap.pm;
    $("prefix-win").textContent = (dph + dpm) > 0 ? (100 * dph / (dph + dpm)).toFixed(1) + "%" : "—";
    const deh = (ec.hits || 0) - prevSnap.eh, dem = (ec.misses || 0) - prevSnap.em;
    $("expert-win").textContent = (deh + dem) > 0 ? (100 * deh / (deh + dem)).toFixed(1) + "%" : "—";
    const sd = (sp.drafted || 0) - prevSnap.sd, sa = (sp.accepted || 0) - prevSnap.sa;
    $("spec-win").textContent = sd > 0 ? (100 * sa / sd).toFixed(1) + "%" : "—";
    evictDelta = (rc.evictions || 0) - prevSnap.ev;
    const ddh = (ec.decode_hits || 0) - (prevSnap.ddh || 0);
    const ddm = (ec.decode_misses || 0) - (prevSnap.ddm || 0);
    decodeMissRate = (ddh + ddm) > 0 ? ddm / (ddh + ddm) : null;
    const dSpill = (m.kv_spill_pages || 0) - prevSnap.spill;
    $("kv-sub").textContent = "Δ per poll: " + (dSpill >= 0 ? "+" + dSpill : String(dSpill)) + " pages";
  }
  prevSnap = { ph: rc.hits || 0, pm: rc.misses || 0, eh: ec.hits || 0, em: ec.misses || 0,
               sd: sp.drafted || 0, sa: sp.accepted || 0, ev: rc.evictions || 0, spill: m.kv_spill_pages || 0,
               ddh: ec.decode_hits || 0, ddm: ec.decode_misses || 0 };

  if (!$("tab-prefill").hidden) renderPrefill(m);
  if (!$("tab-requests").hidden) renderRequests(m);
  if (!$("tab-hw").hidden) renderHw(m);

  renderAlerts(m);
  lastOk = Date.now();
  $("updated").textContent = new Date().toLocaleTimeString();
  $("live").className = "live";
  $("live-text").textContent = "live";
}

function renderUnreachable(err) {
  const aborted = err && err.name === "AbortError";
  $("status-pill").className = "pill error";
  $("status-text").textContent = "UNREACHABLE";
  $("live").className = "live dead";
  $("live-text").textContent = "no data";
  const reason = aborted ? "no response within 4 s" : String(err && err.message ? err.message : err);
  $("alerts").innerHTML = '<div class="alert error"><span class="tag">ERR</span><span>Cannot reach /metrics: ' +
    escapeHtml(reason) + " — is the server still starting, or did it exit?</span></div>";
  $("updated").textContent = lastOk ? "last good " + new Date(lastOk).toLocaleTimeString() + " · failed " + new Date().toLocaleTimeString() : new Date().toLocaleTimeString();
}

async function tick() {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 4000);
  try {
    const res = await fetch("/metrics", { cache: "no-store", signal: ctrl.signal, headers: metricsHeaders() });
    if (res.status === 401) {
      stopPoll = true;
      showAuth(apiKey ? "Key rejected by the server (401). Re-enter the API key." : "This server requires an API key (--api-key-file). Enter it to load metrics.");
      return;
    }
    const body = await res.text();
    let m;
    try { m = JSON.parse(body); } catch (e) { m = { status: "error", error: "malformed /metrics payload" }; }
    if (!res.ok && m.status !== "error") m = Object.assign({ status: "error", error: "HTTP " + res.status }, m);
    render(m);
  } catch (err) {
    renderUnreachable(err);
  } finally {
    clearTimeout(timer);
    if (!stopPoll) pollTimer = setTimeout(tick, 1000);
    stopPoll = false;
  }
}
tick();
</script>
</body>
</html>
)EXTDASH";

}  // namespace extensa::server