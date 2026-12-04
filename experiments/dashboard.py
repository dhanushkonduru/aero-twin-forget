"""Render results/run_all.json as a single self-contained HTML report.

Run:  python -m experiments.dashboard
"""

from __future__ import annotations

import base64
import json
import os

RESULTS = "results"
OUT = f"{RESULTS}/dashboard.html"
SHORT = {"gradient_ascent": "Gradient Ascent",
         "gradient_difference": "Gradient Difference", "npo": "NPO"}


def img(path: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as fh:
        b64 = base64.b64encode(fh.read()).decode()
    return f'<img src="data:image/png;base64,{b64}" alt="">'


def main() -> None:
    with open(f"{RESULTS}/run_all.json") as fh:
        d = json.load(fh)

    e1, e2 = d["exp1"], d["exp2"]
    e345, e67 = d["exp3_4_5"], d["exp6_7"]
    sep_a, sep_b = d["exp8_primary"], d["exp8_entangled"]
    e9 = d.get("exp9_second_request", {})

    owner_rows = "".join(
        f"<tr><td>{o}</td><td class=n>{m['rmse']:.2f}</td>"
        f"<td class=n>{m['mae']:.2f}</td><td class=n>{m['n']}</td></tr>"
        for o, m in e1["per_owner"].items())

    def cell(v, good=None):
        if v is None:
            return '<td class="n dim">—</td>'
        cls = "n"
        if good is not None:
            cls += " good" if good else " bad"
        return f'<td class="{cls}">{v}</td>'

    sweep = ""
    for r in e345["rows"]:
        ok = r["accepted"]
        sweep += (
            f"<tr class='{'acc' if ok else ''}'>"
            f"<td>{SHORT.get(r['method'], r['method'])}</td>"
            f"<td class=n>{r['strength']}</td>"
            f"<td class=n>{r['forget_rmse']}</td>"
            f"<td class=n>{r['retain_rmse']}</td>"
            + cell(r["F"]) + cell(r["U"]) + cell(r["trust"])
            + cell(r["relearn_recovered"]) + cell(r["mia_auc"])
            + f"<td class='n {'good' if ok else 'bad'}'>"
              f"{'ACCEPTED' if ok else 'rejected'}</td></tr>")

    impact = "".join(
        f"<tr><td>{o}</td><td class=n>{v['before']:.2f}</td>"
        f"<td class=n>{v['after']:.2f}</td>"
        f"<td class='n {'bad' if v['delta'] > 3 else 'good'}'>"
        f"{v['delta']:+.2f}</td></tr>"
        for o, v in e67["per_owner_impact"].items())

    n_rejected = sum(1 for r in e345["rows"] if not r["accepted"])

    html = f"""<!doctype html><meta charset=utf-8>
<title>twin-forget results</title>
<style>
:root{{--navy:#16324F;--blue:#1F5F8B;--accent:#B3541E;--green:#1E6B45;
--gray:#5A6B7B;--rule:#C8D6E2;--light:#F2F6FA}}
*{{box-sizing:border-box}}
body{{font:14px/1.6 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
margin:0;padding:34px 26px 60px;color:#1a1a1a;background:#fff;
max-width:1020px;margin-inline:auto}}
h1{{color:var(--navy);font-size:26px;margin:0 0 4px}}
h2{{color:var(--navy);font-size:17px;margin:34px 0 10px;
padding-bottom:5px;border-bottom:2px solid var(--blue)}}
h3{{color:var(--blue);font-size:13.5px;margin:20px 0 6px}}
.sub{{color:var(--gray);margin:0 0 26px}}
table{{border-collapse:collapse;width:100%;margin:10px 0 6px;font-size:12.7px}}
th{{background:var(--navy);color:#fff;text-align:left;padding:7px 9px;
font-weight:600}}
td{{padding:6px 9px;border-bottom:1px solid var(--rule)}}
tr:nth-child(even) td{{background:var(--light)}}
tr.acc td{{background:#E3F1E9}}
.n{{text-align:right;font-variant-numeric:tabular-nums}}
.good{{color:var(--green);font-weight:600}}
.bad{{color:var(--accent);font-weight:600}}
.dim{{color:var(--gray)}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(168px,1fr));
gap:11px;margin:16px 0 6px}}
.card{{border:1px solid var(--rule);border-radius:7px;padding:12px 14px;
background:var(--light)}}
.card .v{{font-size:21px;font-weight:700;color:var(--navy);
font-variant-numeric:tabular-nums}}
.card .k{{font-size:11px;color:var(--gray);text-transform:uppercase;
letter-spacing:.4px;margin-top:2px}}
.note{{border-left:3px solid var(--accent);background:#FBEADF;padding:11px 14px;
border-radius:0 5px 5px 0;margin:14px 0;font-size:13px}}
.ok{{border-left-color:var(--green);background:#E3F1E9}}
.info{{border-left-color:var(--blue);background:#E4EEF6}}
img{{max-width:100%;border:1px solid var(--rule);border-radius:6px;
margin:8px 0 4px}}
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}
pre{{background:var(--navy);color:#e8eef4;padding:14px 16px;border-radius:7px;
overflow-x:auto;font-size:11.5px;line-height:1.5}}
@media(max-width:760px){{.grid2{{grid-template-columns:1fr}}}}
</style>

<h1>twin-forget — results</h1>
<p class=sub>Verification-gated selective unlearning for industrial digital
twins. NASA C-MAPSS multi-subset fleet. All figures generated from a single
seeded run.</p>

<div class=cards>
  <div class=card><div class=v>{e1['n_assets']}</div>
    <div class=k>assets in fleet</div></div>
  <div class=card><div class=v>{e1['n_windows']:,}</div>
    <div class=k>training windows</div></div>
  <div class=card><div class=v>{e1['fleet']['rmse']:.2f}</div>
    <div class=k>baseline fleet RMSE</div></div>
  <div class=card><div class=v>{e67['speedup']:.0f}&times;</div>
    <div class=k>faster than retraining</div></div>
  <div class=card><div class=v>{n_rejected}</div>
    <div class=k>models the gate refused</div></div>
</div>

<h2>1 &middot; Baseline model</h2>
<table><tr><th>Owner</th><th class=n>RMSE</th><th class=n>MAE</th>
<th class=n>windows</th></tr>{owner_rows}</table>
<p class=sub style="margin:4px 0 0">Trained in {e1['seconds']:.0f}s,
best epoch {e1['best_epoch']}.</p>

<h2>2 &middot; Oracle — what genuine deletion looks like</h2>
<div class=note><b>Target gap: {e2['target_gap']:+.2f} RMSE.</b>
Supplier B scores {e2['baseline_forget_rmse']:.2f} under the baseline that
trained on it, and {e2['forget_metrics']['rmse']:.2f} under an oracle
retrained from scratch without it. A successful unlearning procedure moves
the model from the first number to the second without damaging anyone else.
Retraining cost {e2['seconds']:.0f}s.</div>

<h2>3–5 &middot; Unlearning sweep, attacks and gate decisions</h2>
<table>
<tr><th>Procedure</th><th class=n>strength</th><th class=n>forget RMSE</th>
<th class=n>retain RMSE</th><th class=n>F</th><th class=n>U</th>
<th class=n>Trust</th><th class=n>relearn</th><th class=n>MIA</th>
<th class=n>gate</th></tr>{sweep}</table>
<p class=sub style="margin:4px 0 0">Oracle floor: relearn recovery
{e345['oracle_relearn']['recovered']:.2f}, MIA AUC {e345['oracle_mia']:.2f}.
Any candidate recovering far above the oracle hid the knowledge rather than
erasing it.</p>

<div class=grid2>
<div><h3>Forgetting vs utility</h3>{img(f'{RESULTS}/fig3_trust.png')}</div>
<div><h3>Residual membership signal</h3>{img(f'{RESULTS}/fig4_mia.png')}</div>
</div>
<h3>Relearning resistance — the decisive test</h3>
{img(f'{RESULTS}/fig5_relearn.png')}

<h2>6–7 &middot; End-to-end erasure cycle</h2>
<table><tr><th>Owner</th><th class=n>RMSE before</th><th class=n>after</th>
<th class=n>change</th></tr>{impact}</table>
{img(f'{RESULTS}/fig6_cycle.png')}

<div class="note ok"><b>Technical effect.</b> Selective removal took
{e67['unlearn_seconds']:.1f}s against {e67['retrain_seconds']:.0f}s to
retrain from initialisation — <b>{e67['speedup']:.0f}&times; faster</b> — and
the deployed model stayed in the inference path throughout, so condition
monitoring was never interrupted.</div>

<h2>9 &middot; A routine request at a lower governance tier</h2>
<p>Experiment 6 refused every candidate at SD3. A gate that only ever refuses
proves nothing, so the same pipeline was run for an SD1 withdrawal, where the
standard is strong suppression rather than attack-proof erasure.</p>
<table><tr><th>Procedure</th><th class=n>strength</th><th class=n>F</th>
<th class=n>U</th><th class=n>Trust</th><th class=n>relearn</th>
<th class=n>MIA</th><th class=n>gate</th></tr>{"".join(
  f"<tr class=\'{'acc' if r['accepted'] else ''}\'><td>NPO</td>"
  f"<td class=n>{r['strength']}</td><td class=n>{r['F']}</td>"
  f"<td class=n>{r['U']}</td><td class=n>{r['trust']}</td>"
  f"<td class=n>{r['relearn_recovered']}</td><td class=n>{r['mia_auc']}</td>"
  f"<td class='n {'good' if r['accepted'] else 'bad'}'>"
  f"{'ACCEPTED' if r['accepted'] else 'rejected'}</td></tr>"
  for r in e9.get("rows", []))}</table>
<div class="note ok"><b>Accepted.</b> The same machinery that refused the SD3
request releases this one, because the acceptance standard is set by the
governance tier of the withdrawn data rather than fixed globally. That is a
legal classification selecting a numerical threshold.</div>

<h2>8 &middot; Separability — when erasure is impossible</h2>
{img(f'{RESULTS}/fig7_separability.png')}
<div class="note info">
<b>Physically grounded partition</b> (owners supply different fault modes):
separability {sep_a['separability']:.3f} &rarr;
<b>{'feasible' if sep_a['feasible'] else 'refused'}</b>.<br>
<b>Arbitrary unit ranges</b> (owners supply identical equipment):
separability {sep_b['separability']:.3f} &rarr;
<b>{'feasible' if sep_b['feasible'] else 'refused'}</b>.<br><br>
The second case is the boundary of the method. Where two owners' equipment is
physically indistinguishable, the model has learned one pattern supported by
both and no parameter update can separate them. The system detects this
before attempting removal and says so, rather than producing a model that
appears compliant and is not.</div>

<h2>Certificate of erasure</h2>
<pre>{open(f'{RESULTS}/compliance_record.txt').read()
      if os.path.exists(f'{RESULTS}/compliance_record.txt')
      else 'see results/compliance_record.json'}</pre>
"""
    with open(OUT, "w") as fh:
        fh.write(html)
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()
