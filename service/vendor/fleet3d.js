/* Three-engine comparison view.
 *
 * Lays out N independent Engine3D instances side by side. Each keeps its own
 * camera, its own selection and its own callouts, so rotating or selecting in
 * one panel does not touch the others.
 *
 * Kept separate from engine3d.js on purpose: that file owns the geometry and
 * the single-engine behaviour, this one owns only layout and orchestration.
 */

import { Engine3D, STAGES } from './engine3d.js';

const OWNER_COLOUR = {
  'Supplier A': '#3E9BD8', 'Supplier B': '#E8A33D',
  'Supplier C': '#2BB3A3', 'Plant-owned': '#9B7BD4',
};

export class EngineFleet3D {
  /* host: container element. api: async (path) => json. slots: how many. */
  constructor(host, api, slots = 3) {
    this.host = host;
    this.api = api;
    this.panels = [];
    host.innerHTML = '';
    host.className = 'fleet3d';

    for (let i = 0; i < slots; i++) {
      const panel = document.createElement('section');
      panel.className = 'f3-panel';
      panel.innerHTML = `
        <header class="f3-head">
          <select class="f3-pick"></select>
        </header>
        <div class="f3-meta">
          <span class="f3-owner">&mdash;</span>
          <span class="f3-rul">&mdash;</span>
          <span class="f3-health">&mdash;</span>
        </div>
        <div class="f3-stage"></div>
        <div class="f3-chips"></div>
        <div class="f3-sensors"><p class="f3-hint">Click a component</p></div>`;
      host.appendChild(panel);

      const view = new Engine3D(panel.querySelector('.f3-stage'),
                                { compact: true });
      const rec = { panel, view, data: null,
                    pick: panel.querySelector('.f3-pick') };
      view.onSelect = (stage, sensors) => this.renderSensors(rec, stage,
                                                             sensors);
      rec.pick.onchange = () => this.load(rec, Number(rec.pick.value));
      this.panels.push(rec);
    }
  }

  /* Default choice: one engine from each of the first three owners, taking
   * the median-health unit so the panels are representative rather than
   * cherry-picked. */
  async init() {
    const { twins } = await this.api('/twin/all');
    this.twins = twins;
    const byOwner = {};
    twins.forEach(t => (byOwner[t.owner] ||= []).push(t));

    const opts = twins.map(t =>
      `<option value="${t.id}">${t.id} · ${t.owner}</option>`).join('');
    const owners = Object.keys(byOwner);

    for (let i = 0; i < this.panels.length; i++) {
      const rec = this.panels[i];
      rec.pick.innerHTML = opts;
      const pool = byOwner[owners[i % owners.length]] || twins;
      const sorted = pool.slice().sort((a, b) => a.health - b.health);
      const chosen = sorted[Math.floor(sorted.length / 2)];
      rec.pick.value = chosen.id;
      await this.load(rec, chosen.id);
    }
  }

  async load(rec, id) {
    const d = await this.api(`/twin/${id}/engine`);
    rec.data = d;
    const p = rec.panel;
    const col = OWNER_COLOUR[d.owner] || '#8FA6BC';
    const ow = p.querySelector('.f3-owner');
    ow.textContent = `${d.owner} · ${d.group}`;
    ow.style.background = col;
    ow.style.color = '#08192A';
    p.querySelector('.f3-rul').textContent =
      d.rul_predicted != null ? `${d.rul_predicted} cyc left` : 'no model';
    p.querySelector('.f3-health').textContent =
      `${(d.health * 100).toFixed(0)}% health`;
    rec.view.load(d);
    this.renderChips(rec, null);
    this.renderSensors(rec, null, []);
  }

  renderChips(rec, sel) {
    const el = rec.panel.querySelector('.f3-chips');
    el.innerHTML = STAGES.map(st =>
      `<span class="chip${sel === st.id ? ' on' : ''}" data-s="${st.id}">` +
      `${st.label}</span>`).join('');
    el.querySelectorAll('.chip').forEach(c => {
      c.onclick = () => {
        const id = c.dataset.s;
        rec.view.select(rec.view.selected === id ? null : id);
      };
    });
  }

  renderSensors(rec, stage, sensors) {
    this.renderChips(rec, stage);
    const el = rec.panel.querySelector('.f3-sensors');
    if (!stage) {
      el.innerHTML = '<p class="f3-hint">Click a component</p>';
      return;
    }
    const st = STAGES.find(v => v.id === stage);
    el.innerHTML =
      `<h5>${st.label} · ${sensors.length}</h5>` +
      (sensors.length
        ? sensors.slice()
            .sort((a, b) => Math.abs(b.influence) - Math.abs(a.influence))
            .slice(0, 6)
            .map(s => `<div class="f3-row"><em>${s.label}</em>` +
                      `<b>${s.value >= 0 ? '+' : ''}${s.value}</b></div>`)
            .join('')
        : '<p class="f3-hint">No sensors here</p>');
  }

  dispose() {
    this.panels.forEach(p => p.view.dispose());
    this.host.innerHTML = '';
  }
}
