import { useEffect, useMemo, useRef, useState } from 'react'
import './DrugPrediction.css'

// Prediction server (separate Render service). Set VITE_PREDICTION_API in Vercel / .env.local
const API = (import.meta.env.VITE_PREDICTION_API || 'http://localhost:8001').replace(/\/$/, '')

const GENES = ['BAX', 'TP53', 'GSK3B', 'CDKN1A', 'MAPK8', 'PTEN', 'TGM3', 'CAS9', 'RB1', 'ABCG2', 'CXCL8', 'CXCL12',
  'SLC7A5', 'CDK2', 'STAT3', 'JUN', 'AURKA', 'XPC', 'CCR5', 'MSH2', 'SLC10A1', 'AXL', 'VEGFA', 'IL-6']
const ALIAS = { TGM2: 'TGM3', TPF53: 'TP53', IL6: 'IL-6' }
const norm = s => { const u = String(s ?? '').trim().toUpperCase().replace(/-5$/, ''); return ALIAS[u] || u }
const ordinal = n => ['', '1st', '2nd', '3rd', '4th', '5th'][n] || `${n}th`

let xlsxLib = null
const loadXlsx = async () =>
  xlsxLib || (xlsxLib = await import(/* @vite-ignore */ 'https://cdn.sheetjs.com/xlsx-0.20.3/package/xlsx.mjs'))

async function predict(patients) {
  const r = await fetch(`${API}/api/predict`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ patients }),
  })
  const j = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error(j.error || `Prediction failed (${r.status})`)
  return j
}

function rank(drugs) {
  const s = [...drugs].sort((a, b) => b.positive - a.positive)
  let r = 0, last = null
  return s.map(d => { if (d.positive !== last) { r += 1; last = d.positive } return { ...d, rank: r } })
}

/* ---------- Manual entry ---------- */
function Manual({ onRun, busy }) {
  const [pid, setPid] = useState('')
  const [vals, setVals] = useState({})
  const filled = GENES.filter(g => vals[g] !== undefined && vals[g] !== '').length
  const run = () => onRun([{ id: pid || 'Patient 1', values: Object.fromEntries(Object.entries(vals).filter(([, v]) => v !== '')) }])
  return (
    <div className="card">
      <div className="dp-field" style={{ maxWidth: 260 }}>
        <label>Patient ID</label>
        <input placeholder="e.g. HNC061" value={pid} onChange={e => setPid(e.target.value)} />
      </div>
      <div className="dp-genes">
        {GENES.map(g => (
          <div className="dp-field" key={g}>
            <label>{g}</label>
            <input type="number" step="any" placeholder="Ct" value={vals[g] ?? ''} onChange={e => setVals({ ...vals, [g]: e.target.value })} />
          </div>
        ))}
      </div>
      <div className="dp-actions">
        <button className="btn primary" disabled={busy || !filled} onClick={run}>{busy ? 'Analysing…' : 'Analyse'}</button>
        <button className="btn" onClick={() => { setVals({}); setPid('') }}>Clear</button>
        <span className="muted small dp-count">{filled} of {GENES.length} entered</span>
      </div>
    </div>
  )
}

/* ---------- File upload ---------- */
function Upload({ onRun, busy }) {
  const [hover, setHover] = useState(false)
  const [parsed, setParsed] = useState(null)
  const [err, setErr] = useState('')
  const input = useRef()
  const known = useMemo(() => new Set(GENES.map(g => g.toUpperCase())), [])

  const read = async file => {
    setErr(''); setParsed(null)
    try {
      const XLSX = await loadXlsx()
      const wb = XLSX.read(await file.arrayBuffer(), { type: 'array' })
      const rows = XLSX.utils.sheet_to_json(wb.Sheets[wb.SheetNames[0]], { header: 1, raw: true, defval: null })
      const hi = rows.findIndex(r => r.some(c => known.has(norm(c))))
      if (hi < 0) throw new Error('No gene columns were found in this file.')
      const head = rows[hi].map(norm)
      let idc = head.findIndex(h => ['ID', 'PATIENT', 'PATIENT ID', 'SAMPLE', 'SAMPLE ID'].includes(h))
      if (idc < 0) idc = 0
      const gc = head.map((h, i) => (known.has(h) ? i : -1)).filter(i => i >= 0)
      const patients = rows.slice(hi + 1).filter(r => r.some(c => c !== null && c !== ''))
        .map((r, k) => ({ id: String(r[idc] ?? `Patient ${k + 1}`),
          values: Object.fromEntries(gc.map(i => [head[i], r[i]]).filter(([, v]) => v !== null && v !== '')) }))
      setParsed({ name: file.name, patients, found: gc.length })
    } catch (e) { setErr(e.message) }
  }

  return (
    <div className="card">
      {err && <div className="dp-alert err">{err}</div>}
      <div className={`dp-drop ${hover ? 'hover' : ''}`} onClick={() => input.current.click()}
        onDragOver={e => { e.preventDefault(); setHover(true) }} onDragLeave={() => setHover(false)}
        onDrop={e => { e.preventDefault(); setHover(false); e.dataTransfer.files[0] && read(e.dataTransfer.files[0]) }}>
        <div className="dp-icon">⇪</div>
        <b>Drop an Excel or CSV file</b>
        <div className="muted small">or click to browse</div>
        <input ref={input} type="file" accept=".xlsx,.xls,.csv" hidden onChange={e => e.target.files[0] && read(e.target.files[0])} />
      </div>
      {parsed && (
        <div className="dp-file">
          <div style={{ flex: 1 }}><b>{parsed.name}</b>
            <div className="muted small">{parsed.patients.length} patient{parsed.patients.length === 1 ? '' : 's'} · {parsed.found} of {GENES.length} genes</div></div>
          <button className="btn primary" disabled={busy || !parsed.patients.length} onClick={() => onRun(parsed.patients)}>
            {busy ? 'Analysing…' : 'Analyse'}</button>
        </div>
      )}
    </div>
  )
}

/* ---------- Results ---------- */
function DrugCard({ d, total, tied }) {
  const good = d.genes.filter(g => g.status === 'responding')
  const bad = d.genes.filter(g => g.status === 'opposing')
  const chip = (g, c) => (
    <span key={g.gene} className={`dp-chip ${c}`} title={`Fold change ${g.fold_change.toFixed(2)}`}>
      {g.gene}<i>{g.fold_change > 1 ? '▲' : '▼'}</i></span>
  )
  return (
    <div className="card dp-drug">
      <div className={`dp-badge ${d.rank === 1 ? 'first' : ''}`}>{d.rank}</div>
      <div>
        <div className="dp-dtop">
          <h3>{d.drug}</h3>
          {tied.length > 0 && <span className="dp-tag">Same response as {tied.join(', ')}</span>}
          <span className="dp-score"><b>{d.positive}</b> / {total} responding</span>
        </div>
        <div className="dp-meter">
          <div className="g" style={{ width: `${(d.positive / total) * 100}%` }} />
          <div className="b" style={{ width: `${(d.opposing / total) * 100}%` }} />
        </div>
        <div className="dp-cols">
          <div><h4 className="good">Responding · {good.length}</h4>
            <div className="dp-chips">{good.length ? good.map(g => chip(g, 'good')) : <span className="muted small">None</span>}</div></div>
          <div><h4 className="bad">Opposing · {bad.length}</h4>
            <div className="dp-chips">{bad.length ? bad.map(g => chip(g, 'bad')) : <span className="muted small">None</span>}</div></div>
        </div>
      </div>
    </div>
  )
}

function Patient({ r }) {
  const ranked = rank(r.drugs)
  const groups = ranked.reduce((a, d) => {
    const l = a[a.length - 1]
    l && l.rank === d.rank ? l.drugs.push(d.drug) : a.push({ rank: d.rank, drugs: [d.drug], n: d.positive })
    return a
  }, [])
  return (
    <div className="grid">
      <div className="dp-ranking">
        {groups.map(g => (
          <div key={g.rank} className={`dp-rk ${g.rank === 1 ? 'first' : ''}`}>
            <div className="pos">{ordinal(g.rank)}{g.drugs.length > 1 ? ' · same response' : ''}</div>
            <div className="names">{g.drugs.join(' · ')}</div>
            <div className="muted small">{g.n} of {r.total_genes} genes</div>
          </div>
        ))}
      </div>
      {ranked.map(d => (
        <DrugCard key={d.drug} d={d} total={r.total_genes}
          tied={ranked.filter(x => x.rank === d.rank && x.drug !== d.drug).map(x => x.drug)} />
      ))}
    </div>
  )
}

function exportCsv(results) {
  const rows = [['patient', 'rank', 'drug', 'responding', 'responding_genes', 'opposing_genes']]
  results.forEach(r => rank(r.drugs).forEach(d => rows.push([r.id, d.rank, d.drug, d.positive,
    `"${d.genes.filter(g => g.status === 'responding').map(g => g.gene).join('; ')}"`,
    `"${d.genes.filter(g => g.status === 'opposing').map(g => g.gene).join('; ')}"`])))
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([rows.map(x => x.join(',')).join('\n')], { type: 'text/csv' }))
  a.download = 'drug_ranking.csv'; a.click()
}

function Results({ data }) {
  const [i, setI] = useState(0)
  useEffect(() => setI(0), [data])
  const res = data.results
  if (!res.length) return data.warnings.length ? <div className="dp-alert warn">{data.warnings.join(' · ')}</div> : null
  return (
    <div>
      <div className="dp-res-head">
        <h2>Drug ranking{res.length === 1 ? ` · ${res[0].id}` : ''}</h2>
        <button className="btn" onClick={() => exportCsv(res)}>Export CSV</button>
      </div>
      {data.warnings.length > 0 && <div className="dp-alert warn">{data.warnings.map(w => <div key={w}>{w}</div>)}</div>}
      {res.length > 1 && (
        <div className="dp-patients">
          {res.map((r, k) => <button key={r.id + k} className={k === i ? 'on' : ''} onClick={() => setI(k)}>{r.id}</button>)}
        </div>
      )}
      <Patient r={res[i]} />
    </div>
  )
}

/* ---------- Tab ---------- */
export default function DrugPrediction() {
  const [mode, setMode] = useState('manual')
  const [busy, setBusy] = useState(false)
  const [slow, setSlow] = useState(false)
  const [err, setErr] = useState('')
  const [data, setData] = useState(null)

  useEffect(() => { fetch(`${API}/health`).catch(() => {}) }, [])   // wakes the server early

  const run = async patients => {
    setBusy(true); setErr(''); setSlow(false)
    const t = setTimeout(() => setSlow(true), 4000)
    try { setData(await predict(patients)) } catch (e) { setErr(e.message === 'Failed to fetch' ? 'Could not reach the prediction server.' : e.message) }
    clearTimeout(t); setBusy(false); setSlow(false)
  }

  return (
    <div>
      <div className="dp-seg">
        <button className={mode === 'manual' ? 'on' : ''} onClick={() => setMode('manual')}>Manual entry</button>
        <button className={mode === 'upload' ? 'on' : ''} onClick={() => setMode('upload')}>Upload file</button>
      </div>
      {err && <div className="dp-alert err">{err}</div>}
      {busy && slow && <div className="dp-alert warn">Starting the prediction server — this can take up to a minute the first time.</div>}
      <div style={{ display: mode === 'manual' ? 'block' : 'none' }}><Manual onRun={run} busy={busy} /></div>
      <div style={{ display: mode === 'upload' ? 'block' : 'none' }}><Upload onRun={run} busy={busy} /></div>
      {data && <Results data={data} />}
    </div>
  )
}
