import { useEffect, useState } from 'react'
import { ago, api, clock } from './api.js'

export function AskBar({ onAnswer }) {
  const [q, setQ] = useState('')
  const [busy, setBusy] = useState(false)
  const [answer, setAnswer] = useState(null)
  const examples = ['Where are my keys?', "What's on the study table?", 'What moved in the last hour?', "What's missing?"]

  const ask = async (text) => {
    const t = (text ?? q).trim()
    if (!t) return
    setQ(t)
    setBusy(true)
    try {
      const res = await api.query(t)
      setAnswer(res)
      onAnswer?.(res)
    } catch (e) {
      setAnswer({ answer: `The question couldn't be answered: ${e.message}`, error: true })
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="ask" aria-label="Ask about your things">
      <form onSubmit={(e) => { e.preventDefault(); ask() }}>
        <label htmlFor="q" className="sr-only">Ask where something is</label>
        <input
          id="q"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder="Where did I leave my wallet?"
          autoComplete="off"
        />
        <button type="submit" disabled={busy}>{busy ? 'Looking…' : 'Ask'}</button>
      </form>
      {answer ? (
        <p className={`answer ${answer.error ? 'err' : ''}`} aria-live="polite">{answer.answer}</p>
      ) : (
        <p className="examples">
          Try{' '}
          {examples.map((ex, i) => (
            <span key={ex}>
              <button type="button" className="link" onClick={() => ask(ex)}>{ex}</button>
              {i < examples.length - 1 ? ', ' : ''}
            </span>
          ))}
        </p>
      )}
    </section>
  )
}

export function ObjectList({ objects, selectedId, onSelect }) {
  if (!objects?.length) {
    return <p className="empty">Nothing registered yet. Add an object below, or register one from the live view.</p>
  }
  const sorted = [...objects].sort((a, b) => (b.last_seen ?? 0) - (a.last_seen ?? 0))
  return (
    <ul className="objects">
      {sorted.map((o) => (
        <li key={o.id}>
          <button
            className={`obj ${o.id === selectedId ? 'sel' : ''}`}
            onClick={() => onSelect(o.id)}
            aria-pressed={o.id === selectedId}
          >
            <span className="swatch" style={{ background: o.color }} />
            <span className="obj-name">{o.name}</span>
            <span className="obj-where">
              {o.status === 'missing' ? <em className="missing-tag">Missing</em> : null}
              {o.zone ?? (o.last_seen ? 'Outside zones' : 'Not seen yet')}
            </span>
            <span className="obj-when">{o.last_seen ? `${clock(o.last_seen)}, ${ago(o.last_seen)}` : ''}</span>
            <span className="conf" title={`Confidence ${Math.round(o.confidence * 100)}%`}>
              <span style={{ width: `${Math.round(o.confidence * 100)}%` }} />
            </span>
          </button>
        </li>
      ))}
    </ul>
  )
}

const EVENT_TEXT = {
  first_seen: (e) => `First seen on ${e.to_zone ?? 'an unmapped spot'}`,
  moved: (e) =>
    e.from_zone === e.to_zone
      ? `Shifted ${Math.round(e.distance_cm)} cm on ${e.to_zone}`
      : `Moved from ${e.from_zone ?? '?'} to ${e.to_zone ?? '?'}`,
  missing: (e) => `Went out of view on ${e.from_zone ?? '?'}`,
  reappeared: (e) => `Seen again on ${e.to_zone ?? '?'}`,
}

export function ObjectDetail({ object, onSearch, onDeleted }) {
  const [hist, setHist] = useState(null)
  const [search, setSearch] = useState(null)
  const [snapKey, setSnapKey] = useState(0)
  const [snapOk, setSnapOk] = useState(true)

  useEffect(() => {
    if (!object) return
    let alive = true
    const load = async () => {
      try {
        const [h, s] = await Promise.all([api.history(object.id), api.search(object.id)])
        if (!alive) return
        setHist(h)
        setSearch(s)
        onSearch?.(object.status === 'missing' || !object.last_seen ? s : null)
      } catch {
        /* object may have been deleted */
      }
    }
    load()
    const id = setInterval(() => { load(); setSnapKey((k) => k + 1) }, 4000)
    return () => { alive = false; clearInterval(id) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [object?.id, object?.status, object?.last_seen])

  if (!object) return <p className="empty">Select an object to see its timeline and last snapshot.</p>

  const events = hist?.events ?? []
  return (
    <div className="detail">
      <header className="detail-head">
        <span className="swatch lg" style={{ background: object.color }} />
        <div>
          <h3>{object.name}</h3>
          <p className="sub">
            Detected as “{object.class_name}”
            {object.source === 'simulation' && <span className="sim-flag">Simulated</span>}
          </p>
        </div>
        <button
          className="quiet danger"
          onClick={async () => {
            if (window.confirm(`Forget ${object.name} and its whole history?`)) {
              await api.deleteObject(object.id)
              onDeleted?.()
            }
          }}
        >
          Forget object
        </button>
      </header>

      <div className="detail-grid">
        <div className="snap">
          {snapOk && object.has_snapshot ? (
            <img
              src={`/api/objects/${object.id}/snapshot?k=${snapKey}`}
              alt={`Last recorded location of ${object.name}`}
              onError={() => setSnapOk(false)}
            />
          ) : (
            <div className="snap-empty">No snapshot yet. One is saved each time the object settles somewhere new.</div>
          )}
        </div>

        <div>
          <h4>Where to look</h4>
          {search?.length ? (
            <ol className="search">
              {search.slice(0, 4).map((s) => (
                <li key={s.zone}>
                  <span className="z">{s.zone}</span>
                  <span className="bar"><span style={{ width: `${s.probability * 100}%` }} /></span>
                  <span className="p">{Math.round(s.probability * 100)}%</span>
                  {s.reasons.length > 0 && <span className="why">{s.reasons.join('; ')}</span>}
                </li>
              ))}
            </ol>
          ) : <p className="empty">No zones defined.</p>}
        </div>
      </div>

      <h4>Movement timeline</h4>
      {events.length ? (
        <ol className="timeline">
          {events.slice(0, 12).map((e) => (
            <li key={e.id} className={`ev ${e.type}`}>
              <time>{clock(e.ts)}</time>
              <span>{EVENT_TEXT[e.type]?.(e) ?? e.type}</span>
              {e.confidence != null && <span className="ev-conf">{Math.round(e.confidence * 100)}%</span>}
            </li>
          ))}
        </ol>
      ) : <p className="empty">No movements recorded yet.</p>}
    </div>
  )
}

export function LiveFeed({ status, onRegistered }) {
  const [tracks, setTracks] = useState([])
  const [form, setForm] = useState(null) // { track_id, name }
  const [msg, setMsg] = useState(null)

  useEffect(() => {
    const id = setInterval(() => api.tracks().then(setTracks).catch(() => {}), 1500)
    return () => clearInterval(id)
  }, [])

  const unregistered = tracks.filter((t) => t.confirmed && t.object_id == null)
  const sim = status?.mode === 'simulation'

  return (
    <div className="feed">
      <div className={`frame ${sim ? 'is-sim' : ''}`}>
        {status?.error && !status.running ? null : (
          <img key={status?.mode} src={`/api/stream.mjpg?mode=${status?.mode}`} alt={sim ? 'Simulated camera view' : 'Live camera view'} />
        )}
        {status?.error && <p className="frame-err">{status.error}</p>}
      </div>
      {unregistered.length > 0 && (
        <div className="unreg">
          <p>Seen but not registered:</p>
          <ul>
            {unregistered.map((t) => (
              <li key={t.track_id}>
                {form?.track_id === t.track_id ? (
                  <form
                    onSubmit={async (e) => {
                      e.preventDefault()
                      try {
                        await api.registerTrack({ track_id: t.track_id, name: form.name })
                        setMsg(`Registered ${form.name}.`)
                        setForm(null)
                        onRegistered?.()
                      } catch (err) {
                        setMsg(err.message)
                      }
                    }}
                  >
                    <input autoFocus value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })}
                      aria-label="Name for this object" />
                    <button type="submit" disabled={!form.name.trim()}>Register</button>
                    <button type="button" className="quiet" onClick={() => setForm(null)}>Cancel</button>
                  </form>
                ) : (
                  <button className="quiet" onClick={() => setForm({ track_id: t.track_id, name: '' })}>
                    #{t.track_id} {t.class_name} ({Math.round(t.confidence * 100)}%), name it
                  </button>
                )}
              </li>
            ))}
          </ul>
        </div>
      )}
      {msg && <p className="note" role="status">{msg}</p>}
    </div>
  )
}

export function Stats({ status }) {
  if (!status) return null
  const lat = status.latency_ms ?? {}
  const total = Object.values(lat).reduce((a, b) => a + b, 0) || 1
  const stageNames = { capture: 'Capture', detect: 'Detect', features: 'Re-ID features', track: 'Track', memory: 'Memory', render: 'Render' }
  const cal = status.calibration ?? {}
  return (
    <div className="stats">
      <dl className="kv">
        <div><dt>Frame rate</dt><dd>{status.fps?.toFixed(1)} <small>/ {status.target_fps} fps</small></dd></div>
        <div><dt>Detections</dt><dd>{status.detections}</dd></div>
        <div><dt>Tracks</dt><dd>{status.confirmed_tracks} <small>confirmed of {status.active_tracks}</small></dd></div>
        <div><dt>Pipeline</dt><dd>{status.total_latency_ms?.toFixed(1)} <small>ms per frame</small></dd></div>
      </dl>
      <div className="lat" aria-label="Time per pipeline stage">
        {Object.entries(lat).map(([k, v]) => (
          <span key={k} className={`seg s-${k}`} style={{ flexGrow: Math.max(v / total, 0.02) }} title={`${stageNames[k]}: ${v.toFixed(2)} ms`} />
        ))}
      </div>
      <ul className="lat-legend">
        {Object.entries(lat).map(([k, v]) => (
          <li key={k}><i className={`s-${k}`} />{stageNames[k]} {v.toFixed(1)} ms</li>
        ))}
      </ul>
      <dl className="kv small">
        <div><dt>Room mapping</dt><dd>{cal.mapping === 'homography' ? `Homography (${cal.method})` : 'Linear, not calibrated'}</dd></div>
        {cal.ground_truth_error_cm != null && (
          <div><dt>Calibration error vs truth</dt><dd>{cal.ground_truth_error_cm} cm</dd></div>
        )}
        <div><dt>Detector</dt><dd>{status.detector?.name}{status.detector?.model ? ` (${status.detector.model})` : ''}</dd></div>
        <div><dt>Stored</dt><dd>{status.db?.sightings} sightings, {status.db?.events} events</dd></div>
      </dl>
    </div>
  )
}

export function RecentEvents({ events }) {
  if (!events?.length) return <p className="empty">No changes yet.</p>
  return (
    <ol className="timeline compact">
      {events.slice(0, 8).map((e) => (
        <li key={e.id} className={`ev ${e.type}`}>
          <time>{clock(e.ts)}</time>
          <span><b>{e.object_name}</b> {(EVENT_TEXT[e.type]?.(e) ?? e.type).replace(/^./, (c) => c.toLowerCase())}</span>
        </li>
      ))}
    </ol>
  )
}

export function AddObject({ onAdded }) {
  const [o, setO] = useState({ name: '', class_name: '', color: '#2f5bea' })
  const [msg, setMsg] = useState(null)
  return (
    <form
      className="add"
      onSubmit={async (e) => {
        e.preventDefault()
        try {
          await api.createObject({ ...o, aliases: [] })
          setMsg(`Added ${o.name}. It will be matched by class until its appearance is learned.`)
          setO({ name: '', class_name: '', color: o.color })
          onAdded?.()
        } catch (err) {
          setMsg(err.message)
        }
      }}
    >
      <label>Name<input value={o.name} onChange={(e) => setO({ ...o, name: e.target.value })} placeholder="Car keys" required /></label>
      <label>Detector class<input value={o.class_name} onChange={(e) => setO({ ...o, class_name: e.target.value })} placeholder="keys" required /></label>
      <label className="color">Colour<input type="color" value={o.color} onChange={(e) => setO({ ...o, color: e.target.value })} /></label>
      <button type="submit">Add object</button>
      {msg && <p className="note" role="status">{msg}</p>}
    </form>
  )
}
