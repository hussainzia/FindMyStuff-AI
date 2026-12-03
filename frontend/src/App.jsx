import { useState } from 'react'
import { api } from './api.js'
import { usePoll, useTheme } from './hooks.js'
import RoomMap from './RoomMap.jsx'
import { AddObject, AskBar, LiveFeed, ObjectDetail, ObjectList, RecentEvents, Stats } from './Panels.jsx'

function SimControls({ simObjects, zones, refresh, setNote }) {
  const [name, setName] = useState('')
  const [zone, setZone] = useState('')
  const act = async (fn, done) => {
    try {
      await fn()
      setNote(done)
      refresh()
    } catch (e) {
      setNote(e.message)
    }
  }
  const current = name || simObjects?.[0]?.name || ''
  return (
    <div className="simctl">
      <label>
        Object
        <select value={current} onChange={(e) => setName(e.target.value)}>
          {simObjects?.map((o) => <option key={o.name}>{o.name}</option>)}
        </select>
      </label>
      <label>
        Put it on
        <select value={zone} onChange={(e) => setZone(e.target.value)}>
          <option value="">Choose a place</option>
          {zones.map((z) => <option key={z.name}>{z.name}</option>)}
        </select>
      </label>
      <button disabled={!zone} onClick={() => act(() => api.simMove({ name: current, zone }), `Moving ${current} to ${zone}.`)}>
        Move
      </button>
      <span className="sep" />
      <button className="quiet" onClick={() => act(() => api.simShuffle(2), 'Moved two random objects.')}>Shuffle two objects</button>
      <button className="quiet" onClick={() => act(() => api.simReset(), 'Room reset to its starting layout.')}>Reset room</button>
    </div>
  )
}

export default function App() {
  const [theme, toggleTheme] = useTheme()
  const [selectedId, setSelectedId] = useState(null)
  const [search, setSearch] = useState(null)
  const [note, setNote] = useState(null)

  const [status, statusErr] = usePoll(api.status, 1500)
  const [objects, , refreshObjects] = usePoll(api.objects, 1500)
  const [events, , refreshEvents] = usePoll(() => api.events(20), 2500)
  const [zones] = usePoll(api.zones, 10000)
  const sim = status?.mode === 'simulation'
  const [simState, , refreshSim] = usePoll(() => (sim ? api.simState() : Promise.resolve(null)), 700, [sim])

  const selected = objects?.find((o) => o.id === selectedId) ?? null
  const refreshAll = () => { refreshObjects(); refreshEvents(); refreshSim() }

  const switchMode = async () => {
    const next = sim ? 'camera' : 'simulation'
    setNote(next === 'camera' ? 'Starting the camera…' : 'Switching to the simulated room…')
    try {
      const s = await api.setMode(next)
      setNote(s.error ? s.error : null)
      setSelectedId(null)
      refreshAll()
    } catch (e) {
      setNote(e.message)
    }
  }

  return (
    <div className={`app ${sim ? 'mode-sim' : 'mode-cam'}`}>
      <header className="top">
        <div className="brand">
          <svg viewBox="0 0 32 32" aria-hidden="true"><rect x="3" y="5" width="26" height="22" rx="2" /><path d="M3 17h10v10" /><circle cx="21" cy="13" r="4" /></svg>
          <h1>FindMyStuff</h1>
          <span className="room">{status?.room?.name ?? ''}</span>
        </div>
        <div className="source" role="status">
          {statusErr ? (
            <span className="badge off">Backend unreachable</span>
          ) : sim ? (
            <span className="badge sim">Simulated data</span>
          ) : (
            <span className="badge cam">Live camera</span>
          )}
          <button className="quiet" onClick={switchMode}>{sim ? 'Use camera' : 'Use simulation'}</button>
          <button className="quiet icon" onClick={toggleTheme} aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}>
            {theme === 'dark' ? '☀' : '☾'}
          </button>
        </div>
      </header>

      {note && (
        <p className="toast" role="status">
          {note} <button className="link" onClick={() => setNote(null)}>Dismiss</button>
        </p>
      )}

      <AskBar onAnswer={(r) => {
        if (r.objects?.length === 1) setSelectedId(r.objects[0].id)
      }} />

      <main className="grid">
        <section className="plan" aria-labelledby="plan-h">
          <h2 id="plan-h">{status?.room?.name ?? 'Room'} plan</h2>
          <RoomMap
            roomSize={status?.room?.size_cm}
            zones={zones ?? []}
            objects={objects}
            simObjects={sim ? simState?.objects : null}
            a4={sim ? simState?.a4_corners_cm : null}
            selectedId={selectedId}
            onSelect={setSelectedId}
            search={selected ? search : null}
            onMove={(n, x, y) => api.simMove({ name: n, x, y }).then(refreshSim).catch((e) => setNote(e.message))}
          />
          {sim && <SimControls simObjects={simState?.objects} zones={zones ?? []} refresh={refreshAll} setNote={setNote} />}
        </section>

        <section className="live" aria-labelledby="live-h">
          <h2 id="live-h">{sim ? 'Simulated camera' : 'Camera'}</h2>
          <LiveFeed status={status} onRegistered={refreshObjects} />
          <Stats status={status} />
        </section>

        <section className="things" aria-labelledby="things-h">
          <h2 id="things-h">Things I remember</h2>
          <ObjectList objects={objects} selectedId={selectedId} onSelect={(id) => setSelectedId(id === selectedId ? null : id)} />
          <details className="adder">
            <summary>Register an object by name</summary>
            <AddObject onAdded={refreshObjects} />
          </details>
          <h2 className="h-spaced">Recent changes</h2>
          <RecentEvents events={events} />
        </section>

        <section className="focus" aria-labelledby="focus-h">
          <h2 id="focus-h" className="sr-only">Selected object</h2>
          <ObjectDetail
            key={selected?.id ?? 'none'}
            object={selected}
            onSearch={setSearch}
            onDeleted={() => { setSelectedId(null); refreshAll() }}
          />
        </section>
      </main>

      <footer className="foot">
        <p>Runs entirely on this machine. Nothing leaves it.</p>
        <button className="quiet" onClick={async () => {
          if (window.confirm(`Forget every location and event in ${sim ? 'the simulation' : 'camera'} memory? Registered objects are kept.`)) {
            await api.resetMemory()
            refreshAll()
          }
        }}>Clear memory</button>
      </footer>
    </div>
  )
}
