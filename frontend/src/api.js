// Thin wrapper around the FindMyStuff REST API.

async function request(method, path, body) {
  const res = await fetch(path, {
    method,
    headers: body ? { 'Content-Type': 'application/json' } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  })
  if (res.status === 204) return null
  if (res.status === 401) {
    // The server has an API key and this browser isn't signed in (or the cookie expired).
    window.location.assign('/login')
    throw new Error('Sign-in required')
  }
  const data = await res.json().catch(() => ({}))
  if (!res.ok) {
    const detail = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail ?? data)
    throw new Error(detail || `${res.status} ${res.statusText}`)
  }
  return data
}

export const api = {
  status: () => request('GET', '/api/status'),
  objects: () => request('GET', '/api/objects'),
  createObject: (o) => request('POST', '/api/objects', o),
  deleteObject: (id) => request('DELETE', `/api/objects/${id}`),
  registerTrack: (b) => request('POST', '/api/objects/register-track', b),
  history: (id) => request('GET', `/api/objects/${id}/history?limit=200`),
  search: (id) => request('GET', `/api/objects/${id}/search`),
  events: (limit = 30) => request('GET', `/api/events?limit=${limit}`),
  tracks: () => request('GET', '/api/tracks'),
  zones: () => request('GET', '/api/zones'),
  query: (q) => request('GET', `/api/query?q=${encodeURIComponent(q)}`),
  setMode: (mode) => request('POST', '/api/mode', { mode }),
  resetMemory: () => request('POST', '/api/memory/reset'),
  calibrateAuto: () => request('POST', '/api/calibration/auto', {}),
  simState: () => request('GET', '/api/sim/state'),
  simMove: (b) => request('POST', '/api/sim/move', b),
  simHide: (name, hidden) => request('POST', '/api/sim/hide', { name, hidden }),
  simShuffle: (n = 2) => request('POST', `/api/sim/shuffle?n=${n}`),
  simReset: () => request('POST', '/api/sim/reset'),
}

export function ago(ts, now = Date.now() / 1000) {
  if (!ts) return 'never'
  const d = Math.max(0, now - ts)
  if (d < 10) return 'just now'
  if (d < 60) return `${Math.floor(d)} s ago`
  if (d < 3600) return `${Math.floor(d / 60)} min ago`
  if (d < 86400) return `${(d / 3600).toFixed(1)} h ago`
  return `${(d / 86400).toFixed(1)} days ago`
}

export function clock(ts) {
  if (!ts) return '—'
  return new Date(ts * 1000).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })
}
