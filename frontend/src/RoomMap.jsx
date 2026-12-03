import { useRef, useState } from 'react'

// Floor plan of the room in centimetres. Solid markers are what the system
// remembers; dashed outlines (simulation only) are where objects really are,
// and can be dragged to move them.

const PAD = { l: 46, t: 40, r: 16, b: 18 }

function centroid(poly) {
  const n = poly.length
  return poly.reduce((a, [x, y]) => [a[0] + x / n, a[1] + y / n], [0, 0])
}

function bbox(poly) {
  const xs = poly.map((p) => p[0])
  const ys = poly.map((p) => p[1])
  return { x: Math.min(...xs), y: Math.min(...ys), w: Math.max(...xs) - Math.min(...xs), h: Math.max(...ys) - Math.min(...ys) }
}

export default function RoomMap({ roomSize, zones, objects, simObjects, a4, selectedId, onSelect, onMove, search }) {
  const svgRef = useRef(null)
  const [drag, setDrag] = useState(null) // { name, x, y }
  const [W, H] = roomSize ?? [500, 400]
  const byName = Object.fromEntries((objects ?? []).map((o) => [o.name.toLowerCase(), o]))
  const prob = Object.fromEntries((search ?? []).map((s) => [s.zone, s.probability]))
  const showSearch = search && search.length > 0

  const toRoom = (evt) => {
    const svg = svgRef.current
    const pt = svg.createSVGPoint()
    pt.x = evt.clientX
    pt.y = evt.clientY
    const p = pt.matrixTransform(svg.getScreenCTM().inverse())
    return { x: Math.max(5, Math.min(W - 5, p.x)), y: Math.max(5, Math.min(H - 5, p.y)) }
  }

  const gridX = []
  for (let x = 50; x < W; x += 50) gridX.push(x)
  const gridY = []
  for (let y = 50; y < H; y += 50) gridY.push(y)

  return (
    <figure className="map">
      <svg
        ref={svgRef}
        viewBox={`${-PAD.l} ${-PAD.t} ${W + PAD.l + PAD.r} ${H + PAD.t + PAD.b}`}
        role="img"
        aria-label="Floor plan with remembered object positions"
        onPointerMove={(e) => drag && setDrag({ ...drag, ...toRoom(e) })}
        onPointerUp={() => {
          if (drag) onMove?.(drag.name, drag.x, drag.y)
          setDrag(null)
        }}
        onPointerLeave={() => setDrag(null)}
      >
        <defs>
          <pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <line x1="0" y1="0" x2="0" y2="6" className="hatch-line" />
          </pattern>
        </defs>

        {/* dimension lines */}
        <g className="dim">
          <line x1="0" y1={-20} x2={W} y2={-20} />
          <line x1="0" y1={-26} x2="0" y2={-14} />
          <line x1={W} y1={-26} x2={W} y2={-14} />
          <text x={W / 2} y={-26} textAnchor="middle">{W} cm</text>
          <line x1={-22} y1="0" x2={-22} y2={H} />
          <line x1={-28} y1="0" x2={-16} y2="0" />
          <line x1={-28} y1={H} x2={-16} y2={H} />
          <text x={-28} y={H / 2} textAnchor="middle" transform={`rotate(-90 ${-28} ${H / 2})`}>{H} cm</text>
        </g>

        <rect x="0" y="0" width={W} height={H} className="floor" />
        <g className="grid">
          {gridX.map((x) => <line key={`x${x}`} x1={x} y1="0" x2={x} y2={H} />)}
          {gridY.map((y) => <line key={`y${y}`} x1="0" y1={y} x2={W} y2={y} />)}
        </g>

        {zones.map((z) => {
          const pts = z.polygon.map((p) => p.join(',')).join(' ')
          const b = bbox(z.polygon)
          const p = prob[z.name]
          return (
            <g key={z.name} className={`zone ${z.kind}`}>
              <polygon points={pts} style={{ '--zc': z.color }} className="zone-fill" />
              {z.kind === 'storage' && <polygon points={pts} fill="url(#hatch)" />}
              {showSearch && p !== undefined && (
                <polygon points={pts} className="zone-prob" style={{ fillOpacity: Math.min(0.55, p * 1.3) }} />
              )}
              <text x={b.x + 4} y={b.y + 11} className="zone-name">{z.name}</text>
              {showSearch && p !== undefined && p >= 0.04 && (
                <text x={b.x + b.w - 4} y={b.y + b.h - 5} textAnchor="end" className="zone-pct">
                  {Math.round(p * 100)}%
                </text>
              )}
            </g>
          )
        })}

        {a4 && (
          <g className="a4">
            <polygon points={a4.map((p) => p.join(',')).join(' ')} />
            <text x={centroid(a4)[0]} y={centroid(a4)[1] + 3} textAnchor="middle">A4</text>
          </g>
        )}

        {/* ground truth (simulation) */}
        {(simObjects ?? []).map((s) => {
          const pos = drag?.name === s.name ? drag : s
          const mem = byName[s.name.toLowerCase()]
          const [w, h] = s.size_cm
          return (
            <g key={`t-${s.name}`} className={`truth ${s.hidden ? 'hidden' : ''}`}>
              {mem && mem.x != null && Math.hypot(mem.x - pos.x, mem.y - pos.y) > 12 && (
                <line x1={mem.x} y1={mem.y} x2={pos.x} y2={pos.y} className="lag" />
              )}
              <rect
                x={pos.x - w / 2}
                y={pos.y - h / 2}
                width={w}
                height={h}
                transform={`rotate(${s.angle_deg} ${pos.x} ${pos.y})`}
                style={{ '--oc': s.color }}
                tabIndex={0}
                aria-label={`${s.name}, true position. Drag to move.`}
                onPointerDown={(e) => {
                  e.preventDefault()
                  setDrag({ name: s.name, ...toRoom(e) })
                }}
              >
                <title>{s.name} (true position{ s.hidden ? ', hidden from camera' : ''}). Drag to move.</title>
              </rect>
            </g>
          )
        })}

        {/* memory */}
        {(objects ?? []).filter((o) => o.x != null).map((o, _, placed) => {
          const sel = o.id === selectedId
          const missing = o.status === 'missing'
          // Put the label on the left if another marker sits just to the right.
          const crowded = placed.some((p) => p.id !== o.id && p.x - o.x > 0 && p.x - o.x < 22 + 6.5 * o.name.length
            && Math.abs(p.y - o.y) < 14)
          return (
            <g
              key={`m-${o.id}`}
              className={`mem ${sel ? 'sel' : ''} ${missing ? 'missing' : ''}`}
              onClick={() => onSelect?.(o.id)}
              style={{ '--oc': o.color }}
            >
              {sel && <circle cx={o.x} cy={o.y} r="15" className="halo" />}
              <circle cx={o.x} cy={o.y} r="7" className="dot" style={{ opacity: missing ? 1 : 0.35 + 0.65 * o.confidence }} />
              {missing && <text x={o.x} y={o.y + 3.5} textAnchor="middle" className="q">?</text>}
              <text x={crowded ? o.x - 11 : o.x + 11} y={o.y + 4} textAnchor={crowded ? 'end' : 'start'} className="label">
                {o.name}
              </text>
            </g>
          )
        })}
      </svg>
      <figcaption>
        <span><i className="key dot-key" /> Remembered position, faded as confidence drops</span>
        {simObjects && <span><i className="key truth-key" /> True position in the simulation. Drag it to move the object.</span>}
        {showSearch && <span><i className="key prob-key" /> Where to look</span>}
      </figcaption>
    </figure>
  )
}
