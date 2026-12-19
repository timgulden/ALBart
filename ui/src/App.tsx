import { useState, useEffect, useCallback, useRef } from 'react'

// The DJ server.  Override with VITE_API_HOST (e.g. to run the UI against a
// test server) — the default is the local DJ.
const API_HOST: string = import.meta.env.VITE_API_HOST ?? 'http://127.0.0.1:8765'
const API = `${API_HOST}/api`

interface TrackInfo {
  track_id: string
  title: string
  artist: string
  set_start?: string | null  // "NEW SET", "DWELL", "TRANSIT", or null
}

interface OrbitAnchorInfo {
  description: string
  track_id: string
  title: string
  artist: string
  art_url: string
  active: boolean
}

interface OrbitProgress {
  phase: string  // "dwell" or "transit"
  current_index: number
  prev_index: number
  segment_progress: number
  completed_segments: number[]  // from-anchor indices of completed segments
  dwell_elapsed: number
  dwell_duration: number
  transit_remaining: number
  transit_total: number
}

interface Status {
  playing: boolean            // DJ engine is running
  engine_alive?: boolean
  spotify_playing?: boolean   // Spotify is actually playing right now
  current_track: TrackInfo | null
  progress_ms: number
  duration_ms: number
  temperature: number
  set_distance: number
  set_minutes?: number
  transition?: number
  mode: string
  dj_active: boolean
  mood_text: string | null
  mood_descriptors: string[]
  mood_threshold: number
  mood_in_count: number
  played_count: number
  total_tracks: number
  library_catchup?: { state: string; new: number; done: number; added: number; already_had: number; failed: number } | null
  history: TrackInfo[]
  volume: number
  orbit_active: boolean
  orbit_anchors: OrbitAnchorInfo[]
  orbit_progress: OrbitProgress | null
}

interface ProcessStatus {
  running: boolean
  pid: number | null
}

interface SystemStatus {
  mapview: ProcessStatus
  listener: ProcessStatus
}

type ApiResult = Record<string, unknown>

const jsonBody = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})

/** Trimmed, non-empty lines — how the server sees an edited list. */
const cleanList = (lines: string[]): string[] =>
  lines.map(l => l.trim()).filter(l => l.length > 0)

const sameList = (a: string[], b: string[]): boolean =>
  a.length === b.length && a.every((v, i) => v === b[i])

function App() {
  const [status, setStatus] = useState<Status | null>(null)
  const [mood, setMood] = useState('')
  const [temperature, setTemperature] = useState(0.5)
  const [setDist, setSetDist] = useState(5)
  const [setMinutes, setSetMinutes] = useState(20)     // set length (orbit dwell)
  const [transition, setTransition] = useState(1)      // transit tracks per unit of distance
  const [seed, setSeed] = useState('')
  const [searchQuery, setSearchQuery] = useState('')
  const [searchResults, setSearchResults] = useState<TrackInfo[]>([])
  const [moodPending, setMoodPending] = useState(false)
  const [moodDescriptors, setMoodDescriptors] = useState<string[]>([])
  const [moodApplied, setMoodApplied] = useState(false)
  const [volume, setVolume] = useState(50)
  const [progress, setProgress] = useState(0)   // ms, ticks locally
  const [duration, setDuration] = useState(0)    // ms, from status poll
  const [lastPollTime, setLastPollTime] = useState(0)
  const [seeking, setSeeking] = useState(false)  // true while user drags
  const [seekPos, setSeekPos] = useState(0)      // position while dragging
  const volumeSentAt = useRef(0)      // timestamp: suppress poll volume until elapsed
  const seekSentAt = useRef(0)        // timestamp: suppress poll progress until elapsed
  const seekSentPos = useRef(0)       // the position we seeked to
  const [error, setError] = useState('')
  const [system, setSystem] = useState<SystemStatus | null>(null)
  const [orbitViewerOpen, setOrbitViewerOpen] = useState(false)
  const [orbitJourney, setOrbitJourney] = useState('')
  const [orbitDescriptions, setOrbitDescriptions] = useState<string[]>([])
  const [orbitPending, setOrbitPending] = useState(false)
  const [orbitApplied, setOrbitApplied] = useState(false)
  const [orbitAllowSameArtist, setOrbitAllowSameArtist] = useState(false)
  const [connected, setConnected] = useState(true)   // false once status polls keep failing
  const [busy, setBusy] = useState<string | null>(null)  // name of the action in flight
  const pollFailures = useRef(0)
  const paramSentAt = useRef(0)       // suppress poll sync of sliders right after a drag
  const moodTouched = useRef(false)   // user has edited the mood editor in this page
  const orbitTouched = useRef(false)
  const orbitAppliedAt = useRef(0)    // an applied orbit takes one engine tick to show up
  const orbitAppliedList = useRef<string[]>([])  // the editor contents the running orbit came from
  const volumeTimer = useRef<number | undefined>(undefined)
  const moodDescRef = useRef<string[]>([])
  const orbitDescRef = useRef<string[]>([])
  moodDescRef.current = moodDescriptors
  orbitDescRef.current = orbitDescriptions

  // One place for every state-changing request: reports network failures,
  // HTTP errors and the server's {"error": ...} replies instead of
  // failing silently.  Returns null on failure.
  const api = useCallback(async (path: string, init?: RequestInit): Promise<ApiResult | null> => {
    try {
      const res = await fetch(`${API}${path}`, { ...init, signal: AbortSignal.timeout(30000) })
      const data = await res.json().catch(() => null) as ApiResult | null
      if (!res.ok) {
        setError(`Request failed (${res.status})`)
        return null
      }
      if (data && typeof data.error === 'string') {
        setError(data.error)
        return null
      }
      setError(data && typeof data.warning === 'string' ? data.warning : '')
      return data ?? {}
    } catch {
      setError('Could not reach the DJ server')
      return null
    }
  }, [])

  // Run one action at a time, so a slow request cannot be fired twice.
  const guarded = useCallback(async (name: string, fn: () => Promise<unknown>) => {
    setBusy(name)
    try {
      await fn()
    } finally {
      setBusy(null)
    }
  }, [])

  // Poll status
  useEffect(() => {
    let active = true
    const poll = async () => {
      while (active) {
        try {
          const [statusRes, systemRes] = await Promise.all([
            fetch(`${API}/status`, { signal: AbortSignal.timeout(4000) }),
            fetch(`${API}/system`, { signal: AbortSignal.timeout(4000) }),
          ])
          if (!statusRes.ok) throw new Error(`status ${statusRes.status}`)
          if (active) {
            pollFailures.current = 0
            setConnected(true)
          }
          if (active && statusRes.ok) {
            const data: Status = await statusRes.json()
            const seekLocked = Date.now() <= seekSentAt.current + 5000
            if (seekLocked) {
              // Override progress_ms in the status object so the ticker
              // doesn't snap back to the pre-seek position.
              data.progress_ms = seekSentPos.current
            }
            setStatus(data)
            if (!seekLocked) {
              setProgress(data.progress_ms)
              setLastPollTime(Date.now())
            }
            setDuration(data.duration_ms)
            if (data.volume >= 0) {
              // Suppress poll volume for 5s after a user drag to prevent
              // snap-back from stale Spotify values. External changes
              // (e.g. phone) will sync once the lock expires.
              if (Date.now() > volumeSentAt.current + 5000) {
                setVolume(data.volume)
              }
            }
            // Sliders follow the server unless the user just moved them.
            // With no session the server only reports defaults; keep what
            // the user chose so Start can send it.
            if (data.playing && Date.now() > paramSentAt.current + 5000) {
              setTemperature(data.temperature)
              setSetDist(data.set_distance)
              if (data.set_minutes != null) setSetMinutes(data.set_minutes)
              if (data.transition != null) setTransition(data.transition)
            }
            // Mood editor: after a reload, show the mood the server is
            // actually applying; otherwise "applied" means the editor
            // matches the server.
            const localMood = cleanList(moodDescRef.current)
            if (localMood.length === 0 && !moodTouched.current && data.mood_descriptors.length > 0) {
              setMoodDescriptors(data.mood_descriptors)
              setMoodApplied(true)
            } else {
              setMoodApplied(localMood.length > 0 && sameList(localMood, cleanList(data.mood_descriptors)))
            }
            // Orbit editor: same, from the server's anchors.  A just-applied
            // orbit only appears after the engine's next tick.
            const serverOrbit = data.orbit_active ? data.orbit_anchors.map(a => a.description) : []
            const localOrbit = cleanList(orbitDescRef.current)
            if (localOrbit.length === 0 && !orbitTouched.current && serverOrbit.length > 0) {
              setOrbitDescriptions(serverOrbit)
              orbitAppliedList.current = serverOrbit
              setOrbitApplied(true)
            } else if (Date.now() > orbitAppliedAt.current + 8000) {
              // "Active" only while the editor still holds what was applied,
              // so any edit (added, removed or reordered line) can be applied.
              setOrbitApplied(serverOrbit.length > 0 && sameList(localOrbit, orbitAppliedList.current))
            }
          }
          if (active && systemRes.ok) {
            setSystem(await systemRes.json())
          }
        } catch {
          // Server not running, hung or erroring: say so after a few misses
          // rather than showing the last state as if it were live.
          pollFailures.current += 1
          if (active && pollFailures.current >= 3) setConnected(false)
        }
        await new Promise(r => setTimeout(r, 1000))
      }
    }
    poll()
    return () => { active = false }
  }, [])

  const startSession = useCallback(() => guarded('start', async () => {
    // If orbit is configured, use first anchor as seed so the DJ
    // starts in the right neighborhood instead of a random track
    let effectiveSeed = seed || undefined
    if (!effectiveSeed && orbitApplied && orbitDescriptions.length > 0) {
      effectiveSeed = orbitDescriptions[0]
    }
    const started = await api('/start', jsonBody('POST', {
      seed: effectiveSeed,
      temperature,
      set_distance: setDist,
      set_minutes: setMinutes,
      transition,
      mood: mood || undefined,
    }))
    // Re-apply orbit to the fresh engine
    if (started && orbitApplied && orbitDescriptions.length > 0) {
      await api('/orbit/apply', jsonBody('PUT', {
        descriptions: orbitDescriptions, allow_same_artist: orbitAllowSameArtist,
      }))
    }
  }), [api, guarded, seed, temperature, setDist, setMinutes, transition, mood, orbitApplied, orbitDescriptions, orbitAllowSameArtist])

  const pauseSession = useCallback(
    () => guarded('pause', () => api('/pause', { method: 'POST' })), [api, guarded])

  const resumeSession = useCallback(
    () => guarded('resume', () => api('/resume', { method: 'POST' })), [api, guarded])

  const skip = useCallback(
    () => guarded('skip', () => api('/skip', { method: 'POST' })), [api, guarded])

  const updateTemperature = useCallback(async (t: number) => {
    setTemperature(t)
    paramSentAt.current = Date.now()
    if (!status?.playing) return   // no session yet: Start sends it
    await api('/temperature', jsonBody('PUT', { temperature: t }))
  }, [api, status?.playing])

  const updateSetDist = useCallback(async (d: number) => {
    setSetDist(d)
    paramSentAt.current = Date.now()
    if (!status?.playing) return
    await api('/set_distance', jsonBody('PUT', { set_distance: d }))
  }, [api, status?.playing])

  const updateSetMinutes = useCallback(async (m: number) => {
    setSetMinutes(m)
    paramSentAt.current = Date.now()
    if (!status?.playing) return
    await api('/set_length', jsonBody('PUT', { set_minutes: m }))
  }, [api, status?.playing])

  const updateTransition = useCallback(async (t: number) => {
    setTransition(t)
    paramSentAt.current = Date.now()
    if (!status?.playing) return
    await api('/transition', jsonBody('PUT', { transition: t }))
  }, [api, status?.playing])

  const interpretMood = useCallback(async () => {
    if (!mood.trim()) return
    moodTouched.current = true
    setMoodPending(true)
    setMoodApplied(false)
    setError('')
    try {
      const res = await fetch(`${API}/interpret`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mood }),
      })
      const data = await res.json()
      if (data.error) {
        setError(data.error)
      } else if (data.descriptors) {
        setMoodDescriptors(data.descriptors)
      }
    } catch {
      setError('Interpret failed — is ANTHROPIC_API_KEY set?')
    }
    setMoodPending(false)
  }, [mood])

  const applyMood = useCallback(async () => {
    setError('')
    try {
      const res = await fetch(`${API}/mood`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ descriptors: moodDescriptors }),
      })
      const data = await res.json()
      if (data.error) {
        setError(data.error)
      } else {
        setMoodApplied(true)
      }
    } catch {
      setError('Apply mood failed — is the DJ running?')
    }
  }, [moodDescriptors])

  // Local progress ticker (pauses while user is dragging)
  useEffect(() => {
    // Only tick while Spotify is really playing — a paused or stopped
    // player must not look like it is progressing.
    if (!status?.playing || status?.spotify_playing === false || duration <= 0 || seeking) return
    const tick = setInterval(() => {
      const seekLocked = Date.now() <= seekSentAt.current + 5000
      const base = seekLocked ? seekSentPos.current : (status?.progress_ms ?? 0)
      const baseTime = seekLocked ? seekSentAt.current : lastPollTime
      const elapsed = Date.now() - baseTime
      setProgress(Math.min(base + elapsed, duration))
    }, 250)
    return () => clearInterval(tick)
  }, [status?.playing, status?.spotify_playing, status?.progress_ms, duration, lastPollTime, seeking])

  const onSeekStart = useCallback(() => {
    // Start from where the track is, so a press with no drag does not
    // jump to wherever the previous seek ended.
    setSeekPos(progress)
    setSeeking(true)
  }, [progress])

  const onSeekMove = useCallback((ms: number) => {
    setSeekPos(ms)
  }, [])

  const onSeekEnd = useCallback(async () => {
    // Set progress and poll baseline BEFORE resuming ticker
    // so it ticks from the new position, not the old one
    setProgress(seekPos)
    setLastPollTime(Date.now())
    seekSentAt.current = Date.now()
    seekSentPos.current = seekPos
    setSeeking(false)
    await api('/seek', jsonBody('PUT', { position_ms: Math.round(seekPos) }))
  }, [api, seekPos])

  // No device polling — volume is set locally, not synced from Spotify
  // (avoids extra API calls that contribute to rate limiting)

  const updateVolume = useCallback((v: number) => {
    setVolume(v)
    volumeSentAt.current = Date.now()
    // One request once the drag settles, not one per step: each is a
    // Spotify API call, and they can arrive out of order.
    window.clearTimeout(volumeTimer.current)
    volumeTimer.current = window.setTimeout(() => {
      volumeSentAt.current = Date.now()
      void api('/volume', jsonBody('PUT', { volume: v }))
    }, 250)
  }, [api])

  const newSet = useCallback(
    () => guarded('newset', () => api('/new_set', { method: 'POST' })), [api, guarded])

  const toggleMapView = useCallback(async () => {
    const running = system?.mapview.running
    await api(`/mapview/${running ? 'stop' : 'start'}`, { method: 'POST' })
  }, [api, system])

  const toggleDjActive = useCallback(async () => {
    const newActive = !(status?.dj_active ?? true)
    await api('/dj_active', jsonBody('PUT', { dj_active: newActive }))
  }, [api, status?.dj_active])

  const interpretOrbit = useCallback(async () => {
    if (!orbitJourney.trim()) return
    orbitTouched.current = true
    orbitAppliedAt.current = 0
    setOrbitPending(true)
    setOrbitApplied(false)
    setError('')
    try {
      const res = await fetch(`${API}/orbit/interpret`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ description: orbitJourney }),
      })
      const data = await res.json()
      if (data.error) {
        setError(data.error)
      } else if (data.descriptions) {
        setOrbitDescriptions(data.descriptions)
        setOrbitAllowSameArtist(data.allow_same_artist ?? false)
      }
    } catch {
      setError('Interpret failed — is ANTHROPIC_API_KEY set?')
    }
    setOrbitPending(false)
  }, [orbitJourney])

  const applyOrbit = useCallback(async () => {
    setError('')
    try {
      const res = await fetch(`${API}/orbit/apply`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ descriptions: orbitDescriptions, allow_same_artist: orbitAllowSameArtist }),
      })
      const data = await res.json()
      if (data.error) {
        setError(data.error)
      } else {
        orbitAppliedAt.current = Date.now()
        orbitAppliedList.current = cleanList(orbitDescriptions)
        setOrbitApplied(true)
      }
    } catch {
      setError('Apply orbit failed — is the DJ running?')
    }
  }, [orbitDescriptions, orbitAllowSameArtist])

  const clearOrbit = useCallback(async () => {
    if (!await api('/orbit', { method: 'DELETE' })) return
    orbitTouched.current = true
    orbitAppliedAt.current = 0
    setOrbitApplied(false)
    setOrbitDescriptions([])
    setOrbitJourney('')
  }, [api])

  const clearMood = useCallback(async () => {
    if (!await api('/mood', jsonBody('PUT', { descriptors: [] }))) return
    moodTouched.current = true
    setMoodApplied(false)
    setMoodDescriptors([])
    setMood('')
  }, [api])

  const playNow = useCallback((trackId: string) => guarded('play', async () => {
    if (!await api(`/play/${trackId}`, { method: 'POST' })) return
    setSearchQuery('')
    setSearchResults([])
  }), [api, guarded])

  const queueNext = useCallback((trackId: string) => guarded('queue', async () => {
    if (!await api(`/queue/${trackId}`, { method: 'POST' })) return
    setSearchQuery('')
    setSearchResults([])
  }), [api, guarded])

  const doSearch = useCallback(async () => {
    if (searchQuery.length < 2) return
    try {
      const res = await fetch(`${API}/search?q=${encodeURIComponent(searchQuery)}`)
      setSearchResults(await res.json())
    } catch { /* ignore */ }
  }, [searchQuery])

  const isPlaying = status?.playing ?? false
  const djPaused = isPlaying && status?.dj_active === false
  const spotifySilent = isPlaying && status?.spotify_playing === false
  const engineStopped = connected && status != null && !status.playing

  return (
    <div style={{
      maxWidth: 960, margin: '30px auto',
      fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
      color: '#e0e0e0', padding: '24px',
    }}>
      <h1 style={{ fontSize: 32, fontWeight: 700, marginBottom: 24, color: '#fff' }}>
        ALBart Control Center
      </h1>

      <div style={{ display: 'flex', gap: 24 }}>
        {/* ── Left column: Controls + Status ── */}
        <div style={{ flex: 1 }}>
          {/* Now Playing + controls */}
          <Card accent>
            {!connected && (
              <Banner color="#e74c3c">
                Lost connection to the DJ server — this is the last known state, not live.
              </Banner>
            )}
            {engineStopped && status?.current_track && (
              <Banner color="#e74c3c">
                The DJ engine has stopped. Press Start to restart it.
              </Banner>
            )}
            {connected && djPaused && (
              <Banner color="#f0c040">
                {spotifySilent
                  ? 'DJ paused. Press Resume to carry on.'
                  : 'The DJ is not picking tracks — the music stops after this track unless you press Resume.'}
              </Banner>
            )}
            {connected && !djPaused && spotifySilent && (
              <Banner color="#f0c040">
                Spotify is not playing right now.
              </Banner>
            )}
            {status?.current_track ? (
              <>
                <div style={{ fontSize: 13, color: '#888', marginBottom: 4 }}>
                  {!isPlaying ? 'Last Played' : spotifySilent ? 'Not Playing' : 'Now Playing'}
                </div>
                <div style={{ fontSize: 24, fontWeight: 600, color: '#fff' }}>
                  {status.current_track.title}
                </div>
                <div style={{ fontSize: 17, color: '#aaa', marginTop: 4 }}>
                  {status.current_track.artist}
                </div>
                <div style={{
                  display: 'flex', alignItems: 'center', gap: 8, marginTop: 12,
                }}>
                  <span style={{ fontSize: 14, color: '#666' }}>
                    {status.played_count} / {status.total_tracks} played
                  </span>
                  {status.library_catchup && ['reading', 'ingesting'].includes(status.library_catchup.state) && (
                    <span style={{ fontSize: 13, color: '#888' }}
                      title="Adding tracks you listened to while the DJ was off">
                      {status.library_catchup.state === 'reading'
                        ? '· reading listening history…'
                        : `· adding new tracks ${status.library_catchup.done} / ${status.library_catchup.new}`}
                    </span>
                  )}
                  {status.library_catchup?.state === 'finished' && status.library_catchup.added > 0 && (
                    <span style={{ fontSize: 13, color: '#888' }}>
                      · {status.library_catchup.added} new tracks added
                    </span>
                  )}
                  <span style={{ flex: 1 }} />
                  {isPlaying && status?.dj_active !== false && (
                    <>
                      <button onClick={skip} disabled={busy !== null}
                        style={btnStyle(busy === 'skip' ? '#555' : '#4a6cf7')}>Skip</button>
                      <button onClick={pauseSession} disabled={busy !== null}
                        style={btnStyle('#e74c3c')}>Pause</button>
                    </>
                  )}
                  {isPlaying && status?.dj_active === false && (
                    <button onClick={resumeSession} disabled={busy !== null}
                      style={btnStyle('#2ecc71')}>Resume</button>
                  )}
                </div>
                {isPlaying && (
                  <div style={{ marginTop: 6, textAlign: 'right' }}>
                    <button onClick={newSet} disabled={busy !== null}
                      style={btnStyle(busy === 'newset' ? '#555' : '#7c3aed')}>New Set</button>
                  </div>
                )}
                {/* Progress bar */}
                {duration > 0 && (
                  <div style={{ marginTop: 12 }}>
                    <div style={{ position: 'relative', height: 20 }}>
                      <input
                        type="range" min={0} max={duration} step={1000}
                        value={seeking ? seekPos : progress}
                        onMouseDown={onSeekStart}
                        onTouchStart={onSeekStart}
                        onChange={e => onSeekMove(parseFloat(e.target.value))}
                        onMouseUp={onSeekEnd}
                        onTouchEnd={onSeekEnd}
                        style={{
                          position: 'absolute', top: 0, left: 0,
                          width: '100%', height: '100%',
                          opacity: 0, cursor: 'pointer', zIndex: 2,
                        }}
                      />
                      <div style={{
                        position: 'absolute', top: 6, left: 0, right: 0, height: 6,
                        background: '#0f1729', borderRadius: 3,
                      }}>
                        <div style={{
                          height: '100%', borderRadius: 3, background: '#4a6cf7',
                          width: `${((seeking ? seekPos : progress) / duration) * 100}%`,
                          transition: seeking ? 'none' : 'width 0.25s linear',
                        }} />
                      </div>
                    </div>
                    <div style={{
                      display: 'flex', justifyContent: 'space-between',
                      fontSize: 12, color: '#555', marginTop: 2,
                    }}>
                      <span>{formatTime(seeking ? seekPos : progress)}</span>
                      <span>{formatTime(duration)}</span>
                    </div>
                  </div>
                )}
              </>
            ) : null}
            {/* Start: when there is no session, and when the engine has stopped */}
            {(!status?.current_track || engineStopped) && (
              <div style={{ display: 'flex', gap: 8, marginTop: status?.current_track ? 12 : 0 }}>
                <input
                  type="text" placeholder="Seed track (optional)"
                  value={seed} onChange={e => setSeed(e.target.value)}
                  style={{ ...inputStyle, flex: 1 }}
                />
                <button onClick={startSession} disabled={busy !== null}
                  style={btnStyle(busy === 'start' ? '#555' : '#4a6cf7')}>
                  {busy === 'start' ? 'Starting...' : 'Start'}
                </button>
              </div>
            )}</Card>

          {/* Volume */}
          <Card>
            <Slider
              label="Volume"
              value={volume} min={0} max={100} step={1}
              leftLabel="0%" rightLabel="100%"
              onChange={updateVolume}
            />
          </Card>

          {/* Search & Play */}
          <Card>
            <Label>Search & Play</Label>
            <div style={{ display: 'flex', gap: 8 }}>
              <input
                type="text" placeholder="Search tracks..."
                value={searchQuery} onChange={e => setSearchQuery(e.target.value)}
                onKeyDown={e => e.key === 'Enter' && doSearch()}
                style={{ ...inputStyle, flex: 1 }}
              />
              <button onClick={doSearch} style={btnStyle('#4a6cf7')}>Search</button>
            </div>
            {searchResults.length > 0 && (
              <div style={{ marginTop: 10 }}>
                {searchResults.map(t => (
                  <div key={t.track_id} style={{
                    display: 'flex', alignItems: 'center', gap: 8,
                    padding: '8px 0', borderBottom: '1px solid #222', fontSize: 15,
                  }}>
                    <span style={{ flex: 1 }}>
                      {t.title} — <span style={{ color: '#888' }}>{t.artist}</span>
                    </span>
                    <button onClick={() => queueNext(t.track_id)} disabled={busy !== null}
                      style={smallBtn('#2ecc71')}>Next</button>
                    <button onClick={() => playNow(t.track_id)} disabled={busy !== null}
                      style={smallBtn('#4a6cf7')}>Now</button>
                  </div>
                ))}
              </div>
            )}
          </Card>

          {/* History */}
          {status?.history && (status.history.length > 1 || status.history[0]?.set_start) && (
            <Card>
              <Label>Session History</Label>
              <div style={{ maxHeight: 400, overflowY: 'auto' }}>
                {status.history.map((t, i) => (
                  <div key={`${t.track_id}-${i}`}>
                    {i > 0 && (
                      <div style={{
                        padding: '3px 0', fontSize: 14, color: '#999',
                      }}>
                        {t.title} — {t.artist}
                      </div>
                    )}
                    {t.set_start && (
                      <div style={{
                        padding: '6px 0', fontSize: 12,
                        color: t.set_start === 'ORBIT TRANSIT' ? '#f0c040'
                             : t.set_start === 'ORBIT DWELL' ? '#2ecc71'
                             : '#7c3aed',  // purple — matches New Set button
                        fontWeight: 600, letterSpacing: 1,
                        borderBottom: '1px solid #2a3050',
                        marginBottom: 6,
                      }}>
                        ── {t.set_start} ──
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </Card>
          )}
        </div>

        {/* ── Right column: System + Mood ── */}
        <div style={{ flex: '0 0 340px' }}>
          {/* System */}
          <Card>
            <Label>System</Label>
            <div style={{ display: 'flex', gap: 10 }}>
              <button
                onClick={toggleMapView}
                style={{
                  ...btnStyle(system?.mapview.running ? '#e74c3c' : '#2ecc71'),
                  flex: 1, fontSize: 14, padding: '8px 12px',
                }}
              >
                {system?.mapview.running ? 'Stop MapView' : 'Start MapView'}
              </button>
              <button
                onClick={toggleDjActive}
                style={{
                  ...btnStyle(status?.dj_active !== false ? '#2ecc71' : '#e74c3c'),
                  flex: 1, fontSize: 14, padding: '8px 12px',
                }}
              >
                {status?.dj_active !== false ? 'DJ Control' : 'Spotify Control'}
              </button>
            </div>
            <div style={{ display: 'flex', gap: 10, marginTop: 8, fontSize: 12, color: '#666' }}>
              <span style={{ flex: 1, textAlign: 'center' }}>
                {system?.mapview.running
                  ? <span style={{ color: '#2ecc71' }}>running (pid {system.mapview.pid})</span>
                  : 'stopped'}
              </span>
              <span style={{ flex: 1, textAlign: 'center' }}>
                {status?.dj_active !== false
                  ? <span style={{ color: '#2ecc71' }}>DJ picks tracks</span>
                  : <span style={{ color: '#e74c3c' }}>DJ not picking tracks</span>}
              </span>
            </div>
          </Card>

          {/* Orbit */}
          <Card>
            <Label>Orbit</Label>
            <textarea
              rows={2}
              placeholder="Describe a 3-hour musical journey..."
              value={orbitJourney}
              onChange={e => { orbitTouched.current = true; setOrbitJourney(e.target.value) }}
              style={{ ...inputStyle, width: '100%', resize: 'vertical' }}
            />
            <div style={{ display: 'flex', gap: 8, marginTop: 10 }}>
              <button
                onClick={interpretOrbit} disabled={orbitPending}
                style={{
                  ...btnStyle(orbitPending ? '#555' : '#4a6cf7'),
                  flex: 1,
                }}
              >
                {orbitPending ? 'Interpreting...' : 'Interpret'}
              </button>
              {(orbitJourney || orbitDescriptions.length > 0) && (
                <button
                  onClick={() => {
                    // With an orbit running, Clear must clear the running
                    // orbit too — not just hide it from this editor.
                    if (status?.orbit_active) {
                      if (window.confirm('Clear the running orbit?')) void clearOrbit()
                      return
                    }
                    orbitTouched.current = true
                    setOrbitJourney(''); setOrbitDescriptions([]); setOrbitApplied(false)
                  }}
                  style={btnStyle('#e74c3c')}
                >
                  Clear
                </button>
              )}
            </div>

            {orbitDescriptions.length > 0 && (
              <>
                <div style={{
                  marginTop: 14, padding: 14,
                  background: '#0f1729', borderRadius: 8,
                  border: '1px solid #2a2f45',
                }}>
                  <div style={{ fontSize: 13, color: '#667', marginBottom: 6 }}>
                    Anchors (editable, one per line):
                  </div>
                  <textarea
                    rows={6}
                    value={orbitDescriptions.join('\n')}
                    onChange={e => {
                      orbitTouched.current = true
                      orbitAppliedAt.current = 0
                      setOrbitDescriptions(e.target.value.split('\n'))
                      setOrbitApplied(false)
                    }}
                    style={{
                      ...inputStyle, width: '100%', fontSize: 13,
                      lineHeight: 1.6, resize: 'vertical',
                    }}
                  />
                </div>

                <div style={{ display: 'flex', gap: 8, marginTop: 10 }}>
                  <button
                    onClick={applyOrbit}
                    disabled={orbitApplied}
                    style={{
                      ...btnStyle(orbitApplied ? '#555' : '#2ecc71'),
                      flex: 1,
                    }}
                  >
                    {orbitApplied ? 'Active' : 'Apply Orbit'}
                  </button>
                  {(status?.orbit_active || orbitApplied) && (
                    <button onClick={clearOrbit} style={btnStyle('#e74c3c')}>
                      Clear
                </button>
              )}
            </div>
              </>
            )}

            {/* Orbit viewer button */}
            {status?.orbit_active && status.orbit_anchors.length > 0 && (
              <button
                onClick={() => setOrbitViewerOpen(true)}
                style={{ ...btnStyle('#4a6cf7'), marginTop: 12, width: '100%' }}
              >
                View Orbit
              </button>
            )}
          </Card>

          {/* Mood */}
          <Card>
            <Label>Mood</Label>
            <textarea
              rows={3}
              placeholder="Chill dinner party, nothing harsh, but not classical either"
              value={mood} onChange={e => { moodTouched.current = true; setMood(e.target.value) }}
              style={{ ...inputStyle, width: '100%', resize: 'vertical' }}
            />
            <button
              onClick={interpretMood} disabled={moodPending}
              style={{
                ...btnStyle(moodPending ? '#555' : '#4a6cf7'),
                marginTop: 10, width: '100%',
              }}
            >
              {moodPending ? 'Interpreting...' : 'Interpret'}
            </button>

            {moodDescriptors.length > 0 && (
              <>
                <div style={{
                  marginTop: 14, padding: 14,
                  background: '#0f1729', borderRadius: 8,
                  border: '1px solid #2a2f45',
                }}>
                  <div style={{ fontSize: 13, color: '#667', marginBottom: 6 }}>
                    Clusters (editable):
                  </div>
                  <textarea
                    rows={8}
                    value={moodDescriptors.join('\n')}
                    onChange={e => {
                      moodTouched.current = true
                      setMoodDescriptors(e.target.value.split('\n'))
                      setMoodApplied(false)
                    }}
                    style={{
                      ...inputStyle, width: '100%', fontSize: 13,
                      lineHeight: 1.6, resize: 'vertical',
                    }}
                  />
                </div>

                <button
                  onClick={applyMood}
                  disabled={moodApplied}
                  style={{
                    ...btnStyle(moodApplied ? '#555' : '#2ecc71'),
                    marginTop: 10, width: '100%',
                  }}
                >
                  {moodApplied ? 'Applied ✓' : 'Apply Mood'}
                </button>
                <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginTop: 8 }}>
                  {status && status.mood_in_count > 0 && status.total_tracks > 0 && moodApplied && (
                    <span style={{ fontSize: 13, color: '#888', flex: 1, textAlign: 'center' }}>
                      {status.mood_in_count}/{status.total_tracks} tracks in-mood
                      ({Math.round(100 * status.mood_in_count / status.total_tracks)}%)
                    </span>
                  )}
                  {moodApplied && (
                    <button onClick={clearMood} style={{ ...btnStyle('#e74c3c'), fontSize: 13, padding: '4px 12px' }}>
                      Clear
                    </button>
                  )}
                </div>
              </>
            )}
          </Card>

          {/* Temperature */}
          <Card>
            <Label>Temperature</Label>
            <Slider
              label="Next Song"
              value={temperature} min={0} max={1} step={0.05}
              leftLabel="0.0 (nearest)"
              rightLabel="1.0 (random)"
              onChange={updateTemperature}
            />
            <Slider
              label="Next Set"
              value={setDist} min={1} max={20} step={0.5}
              leftLabel="1× (adjacent)"
              rightLabel="20× (big jump)"
              onChange={updateSetDist}
            />
          </Card>

          {/* Sets: how long each lasts, and how the DJ moves between them */}
          <Card>
            <Label>Sets</Label>
            <Slider
              label="Set Length"
              value={setMinutes} min={1} max={60} step={1}
              leftLabel="1 min"
              rightLabel="60 min"
              format={v => `${v} min`}
              onChange={updateSetMinutes}
            />
            <Slider
              label="Transition (orbit)"
              value={transition} min={0} max={3} step={0.25}
              leftLabel="abrupt (1 track)"
              rightLabel="gradual (up to 10)"
              format={transitionTracks}
              onChange={updateTransition}
            />
          </Card>
        </div>
      </div>

      {error && (
        <div style={{
          marginTop: 16, padding: '12px 18px', borderRadius: 8,
          background: '#e74c3c22', color: '#e74c3c', fontSize: 15,
        }}>
          {error}
        </div>
      )}

      {orbitViewerOpen && status?.orbit_active && (
        <OrbitViewer
          anchors={status.orbit_anchors}
          progress={status.orbit_progress}
          onClose={() => setOrbitViewerOpen(false)}
        />
      )}
    </div>
  )
}

// ── Components ──────────────────────────────────────────────────────────

function Card({ children, accent }: { children: React.ReactNode; accent?: boolean }) {
  return (
    <div style={{
      background: '#16213e', borderRadius: 12, padding: 22, marginBottom: 18,
      borderLeft: accent ? '4px solid #4a6cf7' : 'none',
    }}>
      {children}
    </div>
  )
}

function Banner({ children, color }: { children: React.ReactNode; color: string }) {
  return (
    <div style={{
      marginBottom: 12, padding: '10px 14px', borderRadius: 8,
      background: `${color}22`, color, fontSize: 14, fontWeight: 600,
      border: `1px solid ${color}55`,
    }}>
      {children}
    </div>
  )
}

function Label({ children }: { children: React.ReactNode }) {
  return <div style={{ fontSize: 15, color: '#888', marginBottom: 8 }}>{children}</div>
}

// What a transition setting means for a typical set change: library
// tracks are about 4 apart in the navigation space, and a transit takes
// (distance × setting) tracks, between 1 and 10.
function transitionTracks(perUnit: number): string {
  const tracks = Math.max(1, Math.min(10, Math.round(4 * perUnit)))
  return tracks === 1 ? '~1 track' : `~${tracks} tracks`
}

function Slider({ label, value, min, max, step, leftLabel, rightLabel, format, onChange }: {
  label: string; value: number; min: number; max: number; step: number
  leftLabel: string; rightLabel: string; onChange: (v: number) => void
  format?: (v: number) => string
}) {
  const displayVal = format ? format(value)
    : Number.isInteger(step) ? String(value) : value.toFixed(2)

  return (
    <div style={{ marginBottom: 18 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 2 }}>
        <Label>{label}</Label>
      </div>
      <div style={{ position: 'relative', height: 32 }}>
        {/* Invisible range input covers the full area for dragging */}
        <input
          type="range" min={min} max={max} step={step}
          value={value}
          onChange={e => onChange(parseFloat(e.target.value))}
          style={{
            position: 'absolute', top: 0, left: 0,
            width: '100%', height: '100%',
            opacity: 0, cursor: 'grab', zIndex: 2,
          }}
        />
        {/* Visual track bar */}
        <div style={{
          position: 'absolute', top: 12, left: 0, right: 0, height: 8,
          background: '#0f1729', borderRadius: 4,
        }}>
          <div style={{
            height: '100%', borderRadius: 4, background: '#4a6cf7',
            width: `${((value - min) / (max - min)) * 100}%`,
          }} />
        </div>
        {/* Value label as the draggable thumb */}
        <div style={{
          position: 'absolute',
          top: 0,
          left: `calc(${((value - min) / (max - min)) * 100}% - 20px)`,
          whiteSpace: 'nowrap',
          fontSize: 14, fontWeight: 700,
          color: '#fff', background: '#4a6cf7',
          borderRadius: 6, padding: '2px 10px',
          pointerEvents: 'none', zIndex: 1,
          minWidth: 24, textAlign: 'center',
        }}>
          {displayVal}
        </div>
      </div>
      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, color: '#555', marginTop: 2 }}>
        <span>{leftLabel}</span>
        <span>{rightLabel}</span>
      </div>
    </div>
  )
}

function formatTime(ms: number): string {
  const s = Math.floor(ms / 1000)
  const m = Math.floor(s / 60)
  const sec = s % 60
  return `${m}:${sec.toString().padStart(2, '0')}`
}

// ── Orbit Viewer ────────────────────────────────────────────────────────

function OrbitViewer({ anchors, progress, onClose }: {
  anchors: OrbitAnchorInfo[]
  progress: OrbitProgress | null
  onClose: () => void
}) {
  const size = 420
  const cx = size / 2
  const cy = size / 2
  const radius = 150
  const coverSize = 56

  const [pos, setPos] = useState({ x: window.innerWidth - size - 60, y: 30 })
  const [dragging, setDragging] = useState(false)
  const [dragOffset, setDragOffset] = useState({ x: 0, y: 0 })

  const onMouseDown = useCallback((e: React.MouseEvent) => {
    setDragging(true)
    setDragOffset({ x: e.clientX - pos.x, y: e.clientY - pos.y })
  }, [pos])

  useEffect(() => {
    if (!dragging) return
    const onMove = (e: MouseEvent) => {
      setPos({ x: e.clientX - dragOffset.x, y: e.clientY - dragOffset.y })
    }
    const onUp = () => setDragging(false)
    window.addEventListener('mousemove', onMove)
    window.addEventListener('mouseup', onUp)
    return () => {
      window.removeEventListener('mousemove', onMove)
      window.removeEventListener('mouseup', onUp)
    }
  }, [dragging, dragOffset])

  // Arrange anchors in a circle
  const positions = anchors.map((_, i) => {
    const angle = (i / anchors.length) * Math.PI * 2 - Math.PI / 2
    return { x: cx + Math.cos(angle) * radius, y: cy + Math.sin(angle) * radius }
  })

  const prevIdx = progress?.prev_index ?? 0
  const curIdx = progress?.current_index ?? 0
  const segProgress = progress?.segment_progress ?? 0
  const phase = progress?.phase ?? 'dwell'
  const completedSegments = new Set(progress?.completed_segments ?? [])

  const [hoverIdx, setHoverIdx] = useState<number | null>(null)

  const dwellElapsed = progress?.dwell_elapsed ?? 0
  const phaseLabel = phase === 'dwell'
    ? `Dwelling (${Math.floor(dwellElapsed / 60)}/${Math.floor((progress?.dwell_duration ?? 900) / 60)}m)`
    : `Transit ${Math.min((progress?.transit_total ?? 10) - Math.max(progress?.transit_remaining ?? 0, 0), progress?.transit_total ?? 10)}/${progress?.transit_total ?? 10}`

  return (
    <div style={{
      position: 'fixed', left: pos.x, top: pos.y, zIndex: 1000,
      background: '#16213e', borderRadius: 12,
      boxShadow: '0 8px 32px rgba(0,0,0,0.5)',
      border: '1px solid #2a3050',
      userSelect: 'none',
    }}>
      {/* Title bar — draggable */}
      <div
        onMouseDown={onMouseDown}
        style={{
          padding: '8px 14px', cursor: 'grab',
          display: 'flex', justifyContent: 'space-between', alignItems: 'center',
          borderBottom: '1px solid #2a3050',
        }}
      >
        <span style={{ fontSize: 13, color: '#888', fontWeight: 600 }}>
          Orbit — <span style={{ color: phase === 'transit' ? '#f0c040' : '#2ecc71' }}>{phaseLabel}</span>
        </span>
        <button
          onClick={onClose}
          style={{
            background: 'none', border: 'none', color: '#666',
            fontSize: 18, cursor: 'pointer', padding: '0 4px',
          }}
        >
          x
        </button>
      </div>

      <div style={{ padding: 16, position: 'relative' }}>
        <svg width={size} height={size}>
          {anchors.map((_, i) => {
            const j = (i + 1) % anchors.length
            const raw_from = positions[i]
            const raw_to = positions[j]

            // Inset endpoints so bars don't hide under album covers
            const dx = raw_to.x - raw_from.x
            const dy = raw_to.y - raw_from.y
            const len = Math.sqrt(dx * dx + dy * dy) || 1
            const insetPx = coverSize / 2 + 4  // half cover + small gap
            const from = {
              x: raw_from.x + (dx / len) * insetPx,
              y: raw_from.y + (dy / len) * insetPx,
            }
            const to = {
              x: raw_to.x - (dx / len) * insetPx,
              y: raw_to.y - (dy / len) * insetPx,
            }

            const isActiveSegment = (i === prevIdx && j === curIdx)
            const isCompleted = completedSegments.has(i)

            if (isActiveSegment && segProgress > 0 && segProgress < 1) {
              // Partially traversed — show progress bar
              const mx = from.x + (to.x - from.x) * segProgress
              const my = from.y + (to.y - from.y) * segProgress
              return (
                <g key={`seg-${i}`}>
                  <line
                    x1={from.x} y1={from.y} x2={mx} y2={my}
                    stroke="#f0c040" strokeWidth={4} strokeLinecap="round"
                  />
                  <line
                    x1={mx} y1={my} x2={to.x} y2={to.y}
                    stroke="#334" strokeWidth={1.5}
                  />
                </g>
              )
            }

            return (
              <line
                key={`seg-${i}`}
                x1={from.x} y1={from.y} x2={to.x} y2={to.y}
                stroke={isCompleted || (isActiveSegment && segProgress >= 1) ? '#f0c040' : '#334'}
                strokeWidth={isCompleted || (isActiveSegment && segProgress >= 1) ? 4 : 1.5}
                strokeLinecap="round"
              />
            )
          })}
        </svg>

        {anchors.map((a, i) => {
          const p = positions[i]
          const isDwelling = (i === curIdx && phase === 'dwell')
          return (
            <div
              key={`cover-${i}`}
              onMouseEnter={() => setHoverIdx(i)}
              onMouseLeave={() => setHoverIdx(null)}
              style={{
                position: 'absolute',
                left: 16 + p.x - coverSize / 2,
                top: 16 + p.y - coverSize / 2,
                width: coverSize, height: coverSize,
                borderRadius: 6,
                border: isDwelling ? '3px solid #2ecc71' : '2px solid #334',
                overflow: 'hidden',
                boxShadow: isDwelling ? '0 0 12px #2ecc7166' : 'none',
                transition: 'border-color 0.3s, box-shadow 0.3s',
                cursor: 'pointer',
              }}
            >
              <img
                src={`${API_HOST}${a.art_url}`}
                alt={a.title}
                style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                draggable={false}
              />
              <div style={{
                position: 'absolute', bottom: 0, left: 0, right: 0,
                background: 'rgba(0,0,0,0.75)', padding: '2px 4px',
                fontSize: 8, color: '#ccc', textAlign: 'center',
                whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis',
              }}>
                {a.artist}
              </div>
            </div>
          )
        })}

        {/* Tooltip on hover */}
        {hoverIdx !== null && anchors[hoverIdx] && (() => {
          const a = anchors[hoverIdx]
          const p = positions[hoverIdx]
          const tipW = 160
          const tipH = 200
          // Position tooltip to avoid going off-screen
          const tipX = p.x > cx ? 16 + p.x - coverSize / 2 - tipW - 8 : 16 + p.x + coverSize / 2 + 8
          const tipY = Math.max(4, Math.min(16 + p.y - tipH / 2, size - tipH + 16))
          return (
            <div style={{
              position: 'absolute',
              left: tipX, top: tipY,
              width: tipW,
              background: 'rgba(10, 14, 28, 0.95)',
              borderRadius: 8,
              border: '1px solid #334',
              overflow: 'hidden',
              pointerEvents: 'none',
              zIndex: 10,
            }}>
              <img
                src={`${API_HOST}${a.art_url}`}
                alt={a.title}
                style={{ width: tipW, height: tipW, objectFit: 'cover' }}
              />
              <div style={{ padding: '6px 8px' }}>
                <div style={{ fontSize: 12, fontWeight: 600, color: '#eee' }}>{a.title}</div>
                <div style={{ fontSize: 11, color: '#999', marginTop: 2 }}>{a.artist}</div>
              </div>
            </div>
          )
        })()}
      </div>
    </div>
  )
}


// ── Styles ───────────────────────────────────────────────────────────────

const inputStyle: React.CSSProperties = {
  padding: '10px 14px', borderRadius: 8,
  border: '1px solid #333', background: '#0f1729',
  color: '#fff', fontSize: 16,
}

function btnStyle(color: string): React.CSSProperties {
  return {
    padding: '10px 20px', borderRadius: 8, border: 'none',
    background: color, color: '#fff', fontSize: 16,
    fontWeight: 600, cursor: 'pointer', whiteSpace: 'nowrap',
  }
}

function smallBtn(color: string): React.CSSProperties {
  return {
    padding: '5px 12px', borderRadius: 6, border: 'none',
    background: color, color: '#fff', fontSize: 13,
    fontWeight: 600, cursor: 'pointer', whiteSpace: 'nowrap',
  }
}

export default App
