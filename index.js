/**
 * Milk (formerly dsh-token-stats)
 *
 * Registers a `token_stats` tool so the model can read token accounting for
 * its own session: total input/output/cache/reasoning tokens, model-call and
 * turn counts, output tokens per second, average time to first token, and a
 * per-turn breakdown of recent turns.
 *
 * The session log is the only source: every call folds the committed
 * `assistant/message`, `assistant/attempt`, `step/start`, and `turn/start`
 * events on demand. Provider-reported usage counts tokens; stream-record
 * timings (time0 + dt deltas) measure the decode window and time to first
 * token. Nothing is cached, so forked and resumed sessions stay correct and
 * plugin unload removes the tool with the registration effect.
 */

/** Stable Loader identity. */
export const name = 'milk'

/** Services this plugin requires. */
export const inject = ['tools']

/** Default number of recent turns detailed by one call. */
const DEFAULT_RECENT_TURNS = 5

/** Ceiling for the `turns` parameter. */
const MAX_RECENT_TURNS = 20

/**
 * Register the token_stats tool.
 * @param {import('@deepseek-ai/cordis').Context} ctx - plugin context.
 */
export function apply(ctx) {
  ctx.tools.register({
    name: 'token_stats',
    description: 'Report token usage and generation-speed statistics for the current session: '
      + 'total input, output, cache, and reasoning tokens; model-call, turn, and step counts; '
      + 'output tokens per second over the streaming window; average time to first token; '
      + 'and a per-turn breakdown of recent turns. Folded from the committed session log, '
      + 'so it covers this session only and never triggers a model call.',
    parameters: {
      type: 'object',
      additionalProperties: false,
      properties: {
        turns: {
          type: 'integer',
          minimum: 1,
          maximum: MAX_RECENT_TURNS,
          description: `How many recent turns to detail (default ${DEFAULT_RECENT_TURNS}, max ${MAX_RECENT_TURNS}).`,
        },
      },
    },
    output: {
      schema: statsValueSchema(),
      render: (_args, value) => [{ type: 'text', text: renderText(value) }],
    },
    async execute(args, exec) {
      const session = exec.agent?.session
      if (session === undefined) {
        throw new Error('token_stats requires an agent Session')
      }
      const recentTurns = normalizeTurns(args?.turns)
      return computeStats(session, recentTurns)
    },
  })
}

// ── Folding ────────────────────────────────────────────────────────────────

/**
 * Fold the session log into the statistics value the tool returns.
 * @param {import('@deepseek-ai/dsh-session').Session} session - live session.
 * @param {number} recentTurns - how many recent turns to detail.
 * @returns {object} JSON value matching the output schema.
 */
function computeStats(session, recentTurns) {
  const totals = {
    inputTokens: 0,
    outputTokens: 0,
    reasoningTokens: 0,
    cacheReadTokens: 0,
    cacheWriteTokens: 0,
    totalTokens: 0,
    modelCalls: 0,
    assistantMessages: 0,
    failedAttempts: 0,
    turns: 0,
    steps: 0,
  }
  /** @type {Map<number, TurnAccumulator>} */
  const turnAccumulators = new Map()
  let stepStartMs = null
  let decodeMsTotal = 0
  let ttftMsTotal = 0
  let ttftSamples = 0
  let firstMs = null
  let lastMs = null

  for (const event of session.ownEvents()) {
    const time = typeof event.time === 'number' ? event.time : null
    if (time !== null) {
      if (firstMs === null) firstMs = time
      lastMs = time
    }
    const data = event.data
    switch (event.type) {
      case 'turn/start':
        totals.turns++
        break
      case 'step/start':
        totals.steps++
        stepStartMs = time
        break
      case 'assistant/attempt':
        totals.failedAttempts++
        break
      case 'assistant/message': {
        totals.assistantMessages++
        const turn = turnAccumulator(turnAccumulators, data.turn)
        const usage = data.usage
        if (usage !== undefined && usage !== null) {
          totals.modelCalls++
          addUsage(totals, usage)
          turn.inputTokens += count(usage.inputTokens)
          turn.outputTokens += count(usage.outputTokens)
          turn.totalTokens += usageTotal(usage)
          turn.modelCalls++
        }
        const timing = streamTiming(data.stream)
        if (timing !== null) {
          decodeMsTotal += timing.decodeMs
          turn.decodeMs += timing.decodeMs
          if (stepStartMs !== null && timing.firstMs >= stepStartMs) {
            const ttftMs = timing.firstMs - stepStartMs
            ttftMsTotal += ttftMs
            ttftSamples++
            turn.ttftMsTotal += ttftMs
            turn.ttftSamples++
          }
        }
        stepStartMs = null
        break
      }
      default:
        break
    }
  }

  const recentTurnsList = [...turnAccumulators.values()]
    .sort((a, b) => b.turn - a.turn)
    .slice(0, recentTurns)
    .reverse()
    .map(turnView)

  const value = {
    sessionId: String(session.id),
    totals,
    rates: {
      outputTokensPerSecond: rate(totals.outputTokens, decodeMsTotal),
      averageTtftMs: ttftSamples > 0 ? ttftMsTotal / ttftSamples : null,
      totalDecodeMs: decodeMsTotal > 0 ? decodeMsTotal : null,
      ttftSamples: ttftSamples > 0 ? ttftSamples : null,
    },
    recentTurns: recentTurnsList,
  }
  const createdAt = session.header?.createdAt
  if (typeof createdAt === 'number') {
    const end = lastMs ?? Date.now()
    value.createdAt = createdAt
    value.elapsedMs = Math.max(0, end - createdAt)
  }
  try {
    const context = session.requestContext?.()
    if (context !== undefined && context !== null) {
      if (typeof context.provider === 'string') value.provider = context.provider
      if (typeof context.model === 'string') value.model = context.model
    }
  } catch {
    // Route metadata is best-effort; never fail the stats call over it.
  }
  return value
}

/**
 * Timing facts of one assistant stream record set.
 * @param {unknown} stream - the event's AssistantStreamRecord array.
 * @returns {{ firstMs: number, lastMs: number, decodeMs: number } | null}
 */
function streamTiming(stream) {
  if (!Array.isArray(stream) || stream.length === 0) return null
  let firstMs = null
  let lastMs = null
  for (const record of stream) {
    if (record === null || typeof record !== 'object') continue
    if (record.type === 'chunk') {
      const time = record.time
      if (typeof time !== 'number') continue
      firstMs = firstMs === null ? time : Math.min(firstMs, time)
      lastMs = lastMs === null ? time : Math.max(lastMs, time)
      continue
    }
    const time0 = record.time0
    if (typeof time0 !== 'number') continue
    // Each chunk after the first sits dt[i-1] ms after its predecessor.
    let end = time0
    if (Array.isArray(record.dt)) {
      for (const gap of record.dt) {
        if (typeof gap === 'number') end += Math.max(0, gap)
      }
    }
    firstMs = firstMs === null ? time0 : Math.min(firstMs, time0)
    lastMs = lastMs === null ? end : Math.max(lastMs, end)
  }
  if (firstMs === null || lastMs === null) return null
  return { firstMs, lastMs, decodeMs: Math.max(0, lastMs - firstMs) }
}

/** @param {Map<number, TurnAccumulator>} map @param {number} turn */
function turnAccumulator(map, turn) {
  let entry = map.get(turn)
  if (entry === undefined) {
    entry = {
      turn,
      inputTokens: 0,
      outputTokens: 0,
      totalTokens: 0,
      modelCalls: 0,
      decodeMs: 0,
      ttftMsTotal: 0,
      ttftSamples: 0,
    }
    map.set(turn, entry)
  }
  return entry
}

/** @param {object} totals @param {object} usage */
function addUsage(totals, usage) {
  totals.inputTokens += count(usage.inputTokens)
  totals.outputTokens += count(usage.outputTokens)
  totals.reasoningTokens += count(usage.reasoningTokens)
  totals.cacheReadTokens += count(usage.cacheReadTokens)
  totals.cacheWriteTokens += count(usage.cacheWriteTokens)
  totals.totalTokens += usageTotal(usage)
}

/** @param {object} usage */
function usageTotal(usage) {
  if (typeof usage.totalTokens === 'number' && usage.totalTokens >= 0) return usage.totalTokens
  return count(usage.inputTokens) + count(usage.outputTokens)
}

/** @param {unknown} value @returns {number} */
function count(value) {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : 0
}

/**
 * Output tokens per second over a decode window.
 * @param {number} outputTokens @param {number} decodeMs @returns {number | null}
 */
function rate(outputTokens, decodeMs) {
  if (outputTokens <= 0 || decodeMs <= 0) return null
  return outputTokens / (decodeMs / 1000)
}

/** @param {number | undefined} value @returns {number} */
function normalizeTurns(value) {
  if (typeof value !== 'number' || !Number.isInteger(value) || value < 1) return DEFAULT_RECENT_TURNS
  return Math.min(value, MAX_RECENT_TURNS)
}

/** @param {TurnAccumulator} turn */
function turnView(turn) {
  const view = {
    turn: turn.turn,
    inputTokens: turn.inputTokens,
    outputTokens: turn.outputTokens,
    totalTokens: turn.totalTokens,
    modelCalls: turn.modelCalls,
  }
  if (turn.decodeMs > 0) {
    view.decodeMs = turn.decodeMs
    const tokensPerSecond = rate(turn.outputTokens, turn.decodeMs)
    if (tokensPerSecond !== null) view.tokensPerSecond = tokensPerSecond
  }
  if (turn.ttftSamples > 0) view.averageTtftMs = turn.ttftMsTotal / turn.ttftSamples
  return view
}

// ── Presentation ───────────────────────────────────────────────────────────

/** @returns {object} JSON schema of the tool value. */
function statsValueSchema() {
  const integer = { type: 'integer' }
  const number = { type: 'number' }
  return {
    type: 'object',
    additionalProperties: false,
    required: ['sessionId', 'totals', 'rates', 'recentTurns'],
    properties: {
      sessionId: { type: 'string' },
      createdAt: { ...integer, description: 'Session creation time, epoch ms.' },
      elapsedMs: { ...integer, description: 'Wall time from creation to the last logged event.' },
      provider: { type: 'string', description: 'Provider of the newest request route, when known.' },
      model: { type: 'string', description: 'Model of the newest request route, when known.' },
      totals: {
        type: 'object',
        additionalProperties: false,
        required: [
          'inputTokens', 'outputTokens', 'reasoningTokens', 'cacheReadTokens',
          'cacheWriteTokens', 'totalTokens', 'modelCalls', 'assistantMessages',
          'failedAttempts', 'turns', 'steps',
        ],
        properties: {
          inputTokens: integer,
          outputTokens: integer,
          reasoningTokens: integer,
          cacheReadTokens: integer,
          cacheWriteTokens: integer,
          totalTokens: integer,
          modelCalls: integer,
          assistantMessages: integer,
          failedAttempts: integer,
          turns: integer,
          steps: integer,
        },
      },
      rates: {
        type: 'object',
        additionalProperties: false,
        required: ['outputTokensPerSecond', 'averageTtftMs', 'totalDecodeMs', 'ttftSamples'],
        properties: {
          outputTokensPerSecond: { ...number, description: 'Output tokens divided by total streaming decode time; null when unmeasurable.' },
          averageTtftMs: { ...number, description: 'Mean step-start to first-token latency in ms; null when unmeasured.' },
          totalDecodeMs: integer,
          ttftSamples: integer,
        },
      },
      recentTurns: {
        type: 'array',
        items: {
          type: 'object',
          additionalProperties: false,
          required: ['turn', 'inputTokens', 'outputTokens', 'totalTokens', 'modelCalls'],
          properties: {
            turn: integer,
            inputTokens: integer,
            outputTokens: integer,
            totalTokens: integer,
            modelCalls: integer,
            decodeMs: integer,
            tokensPerSecond: number,
            averageTtftMs: number,
          },
        },
      },
    },
  }
}

/**
 * Render the value as a compact text summary for the model.
 * @param {object} value - the tool value.
 * @returns {string} plain-text summary.
 */
function renderText(value) {
  const lines = []
  const header = [`Token stats for session ${shortId(value.sessionId)}`]
  if (typeof value.createdAt === 'number') {
    header.push(`started ${new Date(value.createdAt).toISOString()}`)
    if (typeof value.elapsedMs === 'number') header.push(`elapsed ${formatDuration(value.elapsedMs)}`)
  }
  if (value.provider !== undefined || value.model !== undefined) {
    header.push(`route ${value.provider ?? '?'}/${value.model ?? '?'}`)
  }
  lines.push(header.join(', '))

  const totals = value.totals
  lines.push(
    `Totals: ${totals.inputTokens.toLocaleString('en-US')} input, `
    + `${totals.outputTokens.toLocaleString('en-US')} output tokens `
    + `(reported total ${totals.totalTokens.toLocaleString('en-US')}; `
    + `cache read ${totals.cacheReadTokens.toLocaleString('en-US')}, `
    + `cache write ${totals.cacheWriteTokens.toLocaleString('en-US')}, `
    + `reasoning ${totals.reasoningTokens.toLocaleString('en-US')})`,
  )
  lines.push(
    `Activity: ${plural(totals.modelCalls, 'model call')}, ${plural(totals.assistantMessages, 'assistant message')}, `
    + `${plural(totals.failedAttempts, 'failed attempt')}, ${plural(totals.turns, 'turn')}, ${plural(totals.steps, 'step')}`,
  )

  const rates = value.rates
  const speedParts = []
  if (rates.outputTokensPerSecond !== null && rates.outputTokensPerSecond !== undefined) {
    speedParts.push(`${rates.outputTokensPerSecond.toFixed(1)} output tokens/s over ${formatDuration(rates.totalDecodeMs ?? 0)} of streaming`)
  } else {
    speedParts.push('generation speed unmeasured')
  }
  if (rates.averageTtftMs !== null && rates.averageTtftMs !== undefined) {
    speedParts.push(`avg time to first token ${Math.round(rates.averageTtftMs)} ms (${plural(rates.ttftSamples, 'sample')})`)
  }
  lines.push(`Speed: ${speedParts.join('; ')}`)

  if (value.recentTurns.length > 0) {
    lines.push('Recent turns:')
    for (const turn of value.recentTurns) {
      const parts = [
        `turn ${turn.turn}: ${turn.inputTokens.toLocaleString('en-US')} in / `
        + `${turn.outputTokens.toLocaleString('en-US')} out tokens, ${plural(turn.modelCalls, 'call')}`,
      ]
      if (turn.tokensPerSecond !== undefined) parts.push(`${turn.tokensPerSecond.toFixed(1)} tok/s`)
      if (turn.averageTtftMs !== undefined) parts.push(`TTFT ${Math.round(turn.averageTtftMs)} ms`)
      lines.push(`  ${parts.join(', ')}`)
    }
  } else {
    lines.push('Recent turns: none recorded yet')
  }
  return lines.join('\n')
}

/**
 * Count with a pluralized noun.
 * @param {number} n @param {string} noun @returns {string}
 */
function plural(n, noun) {
  return `${n} ${noun}${n === 1 ? '' : 's'}`
}

/** @param {string} id */
function shortId(id) {
  return id.length > 12 ? `${id.slice(0, 8)}…` : id
}

/** @param {number} ms */
function formatDuration(ms) {
  if (!Number.isFinite(ms) || ms < 0) return '0 ms'
  if (ms < 1000) return `${Math.round(ms)} ms`
  const seconds = ms / 1000
  if (seconds < 60) return `${seconds.toFixed(1)} s`
  const minutes = Math.floor(seconds / 60)
  const rest = Math.round(seconds % 60)
  if (minutes < 60) return `${minutes}m ${rest}s`
  const hours = Math.floor(minutes / 60)
  return `${hours}h ${minutes % 60}m`
}
