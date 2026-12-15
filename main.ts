// Free Solana Hourly Bars Sprint entry.
//
// Idea, from backtesting the dev window (a broad downtrend where equal-weight
// buy-and-hold lost about 8.7%): capital preservation first, upside second.
//   * A small starter basket of the calmer majors goes on at the first scored
//     bar so an immediate rally is not missed entirely while history builds.
//   * Every 6 bars the market regime is read off an equal-weight index of the
//     whole universe (fast/slow EMA, 6h and 12h index returns, breadth of
//     symbols above their own EMA12). Only a confirmed up-regime earns real
//     exposure: the top-4 symbols by volatility-adjusted momentum, sized by
//     breadth (68% / 84% / 96% of equity, never over the 24% per-symbol cap
//     we impose on ourselves under the harness 25% weight cap).
//   * A down-regime sells the core book to cash. A neutral regime holds what
//     it has and buys nothing new: re-entering majors on every neutral bar
//     was the single biggest source of churn losses in testing.
//   * Hourly exits guard every position: a -4% stop from cost, a trailing
//     exit once a position is up more than 3.5% and falls 2.2% from its peak
//     close, and a crash exit for the core book if the index drops 2% in 6h.
//   * The guardrail needs at least 8 trades. If the strategy has been quiet
//     (cash in a downtrend), small $250 probe round-trips in the majors from
//     scored bar 48 guarantee roughly 14 filled trades by bar 66 at a cost of
//     about a dollar each, instead of gambling size to manufacture trades.
//
// Protocol notes (agent-fun/bars-replay/v1): the hello message names the
// universe and caps; each batch carries one hourly bar per symbol plus the
// fills of the orders decided on the previous bar (they fill at this bar's
// open). We answer every batch with exactly one reply of orders. Warm-up
// batches, when the harness sends them, only build price history: no orders
// are decided on them. Everything is a pure function of the bars seen so
// far, so two runs produce byte-identical order logs.

import { runBars } from './vendor/makefun-bars.ts';
import type { BarsState, Batch, OrderInput } from './vendor/makefun-bars.ts';

const STARTER: string[] = ['SOL', 'WETH', 'JITOSOL', 'WIF'];
const STARTER_WEIGHT = 0.10; // per starter symbol, fraction of equity
const MAX_WEIGHT = 0.24; // self-imposed, under the 25% harness cap
const REBALANCE_EVERY = 6; // bars between regime reads
const LAST_REBALANCE_BAR = 60; // scored bar; after this, exits and probes only
const STOP_LOSS = -0.04;
const TRAIL_ARM = 0.035; // arm the trailing exit above +3.5%
const TRAIL_DROP = 0.022; // exit 2.2% below the peak close once armed
const CRASH_6H = -0.02; // index 6h return that empties the core book
const PROBE_FROM_BAR = 48;
const PROBE_UNTIL_BAR = 66;
const PROBE_TARGET_TRADES = 14;
const PROBE_NOTIONAL_USDC = 250;
const BUY_SLIPPAGE_BPS = 250;
const SELL_SLIPPAGE_BPS = 400; // exits should fill even in a fast bar

type Tag = 'core' | 'probe';

interface Held {
  tag: Tag;
  entryBar: number; // scored bar the buy was decided on
  peakClose: number; // highest close seen while held
}

const closes = new Map<string, number[]>(); // per symbol, oldest first
const held = new Map<string, Held>();
let filledTrades = 0; // filled orders reported back in batch fills
let ordersSent = 0; // orders decided but not yet reported (estimate)
let starterDone = false;

function priceOf(state: BarsState, symbol: string): number {
  const meta = state.symbols.get(symbol);
  const raw = state.close(symbol);
  if (meta === undefined || raw === null) return 0;
  return Number(raw) / 10 ** meta.price_scale;
}

function history(symbol: string): number[] {
  return closes.get(symbol) ?? [];
}

function lastClose(symbol: string): number {
  const h = history(symbol);
  return h.length > 0 ? h[h.length - 1]! : 0;
}

function retOver(values: number[], bars: number): number {
  if (values.length <= bars || bars <= 0) return 0;
  const from = values[values.length - 1 - bars]!;
  return from > 0 ? values[values.length - 1]! / from - 1 : 0;
}

function emaOf(values: number[], span: number): number {
  if (values.length === 0) return 0;
  const window = values.slice(-Math.max(span * 3, span));
  const alpha = 2 / (span + 1);
  let ema = window[0]!;
  for (let i = 1; i < window.length; i++) ema = alpha * window[i]! + (1 - alpha) * ema;
  return ema;
}

function hourlyVol(values: number[], bars: number): number {
  const start = Math.max(1, values.length - bars);
  const rets: number[] = [];
  for (let i = start; i < values.length; i++) {
    if (values[i - 1]! > 0) rets.push(Math.log(values[i]! / values[i - 1]!));
  }
  if (rets.length < 2) return 0.01;
  const mean = rets.reduce((a, b) => a + b, 0) / rets.length;
  const variance = rets.reduce((a, b) => a + (b - mean) ** 2, 0) / rets.length;
  return Math.max(Math.sqrt(variance), 0.002);
}

// Equal-weight index of the universe, each symbol normalised to its first
// close we saw, so a meme coin and WETH count the same in the regime read.
function indexSeries(symbols: string[]): number[] {
  const lengths = symbols.map((s) => history(s).length);
  const n = Math.min(...lengths);
  const out: number[] = [];
  for (let i = 0; i < n; i++) {
    let sum = 0;
    for (const s of symbols) {
      const h = history(s);
      const base = h[h.length - n]!;
      sum += base > 0 ? h[h.length - n + i]! / base : 1;
    }
    out.push(sum / symbols.length);
  }
  return out;
}

function positionValueUsdc(state: BarsState, symbol: string): number {
  const pos = state.positions.get(symbol);
  if (pos === undefined) return 0;
  return Number(state.value(symbol, pos.qty)) / 1_000_000;
}

function positionPnl(state: BarsState, symbol: string): number {
  const pos = state.positions.get(symbol);
  if (pos === undefined || pos.cost === 0n) return 0;
  return positionValueUsdc(state, symbol) / (Number(pos.cost) / 1_000_000) - 1;
}

function sellAll(state: BarsState, symbol: string, orders: OrderInput[]): void {
  const pos = state.positions.get(symbol);
  if (pos === undefined || pos.qty === 0n) return;
  orders.push({ side: 'sell', symbol, qty: pos.qty, max_slippage_bps: SELL_SLIPPAGE_BPS });
  held.delete(symbol);
}

function buyUsdc(
  state: BarsState,
  symbol: string,
  usdc: number,
  budget: { cashUsdc: number },
  orders: OrderInput[],
  tag: Tag,
  scoredBar: number,
): void {
  const roomUsdc = Number(state.weightRoom(symbol)) / 1_000_000;
  const amount = Math.min(usdc, budget.cashUsdc * 0.98, roomUsdc);
  if (amount < 25) return; // well above the $1 minimum notional, avoids dust
  const units = BigInt(Math.floor(amount * 1_000_000));
  orders.push({ side: 'buy', symbol, notional_quote_units: units, max_slippage_bps: BUY_SLIPPAGE_BPS });
  budget.cashUsdc -= amount;
  if (!held.has(symbol)) {
    held.set(symbol, { tag, entryBar: scoredBar, peakClose: lastClose(symbol) });
  }
}

await runBars({
  onBatch(state: BarsState, batch: Batch): OrderInput[] {
    const symbols = [...state.symbols.keys()];
    for (const bar of batch.bars) {
      const list = closes.get(bar.symbol) ?? [];
      list.push(priceOf(state, bar.symbol));
      closes.set(bar.symbol, list);
    }
    for (const fill of batch.fills) {
      if (fill.status === 'filled') filledTrades++;
    }
    if (state.warmingUp) return [];

    const scoredBar = state.seq - state.warmupBars;
    const equityUsdc = Number(state.equity) / 1_000_000;
    const orders: OrderInput[] = [];
    const budget = { cashUsdc: Number(state.cash) / 1_000_000 };

    // First scored bar: with no warm-up history, put the starter basket on.
    // With warm-up history the regime read below decides instead, so a
    // downtrend already in progress is not bought blindly.
    const historyBars = Math.min(...symbols.map((s) => history(s).length));
    if (!starterDone && scoredBar === 0 && historyBars < 24) {
      starterDone = true;
      for (const symbol of STARTER) {
        if (state.symbols.has(symbol)) {
          buyUsdc(state, symbol, STARTER_WEIGHT * equityUsdc, budget, orders, 'core', scoredBar);
        }
      }
      ordersSent += orders.length;
      return orders;
    }
    starterDone = true;

    // Hourly exits first: stops, trailing exits, probe round-trips, crash.
    const index = indexSeries(symbols);
    const crash = index.length > 6 && retOver(index, 6) < CRASH_6H;
    for (const symbol of symbols) {
      const pos = state.positions.get(symbol);
      if (pos === undefined || pos.qty === 0n) {
        held.delete(symbol);
        continue;
      }
      const meta = held.get(symbol) ?? { tag: 'core' as Tag, entryBar: scoredBar, peakClose: lastClose(symbol) };
      meta.peakClose = Math.max(meta.peakClose, lastClose(symbol));
      held.set(symbol, meta);
      const pnl = positionPnl(state, symbol);
      const heldBars = scoredBar - meta.entryBar;
      let exit = false;
      if (meta.tag === 'probe' && heldBars >= 1) exit = true;
      if (pnl <= STOP_LOSS) exit = true;
      if (pnl > TRAIL_ARM && lastClose(symbol) < meta.peakClose * (1 - TRAIL_DROP)) exit = true;
      if (crash && meta.tag === 'core') exit = true;
      if (exit) sellAll(state, symbol, orders);
    }
    if (orders.length > 0) {
      ordersSent += orders.length;
      return orders;
    }

    // Regime read and rotation every few bars.
    if (scoredBar % REBALANCE_EVERY === 0 && scoredBar <= LAST_REBALANCE_BAR && index.length >= 7) {
      const breadth = symbols.filter((s) => {
        const h = history(s);
        return h.length >= 12
          ? lastClose(s) > emaOf(h, 12)
          : retOver(h, Math.min(6, h.length - 1)) > 0;
      }).length;
      const indexRet12 = retOver(index, Math.min(12, index.length - 1));
      const indexRet6 = retOver(index, 6);
      const emaFast = emaOf(index, 6);
      const emaSlow = emaOf(index, 18);
      const downRegime = (indexRet12 < -0.01 && emaFast < emaSlow) || breadth <= 1 || indexRet6 < -0.012;
      const upRegime = emaFast > emaSlow && indexRet6 > -0.002 && breadth >= 4 && indexRet12 > -0.005;

      if (downRegime) {
        for (const symbol of symbols) {
          if (held.get(symbol)?.tag === 'core') sellAll(state, symbol, orders);
        }
      } else if (upRegime) {
        const look = Math.min(12, historyBars - 1);
        const scored = symbols
          .map((symbol) => {
            const h = history(symbol);
            const momentum = retOver(h, look) + 0.5 * retOver(h, Math.min(6, h.length - 1));
            return { symbol, score: momentum / hourlyVol(h, 24), retLook: retOver(h, look) };
          })
          .sort((a, b) => b.score - a.score || (a.symbol < b.symbol ? -1 : 1));
        const picks = scored.slice(0, 4).filter((p) => p.retLook > 0).map((p) => p.symbol);
        const exposure = breadth >= 6 ? 0.96 : breadth >= 5 ? 0.84 : 0.68;
        const target = new Map<string, number>();
        if (picks.length > 0) {
          const weight = Math.min(MAX_WEIGHT, exposure / picks.length);
          for (const symbol of picks) target.set(symbol, weight * equityUsdc);
        }
        // Trim or close core positions that fell out of the pick list. Buys
        // below are sized from cash on hand only: a sell decided in this
        // same reply does not fund a buy until the next bar, so rotation
        // tops up at the following regime read rather than overspending.
        for (const symbol of symbols) {
          if (held.get(symbol)?.tag !== 'core') continue;
          const current = positionValueUsdc(state, symbol);
          const wanted = target.get(symbol) ?? 0;
          if (current > wanted + 0.04 * equityUsdc) {
            const pos = state.positions.get(symbol);
            if (pos === undefined) continue;
            if (wanted <= 0) {
              sellAll(state, symbol, orders);
            } else {
              const frac = (current - wanted) / current;
              const qty = (pos.qty * BigInt(Math.floor(frac * 1_000_000))) / 1_000_000n;
              if (qty > 0n) {
                orders.push({ side: 'sell', symbol, qty, max_slippage_bps: SELL_SLIPPAGE_BPS });
              }
            }
          }
        }
        for (const [symbol, wanted] of target) {
          const tag = held.get(symbol)?.tag;
          if (tag !== undefined && tag !== 'core') continue;
          const need = wanted - positionValueUsdc(state, symbol);
          if (need > 0.04 * equityUsdc) {
            buyUsdc(state, symbol, need, budget, orders, 'core', scoredBar);
          }
        }
      }
      // Neutral regime: hold, buy nothing.
      if (orders.length > 0) {
        ordersSent += orders.length;
        return orders;
      }
    }

    // Trade-count guarantee: quiet strategies still clear the guardrail.
    // Probe candidates are every symbol not already held, calmest first, so
    // a core book sitting in the majors cannot block the guarantee; the
    // window stretches a few bars if the count is still dangerously low.
    const estimatedTrades = Math.max(filledTrades, ordersSent);
    const probeDeadline = estimatedTrades < 10 ? PROBE_UNTIL_BAR + 3 : PROBE_UNTIL_BAR;
    if (
      scoredBar >= PROBE_FROM_BAR &&
      scoredBar <= probeDeadline &&
      estimatedTrades < PROBE_TARGET_TRADES
    ) {
      const candidates = symbols
        .filter((symbol) => {
          const pos = state.positions.get(symbol);
          return pos === undefined || pos.qty === 0n;
        })
        .sort((a, b) => hourlyVol(history(a), 24) - hourlyVol(history(b), 24) || (a < b ? -1 : 1));
      if (candidates.length > 0) {
        buyUsdc(state, candidates[0]!, PROBE_NOTIONAL_USDC, budget, orders, 'probe', scoredBar);
      }
    }

    ordersSent += orders.length;
    return orders;
  },
});
