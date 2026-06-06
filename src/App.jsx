import { useState, useEffect, useRef, useCallback, useMemo } from "react";
import { LineChart, Line, XAxis, YAxis, Tooltip, ReferenceLine, ResponsiveContainer } from "recharts";

// ── Constants ─────────────────────────────────────────────────────────────────
const SYMBOL      = "CRASH1000";
const WS_URL      = "wss://ws.binaryws.com/websockets/v3?app_id=1089";
const MAX_TICKS   = 400;
const SHOW_TICKS  = 120;
const KNN_K       = 7;
const MIN_RESOLVED = 3;
const AUTO_COOL   = 40;

// ── Colours ───────────────────────────────────────────────────────────────────
const C = {
  bg:"#070b14", panel:"#0d1321", card:"#111827", border:"#1e293b",
  text:"#e2e8f0", muted:"#4b5563", accent:"#3b82f6",
  green:"#22c55e", red:"#ef4444", yellow:"#f59e0b",
  purple:"#a78bfa", cyan:"#06b6d4", teal:"#14b8a6", orange:"#f97316"
};

// ── Style helpers ─────────────────────────────────────────────────────────────
const sc = { background:C.card, border:`1px solid ${C.border}`, borderRadius:10, padding:16 };
const si = { background:"#1a2235", border:`1px solid ${C.border}`, color:C.text, borderRadius:6, padding:"8px 11px", fontSize:13, width:"100%", outline:"none", boxSizing:"border-box" };
const sb = (bg=C.accent, dis=false) => ({ background:bg, color:"#fff", border:"none", borderRadius:7, padding:"8px 16px", cursor:dis?"not-allowed":"pointer", fontSize:13, fontWeight:600, opacity:dis?0.45:1, transition:"opacity .15s" });
const probColor = p => p >= 70 ? C.green : p >= 55 ? C.yellow : C.red;

// ── EMA ───────────────────────────────────────────────────────────────────────
function calcEMA(prices, period) {
  if (!prices || prices.length < period) return null;
  const k = 2 / (period + 1);
  let v = prices.slice(0, period).reduce((a,b) => a+b, 0) / period;
  for (let i = period; i < prices.length; i++) v = prices[i]*k + v*(1-k);
  return parseFloat(v.toFixed(5));
}
function calcEMASeries(prices, period) {
  const r = prices.map(() => null);
  if (!prices || prices.length < period) return r;
  const k = 2/(period+1);
  let v = prices.slice(0,period).reduce((a,b)=>a+b,0)/period;
  r[period-1] = parseFloat(v.toFixed(5));
  for (let i = period; i < prices.length; i++) { v = prices[i]*k+v*(1-k); r[i] = parseFloat(v.toFixed(5)); }
  return r;
}

// ── Feature extraction ────────────────────────────────────────────────────────
// Converts raw market conditions into a normalised 0-1 vector for KNN comparison
function extractFeatures(cond, prices = []) {
  // How recently did a spike happen? (1 = just now, 0 = long ago / never)
  const spikeScore =
    cond.ticksSinceSpike <  5 ? 1.00 :
    cond.ticksSinceSpike < 10 ? 0.82 :
    cond.ticksSinceSpike < 20 ? 0.55 :
    cond.ticksSinceSpike < 50 ? 0.25 : 0;

  // How close is price to a S&R level? (1 = right on it)
  const srScore =
    cond.nearSRDist === null   ? 0    :
    cond.nearSRDist < 0.10     ? 1.00 :
    cond.nearSRDist < 0.30     ? 0.75 :
    cond.nearSRDist < 0.70     ? 0.40 : 0.10;

  // Short-term momentum from last 5 ticks (-1 falling, +1 rising)
  const last5 = prices.slice(-5);
  const rawMom = last5.length >= 2 ? (last5[last5.length-1] - last5[0]) / last5[0] * 100 : 0;
  const momentum = Math.max(-1, Math.min(1, rawMom / 0.3));

  // EMA divergence — how far apart are the two lines?
  const emaDivPct = cond.emaFastVal && cond.emaSlowVal
    ? Math.abs(cond.emaFastVal - cond.emaSlowVal) / cond.emaSlowVal * 100 : 0;
  const emaDivNorm = Math.min(1, emaDivPct / 0.05);

  return {
    emaRel:    cond.emaRelation || 0,   // -1 (bearish) or 1 (bullish)
    spikeScore,                          // 0–1
    srScore,                             // 0–1
    momentum,                            // -1–1
    emaDivNorm,                          // 0–1
  };
}

// ── KNN similarity (0 = totally different, 1 = identical) ────────────────────
function featureSimilarity(a, b) {
  // Weighted Euclidean distance; weights reflect how important each feature is
  const W = { emaRel:0.35, spikeScore:0.30, srScore:0.20, momentum:0.10, emaDivNorm:0.05 };
  const dist = Object.keys(W).reduce((s,k) => s + W[k] * Math.pow((a[k]||0)-(b[k]||0), 2), 0);
  return Math.max(0, 1 - Math.sqrt(dist));
}

// ── Probability engine (KNN) ──────────────────────────────────────────────────
function knnProbability(currentFeatures, history, k = KNN_K) {
  const resolved = history.filter(t => t.outcome);
  if (resolved.length < MIN_RESOLVED) return null;

  // Score and rank by similarity
  const scored = resolved
    .map(t => ({ ...t, sim: featureSimilarity(currentFeatures, t.features) }))
    .sort((a,b) => b.sim - a.sim)
    .slice(0, Math.min(k, resolved.length));

  const totalSim = scored.reduce((s,t) => s + t.sim, 0);
  if (totalSim === 0) return null;

  // Weighted win rate
  const weightedWins = scored.reduce((s,t) => s + t.sim * (t.outcome === "win" ? 1 : 0), 0);
  const prob = weightedWins / totalSim;

  // Suggest the action taken in the most similar winning trades
  const winners  = scored.filter(t => t.outcome === "win");
  const buyWins  = winners.filter(t => t.action === "BUY").length;
  const sellWins = winners.filter(t => t.action === "SELL").length;
  const suggestedAction = prob >= 0.50 ? (buyWins >= sellWins ? "BUY" : "SELL") : null;

  return {
    probability: parseFloat((prob * 100).toFixed(1)),
    topSimilarity: parseFloat(((scored[0]?.sim||0) * 100).toFixed(1)),
    basedOn: scored.length,
    totalResolved: resolved.length,
    suggestedAction,
  };
}

// ── Performance breakdown by condition ───────────────────────────────────────
function buildPerfStats(history) {
  const resolved = history.filter(t => t.outcome);
  if (resolved.length < 2) return null;
  const wr = sub => sub.length ? { rate: parseFloat((sub.filter(t=>t.outcome==="win").length/sub.length*100).toFixed(1)), n: sub.length } : null;
  return {
    overall:    wr(resolved),
    afterSpike: wr(resolved.filter(t => t.features.spikeScore >= 0.50)),
    noSpike:    wr(resolved.filter(t => t.features.spikeScore <  0.50)),
    emaBull:    wr(resolved.filter(t => t.features.emaRel ===  1)),
    emaBear:    wr(resolved.filter(t => t.features.emaRel === -1)),
    nearSR:     wr(resolved.filter(t => t.features.srScore >= 0.40)),
    farSR:      wr(resolved.filter(t => t.features.srScore <  0.40)),
    buyTrades:  wr(resolved.filter(t => t.action === "BUY")),
    sellTrades: wr(resolved.filter(t => t.action === "SELL")),
  };
}

// ── Small UI components ───────────────────────────────────────────────────────
const SpikeDot = ({ cx, cy, payload }) =>
  payload?.isSpike ? <circle cx={cx} cy={cy} r={5} fill={C.red} stroke="#fff" strokeWidth={1.2} /> : null;

function ProbGauge({ prob }) {
  if (!prob) return null;
  const col   = probColor(prob.probability);
  const label = prob.probability >= 70 ? "✅ HIGH PROBABILITY" : prob.probability >= 55 ? "⚡ MODERATE" : "⚠️ LOW — WAIT";
  return (
    <div style={{ ...sc, borderColor: col+"55", marginBottom:14 }}>
      <div style={{ display:"flex", justifyContent:"space-between", alignItems:"center", marginBottom:8 }}>
        <span style={{ fontSize:11, fontWeight:700, color:col, letterSpacing:0.5 }}>🎯 PROBABILITY ENGINE</span>
        <span style={{ fontSize:10, color:C.muted }}>
          {prob.basedOn} similar trade{prob.basedOn!==1?"s":""} / {prob.totalResolved} total
        </span>
      </div>
      <div style={{ marginBottom:8 }}>
        <div style={{ display:"flex", justifyContent:"space-between", alignItems:"flex-end", marginBottom:5 }}>
          <span style={{ fontSize:12, color:C.muted }}>Win probability</span>
          <span style={{ fontSize:28, fontWeight:900, color:col, lineHeight:1 }}>{prob.probability}%</span>
        </div>
        <div style={{ background:"#1a2235", borderRadius:6, height:10, overflow:"hidden" }}>
          <div style={{ width:`${prob.probability}%`, height:"100%", background:`linear-gradient(90deg,${col}77,${col})`, borderRadius:6, transition:"width .5s ease" }} />
        </div>
      </div>
      <div style={{ display:"flex", justifyContent:"space-between", fontSize:11, marginTop:4 }}>
        <span style={{ color:col, fontWeight:600 }}>{label}</span>
        {prob.suggestedAction && (
          <span style={{ color: prob.suggestedAction==="BUY" ? C.green : C.red, fontWeight:700 }}>
            Suggested: {prob.suggestedAction}
          </span>
        )}
      </div>
      <div style={{ fontSize:10, color:C.muted, marginTop:6 }}>
        Top similarity match: {prob.topSimilarity}%
      </div>
    </div>
  );
}

function PerfBar({ label, data, highlight }) {
  if (!data) return null;
  const col = probColor(data.rate);
  return (
    <div style={{ marginBottom:10 }}>
      <div style={{ display:"flex", justifyContent:"space-between", fontSize:11, marginBottom:3 }}>
        <span style={{ color: highlight ? C.text : C.muted, fontWeight: highlight ? 600 : 400 }}>
          {highlight ? "⭐ " : ""}{label}
        </span>
        <span style={{ color:col, fontWeight:700 }}>
          {data.rate}% <span style={{ color:C.muted, fontWeight:400 }}>({data.n})</span>
        </span>
      </div>
      <div style={{ background:"#1a2235", borderRadius:4, height:7, overflow:"hidden" }}>
        <div style={{ width:`${data.rate}%`, height:"100%", background:col, borderRadius:4, transition:"width .4s" }} />
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════════════════
export default function CrashBot() {

  // ── Connection state ────────────────────────────────────────────────────────
  const [apiToken,   setApiToken]   = useState("");
  const [connected,  setConnected]  = useState(false);
  const [authorized, setAuthorized] = useState(false);
  const [balance,    setBalance]    = useState(null);
  const [currency,   setCurrency]   = useState("USD");
  const [status,     setStatus]     = useState("Not connected");

  // ── Market state ────────────────────────────────────────────────────────────
  const [ticks,      setTicks]      = useState([]);

  // ── Strategy settings ───────────────────────────────────────────────────────
  const [emaFastP,   setEmaFastP]   = useState(10);
  const [emaSlowP,   setEmaSlowP]   = useState(20);
  const [spkThr,     setSpkThr]     = useState(0.3);
  const [srLvls,     setSrLvls]     = useState([]);
  const [srInput,    setSrInput]    = useState("");
  const [srType,     setSrType]     = useState("support");

  // ── Trade settings ──────────────────────────────────────────────────────────
  const [stake,      setStake]      = useState(1);
  const [duration,   setDuration]   = useState(5);

  // ── Learning & probability ──────────────────────────────────────────────────
  const [tradeLog,   setTradeLog]   = useState([]);
  const [history,    setHistory]    = useState([]);  // trades with resolved outcomes
  const [currentProb,setCurrentProb]= useState(null);

  // ── Auto trading ────────────────────────────────────────────────────────────
  const [autoMode,   setAutoMode]   = useState(false);
  const [probThresh, setProbThresh] = useState(65);
  const [lastAutoTk, setLastAutoTk] = useState(0);

  // ── UI ──────────────────────────────────────────────────────────────────────
  const [tab,        setTab]        = useState("setup");
  const [toast,      setToast]      = useState(null);
  const [demoMode,   setDemoMode]   = useState(true);

  // ── Refs (prevent stale closures in WS handler) ─────────────────────────────
  const wsRef            = useRef(null);
  const ticksRef         = useRef([]);
  const spikeIdxRef      = useRef(null);   // tick array index of last spike
  const autoRef          = useRef(false);
  const historyRef       = useRef([]);
  const lastAutoRef      = useRef(0);
  const pendingDemoRef   = useRef([]);     // [{tradeId,action,entryPrice,exitIdx}]
  const openContractsRef = useRef(new Map()); // contractId → tradeId
  const pendingTradeRef  = useRef(null);   // tradeId waiting for contract_id
  const demoRef          = useRef(true);
  const settingsRef      = useRef({});

  // Keep refs in sync every render
  autoRef.current     = autoMode;
  historyRef.current  = history;
  lastAutoRef.current = lastAutoTk;
  demoRef.current     = demoMode;
  settingsRef.current = { emaFastP, emaSlowP, spkThr, srLvls, stake, duration, probThresh };

  // ── Toast helper ─────────────────────────────────────────────────────────────
  const showToast = useCallback((msg, color = C.green) => {
    setToast({ msg, color });
    const t = setTimeout(() => setToast(null), 5000);
    return () => clearTimeout(t);
  }, []);

  // ── Get current market conditions snapshot ────────────────────────────────
  const getConditions = useCallback((tArr) => {
    const { emaFastP:ef, emaSlowP:es, srLvls:sr } = settingsRef.current;
    const prices = tArr.map(t => t.price);
    const emaFastVal = calcEMA(prices, ef);
    const emaSlowVal = calcEMA(prices, es);
    const price      = prices[prices.length - 1] ?? 0;

    let nearSR = null, nearSRDist = null;
    sr.forEach(l => {
      const d = Math.abs(price - l.price) / price * 100;
      if (nearSRDist === null || d < nearSRDist) { nearSR = l; nearSRDist = d; }
    });

    const spkIdx          = spikeIdxRef.current;
    const ticksSinceSpike = spkIdx !== null ? tArr.length - 1 - spkIdx : 999;

    return { price, emaFastVal, emaSlowVal, emaRelation: emaFastVal && emaSlowVal ? (emaFastVal > emaSlowVal ? 1 : -1) : 0, nearSR, nearSRDist, ticksSinceSpike, recentSpike: ticksSinceSpike < 20 };
  }, []);

  // ── Resolve trade outcome (win/loss) ─────────────────────────────────────
  const resolveOutcome = useCallback((tradeId, outcome, profit) => {
    setTradeLog(prev => prev.map(t => t.id === tradeId ? { ...t, outcome, profit } : t));
    setHistory(prev => {
      const updated = prev.map(t => t.id === tradeId ? { ...t, outcome, profit } : t);
      historyRef.current = updated;
      return updated;
    });
    showToast(
      `${outcome === "win" ? "✅ WIN" : "❌ LOSS"} ${profit >= 0 ? "+" : ""}${profit.toFixed(2)} ${outcome === "win" ? "— adding to model" : "— noted"}`,
      outcome === "win" ? C.green : C.red
    );
  }, [showToast]);

  // ── Place trade on Deriv (or schedule demo outcome) ───────────────────────
  const placeTrade = useCallback((action, tradeId) => {
    const { stake:s, duration:d } = settingsRef.current;
    if (demoRef.current) {
      // Schedule outcome: check after `d` ticks whether price moved in right direction
      const entryPrice = ticksRef.current[ticksRef.current.length - 1]?.price ?? 0;
      const exitIdx    = ticksRef.current.length - 1 + d;
      pendingDemoRef.current.push({ tradeId, action, entryPrice, exitIdx });
      return;
    }
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    pendingTradeRef.current = tradeId;
    ws.send(JSON.stringify({
      buy: 1, price: s,
      parameters: { amount:s, basis:"stake", contract_type: action==="BUY"?"CALL":"PUT", currency, duration:d, duration_unit:"t", symbol:SYMBOL }
    }));
  }, [currency]);

  // ── Log a trade (manual or auto) ─────────────────────────────────────────
  const logTrade = useCallback((action, autoConfidence = null) => {
    if (!ticksRef.current.length) return;
    const cond     = getConditions(ticksRef.current);
    const prices   = ticksRef.current.map(t => t.price);
    const feat     = extractFeatures(cond, prices);
    const entry    = {
      id:         Date.now(),
      action,
      outcome:    null,
      profit:     null,
      ...cond,
      features:   feat,
      time:       new Date().toLocaleTimeString(),
      manual:     autoConfidence === null,
      autoConf:   autoConfidence,
    };

    setTradeLog(prev => [...prev, entry]);
    setHistory(prev => { const u = [...prev, entry]; historyRef.current = u; return u; });

    placeTrade(action, entry.id);

    if (autoConfidence === null) {
      showToast(`🧠 ${action} logged @ ${cond.price.toFixed(5)}${demoMode ? " (demo)" : ""}`, action === "BUY" ? C.green : C.red);
    } else {
      showToast(`🤖 AUTO ${action} @ ${cond.price.toFixed(5)} — ${autoConfidence}% match`, action === "BUY" ? C.cyan : C.yellow);
    }
  }, [getConditions, placeTrade, demoMode, showToast]);

  // ── Auto trade evaluation ─────────────────────────────────────────────────
  const checkAutoTrade = useCallback((tArr) => {
    if (!autoRef.current) return;
    const hist = historyRef.current;
    if (hist.filter(t => t.outcome).length < MIN_RESOLVED) return;
    if (tArr.length - lastAutoRef.current < AUTO_COOL) return;

    const cond   = getConditions(tArr);
    const prices = tArr.map(t => t.price);
    const feat   = extractFeatures(cond, prices);
    const prob   = knnProbability(feat, historyRef.current);
    if (!prob || prob.probability < settingsRef.current.probThresh) return;
    if (!prob.suggestedAction) return;

    setLastAutoTk(tArr.length);
    lastAutoRef.current = tArr.length;
    logTrade(prob.suggestedAction, prob.probability);
  }, [getConditions, logTrade]);

  // ── WebSocket connection ──────────────────────────────────────────────────
  const connect = useCallback(() => {
    if (wsRef.current) wsRef.current.close();
    setStatus("Connecting…");
    try {
      const ws = new WebSocket(WS_URL);
      wsRef.current = ws;

      ws.onopen = () => {
        setConnected(true);
        setStatus("Authorising…");
        ws.send(JSON.stringify({ authorize: apiToken }));
      };

      ws.onmessage = (e) => {
        const data = JSON.parse(e.data);

        // ── Auth ──
        if (data.msg_type === "authorize") {
          if (data.error) { setStatus("❌ " + data.error.message); return; }
          setAuthorized(true);
          setBalance(data.authorize.balance);
          setCurrency(data.authorize.currency);
          setStatus("✅ Connected — CRASH1000 live");
          setTab("chart");
          ws.send(JSON.stringify({ ticks: SYMBOL, subscribe: 1 }));
          ws.send(JSON.stringify({ balance: 1, subscribe: 1 }));
        }

        // ── Tick ──
        if (data.msg_type === "tick") {
          const { quote, epoch } = data.tick;
          const newTick = {
            price:   quote,
            time:    epoch,
            isSpike: false,
            label:   new Date(epoch * 1000).toLocaleTimeString("en-GB", { hour:"2-digit", minute:"2-digit", second:"2-digit" }),
          };

          // Spike detection
          const prev = ticksRef.current[ticksRef.current.length - 1];
          if (prev) {
            const drop = (prev.price - quote) / prev.price * 100;
            if (drop > settingsRef.current.spkThr) {
              newTick.isSpike  = true;
              spikeIdxRef.current = ticksRef.current.length; // will be index of newTick
              setStatus(`🔴 SPIKE −${drop.toFixed(3)}% @ ${quote}`);
              setTimeout(() => setStatus("✅ Connected — CRASH1000 live"), 7000);
            }
          }

          ticksRef.current = [...ticksRef.current.slice(-(MAX_TICKS - 1)), newTick];

          // ── Resolve pending demo trade outcomes ──
          pendingDemoRef.current = pendingDemoRef.current.filter(p => {
            if (ticksRef.current.length - 1 >= p.exitIdx) {
              const exitPrice = ticksRef.current[ticksRef.current.length - 1].price;
              const won       = p.action === "BUY" ? exitPrice > p.entryPrice : exitPrice < p.entryPrice;
              const payout    = settingsRef.current.stake * 0.87;
              resolveOutcome(p.tradeId, won ? "win" : "loss", won ? payout : -settingsRef.current.stake);
              return false;
            }
            return true;
          });

          // ── Update real-time probability ──
          const prices  = ticksRef.current.map(t => t.price);
          const cond    = getConditions(ticksRef.current);
          const feat    = extractFeatures(cond, prices);
          const prob    = knnProbability(feat, historyRef.current);
          setCurrentProb(prob);

          setTicks([...ticksRef.current]);
          checkAutoTrade(ticksRef.current);
        }

        // ── Balance update ──
        if (data.msg_type === "balance") setBalance(data.balance.balance);

        // ── Live trade confirmed ──
        if (data.msg_type === "buy") {
          if (data.error) {
            showToast("❌ Trade error: " + data.error.message, C.red);
          } else {
            const contractId = data.buy.contract_id;
            if (pendingTradeRef.current) {
              openContractsRef.current.set(contractId, pendingTradeRef.current);
              pendingTradeRef.current = null;
            }
            ws.send(JSON.stringify({ proposal_open_contract: 1, subscribe: 1, contract_id: contractId }));
          }
        }

        // ── Live contract settled ──
        if (data.msg_type === "proposal_open_contract") {
          const c = data.proposal_open_contract;
          if (c.is_sold) {
            const tradeId = openContractsRef.current.get(c.contract_id);
            if (tradeId) {
              resolveOutcome(tradeId, c.profit >= 0 ? "win" : "loss", c.profit);
              openContractsRef.current.delete(c.contract_id);
            }
          }
        }
      };

      ws.onerror  = ()  => setStatus("❌ WebSocket error");
      ws.onclose  = ()  => { setConnected(false); setAuthorized(false); setStatus("Disconnected"); };
    } catch (err) { setStatus("❌ " + err.message); }
  }, [apiToken, getConditions, checkAutoTrade, resolveOutcome, showToast]);

  useEffect(() => () => { if (wsRef.current) wsRef.current.close(); }, []);

  // ── Derived data ──────────────────────────────────────────────────────────
  const chartData = useMemo(() => {
    const slice  = ticks.slice(-SHOW_TICKS);
    const prices = slice.map(t => t.price);
    const ef     = calcEMASeries(prices, emaFastP);
    const es     = calcEMASeries(prices, emaSlowP);
    return slice.map((t, i) => ({ ...t, ef:ef[i], es:es[i] }));
  }, [ticks, emaFastP, emaSlowP]);

  const allPrices   = ticks.map(t => t.price);
  const currPrice   = allPrices[allPrices.length - 1] ?? null;
  const currEmaFast = calcEMA(allPrices, emaFastP);
  const currEmaSlow = calcEMA(allPrices, emaSlowP);
  const isBullish   = currEmaFast && currEmaSlow ? currEmaFast > currEmaSlow : null;
  const pMin        = chartData.length ? Math.min(...chartData.map(t=>t.price)) * 0.9999 : 0;
  const pMax        = chartData.length ? Math.max(...chartData.map(t=>t.price)) * 1.0001 : 1;

  const resolvedTrades = history.filter(t => t.outcome);
  const winCount       = resolvedTrades.filter(t => t.outcome === "win").length;
  const lossCount      = resolvedTrades.filter(t => t.outcome === "loss").length;
  const winRate        = resolvedTrades.length ? (winCount / resolvedTrades.length * 100).toFixed(1) : null;

  const perf = useMemo(() => buildPerfStats(history), [history]);

  // Best condition highlight
  const bestCondition = useMemo(() => {
    if (!perf) return null;
    const conditions = [
      { key:"afterSpike", label:"After Spike", data:perf.afterSpike },
      { key:"emaBull",    label:"EMA Bullish",  data:perf.emaBull    },
      { key:"nearSR",     label:"Near S&R",     data:perf.nearSR     },
      { key:"noSpike",    label:"No Spike",      data:perf.noSpike    },
      { key:"emaBear",    label:"EMA Bearish",   data:perf.emaBear    },
    ].filter(c => c.data && c.data.n >= 2);
    if (!conditions.length) return null;
    return conditions.reduce((best,c) => c.data.rate > best.data.rate ? c : best, conditions[0]);
  }, [perf]);

  // ── Tab button helper ─────────────────────────────────────────────────────
  const TB = (id, lbl) => (
    <button key={id} onClick={() => setTab(id)} style={{
      padding:"7px 14px", background: tab===id ? C.accent : "transparent",
      color: tab===id ? "#fff" : C.muted, border:"none", borderRadius:6,
      cursor:"pointer", fontSize:12, fontWeight: tab===id ? 700 : 400, whiteSpace:"nowrap"
    }}>{lbl}</button>
  );

  // ═══════════════════════════════════════ RENDER ═══════════════════════════
  return (
    <div style={{ background:C.bg, minHeight:"100vh", color:C.text, fontFamily:"'JetBrains Mono','Fira Code','Courier New',monospace", fontSize:13 }}>

      {/* ── HEADER ── */}
      <div style={{ background:C.panel, borderBottom:`1px solid ${C.border}`, padding:"11px 20px", display:"flex", alignItems:"center", justifyContent:"space-between", gap:12, flexWrap:"wrap" }}>
        <div style={{ display:"flex", alignItems:"center", gap:10 }}>
          <span style={{ fontSize:16, fontWeight:800, color:C.cyan }}>⚡ CrashBot</span>
          <span style={{ fontSize:10, background:"#1e2a3a", color:C.cyan, padding:"3px 9px", borderRadius:20, letterSpacing:1 }}>CRASH 1000</span>
          {demoMode && <span style={{ fontSize:10, background:"#2a1a00", color:C.yellow, padding:"3px 9px", borderRadius:20 }}>DEMO</span>}
          {winRate && (
            <span style={{ fontSize:10, background:"#0a1f0a", color:C.green, padding:"3px 9px", borderRadius:20 }}>
              W:{winCount} L:{lossCount} · {winRate}% WR
            </span>
          )}
        </div>
        <div style={{ display:"flex", alignItems:"center", gap:12, flexWrap:"wrap" }}>
          {currPrice && <span style={{ fontSize:18, fontWeight:800, color:C.green }}>{currPrice.toFixed(5)}</span>}
          {currentProb && (
            <span style={{ fontSize:13, fontWeight:700, color:probColor(currentProb.probability) }}>
              {currentProb.probability}% prob
            </span>
          )}
          {balance !== null && <span style={{ fontSize:12, color:C.muted }}>{currency} {parseFloat(balance).toFixed(2)}</span>}
          <span style={{ fontSize:10, padding:"3px 10px", borderRadius:20, background:authorized?"#052e16":"#1c1917", color:authorized?C.green:C.muted }}>
            {authorized ? "● LIVE" : connected ? "● AUTH…" : "○ OFF"}
          </span>
          {autoMode && <span style={{ fontSize:10, padding:"3px 10px", borderRadius:20, background:"#0c2340", color:C.cyan }}>🤖 AUTO</span>}
        </div>
      </div>

      {/* ── TOAST ── */}
      {toast && (
        <div style={{ background: toast.color===C.red?"#1a0507":toast.color===C.yellow?"#1a1200":"#051a0c", borderBottom:`1px solid ${toast.color}33`, padding:"8px 20px", fontSize:12, color:toast.color }}>
          {toast.msg}
        </div>
      )}

      {/* ── STATUS BAR ── */}
      <div style={{ background:"#08101e", padding:"5px 20px", fontSize:11, color:C.muted, borderBottom:`1px solid ${C.border}` }}>
        {status}
      </div>

      {/* ── TABS ── */}
      <div style={{ display:"flex", gap:3, padding:"10px 18px", borderBottom:`1px solid ${C.border}`, overflowX:"auto" }}>
        {TB("setup",    "🔌 Setup")}
        {TB("chart",    "📈 Chart")}
        {TB("strategy", "⚙️ Strategy")}
        {TB("learn",    "🧠 Learn")}
        {TB("auto",     "🤖 Auto")}
        {TB("history",  "📋 History")}
      </div>

      <div style={{ padding:20 }}>

        {/* ════════════ SETUP ════════════ */}
        {tab === "setup" && (
          <div style={{ maxWidth:460 }}>
            <div style={sc}>
              <div style={{ fontSize:15, fontWeight:700, color:C.cyan, marginBottom:14 }}>🔌 Connect to Deriv</div>

              {/* Demo toggle */}
              <div style={{ display:"flex", justifyContent:"space-between", alignItems:"center", background:"#0d1a2b", border:`1px solid ${C.border}`, borderRadius:8, padding:"10px 14px", marginBottom:14 }}>
                <div>
                  <div style={{ fontSize:12, fontWeight:600 }}>Demo Mode</div>
                  <div style={{ fontSize:11, color:C.muted }}>Simulate outcomes — no real money</div>
                </div>
                <button onClick={() => setDemoMode(v => !v)} style={{ ...sb(demoMode ? C.green : C.muted), fontSize:11, padding:"5px 14px" }}>
                  {demoMode ? "ON ●" : "OFF ○"}
                </button>
              </div>

              <div style={{ background:"#0b1a0b", border:`1px solid #1a3a1a`, borderRadius:8, padding:12, marginBottom:14, fontSize:11, color:"#86efac", lineHeight:2.1 }}>
                <strong>📖 How to get your API token:</strong><br/>
                1. Go to <strong>app.deriv.com</strong><br/>
                2. Profile → Settings → Security & Limits → API Token<br/>
                3. Create token with <strong>Trade + Read</strong> scopes<br/>
                4. Paste it below and click Connect
              </div>

              <div style={{ marginBottom:12 }}>
                <div style={{ fontSize:11, color:C.muted, marginBottom:4 }}>Deriv API Token</div>
                <input type="password" placeholder="Paste your API token…" value={apiToken} onChange={e => setApiToken(e.target.value)} style={si} />
              </div>

              <button onClick={connect} style={{ ...sb(), width:"100%", padding:12, fontSize:14 }}>
                {connected ? "🔄 Reconnect" : "▶ Connect"}
              </button>
            </div>

            {/* How AI works */}
            <div style={{ ...sc, marginTop:14 }}>
              <div style={{ fontSize:13, fontWeight:700, marginBottom:12, color:C.text }}>🧠 How the AI Learns Your Strategy</div>
              {[
                ["📊","Feature Recording",    "Every trade records: EMA alignment, spike timing, S&R distance, price momentum"],
                ["🔍","KNN Engine",           "Finds your K most similar historical setups using weighted Euclidean distance"],
                ["🎯","Probability Score",    "Calculates real-time win% from outcomes of your most similar past trades"],
                ["📈","Performance Breakdown","Shows which specific conditions — spike timing, EMA state, S&R — win most often for you"],
                ["🤖","Smart Auto Mode",      "Only auto-trades when current probability exceeds your threshold. No guessing."],
                ["🔄","Continuous Learning",  "Every new resolved trade refines the model. The more you trade, the smarter it gets"],
              ].map(([icon, title, desc]) => (
                <div key={title} style={{ display:"flex", gap:10, marginBottom:11, alignItems:"flex-start" }}>
                  <span style={{ fontSize:15, minWidth:22 }}>{icon}</span>
                  <div>
                    <div style={{ fontSize:12, fontWeight:600 }}>{title}</div>
                    <div style={{ fontSize:11, color:C.muted, marginTop:2, lineHeight:1.7 }}>{desc}</div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* ════════════ CHART ════════════ */}
        {tab === "chart" && (
          <div>
            {/* Probability gauge — the main AI display */}
            <ProbGauge prob={currentProb} />

            {/* Stats row */}
            <div style={{ display:"grid", gridTemplateColumns:"repeat(4,1fr)", gap:10, marginBottom:14 }}>
              {[
                { label:"Price",      val: currPrice?.toFixed(5) ?? "—",                                           color:C.green  },
                { label:`EMA ${emaFastP}`, val: currEmaFast?.toFixed(5) ?? "—",                                   color:C.yellow },
                { label:`EMA ${emaSlowP}`, val: currEmaSlow?.toFixed(5) ?? "—",                                   color:C.purple },
                { label:"EMA Signal", val: isBullish===null ? "—" : isBullish ? "↑ BULL" : "↓ BEAR",             color: isBullish===null?C.muted:isBullish?C.green:C.red },
              ].map(s => (
                <div key={s.label} style={{ ...sc, textAlign:"center", padding:12 }}>
                  <div style={{ fontSize:10, color:C.muted, marginBottom:4 }}>{s.label}</div>
                  <div style={{ fontSize:13, fontWeight:700, color:s.color }}>{s.val}</div>
                </div>
              ))}
            </div>

            {/* Chart */}
            <div style={{ ...sc, marginBottom:14 }}>
              <div style={{ display:"flex", justifyContent:"space-between", marginBottom:10 }}>
                <span style={{ fontSize:11, fontWeight:700, color:C.cyan }}>CRASH 1000 — LIVE</span>
                <span style={{ fontSize:10, color:C.muted }}>{ticks.length} ticks received</span>
              </div>

              {chartData.length === 0 ? (
                <div style={{ height:240, display:"flex", alignItems:"center", justifyContent:"center", color:C.muted, fontSize:12 }}>
                  Connect first on the Setup tab to see live price
                </div>
              ) : (
                <ResponsiveContainer width="100%" height={260}>
                  <LineChart data={chartData}>
                    <XAxis dataKey="label" tick={{ fontSize:9, fill:C.muted }} interval={Math.floor(chartData.length/5)} />
                    <YAxis domain={[pMin, pMax]} tick={{ fontSize:9, fill:C.muted }} width={68} tickFormatter={v => v.toFixed(3)} />
                    <Tooltip contentStyle={{ background:C.panel, border:`1px solid ${C.border}`, fontSize:11 }} formatter={v => [v?.toFixed(5), ""]} labelFormatter={l => `Time: ${l}`} />
                    {srLvls.map(sr => (
                      <ReferenceLine key={sr.id} y={sr.price} stroke={sr.type==="support"?C.green:C.red} strokeDasharray="5 4"
                        label={{ value:`${sr.type[0].toUpperCase()} ${sr.price}`, fill:sr.type==="support"?C.green:C.red, fontSize:9, position:"right" }} />
                    ))}
                    <Line type="linear" dataKey="price" name="Price"          stroke={C.cyan}   dot={<SpikeDot/>} strokeWidth={1.5} isAnimationActive={false} />
                    <Line type="linear" dataKey="ef"    name={`EMA${emaFastP}`} stroke={C.yellow} dot={false} strokeWidth={1}   strokeDasharray="4 3" isAnimationActive={false} />
                    <Line type="linear" dataKey="es"    name={`EMA${emaSlowP}`} stroke={C.purple} dot={false} strokeWidth={1}   strokeDasharray="4 3" isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              )}

              <div style={{ display:"flex", gap:16, marginTop:6, fontSize:10, color:C.muted }}>
                <span style={{ color:C.cyan }}>— Price</span>
                <span style={{ color:C.yellow }}>-- EMA {emaFastP}</span>
                <span style={{ color:C.purple }}>-- EMA {emaSlowP}</span>
                <span style={{ color:C.red }}>● Spike</span>
              </div>
            </div>

            {/* Manual trade buttons */}
            <div style={sc}>
              <div style={{ fontSize:11, color:C.muted, marginBottom:10 }}>
                🧠 <strong style={{ color:C.text }}>Learning Mode</strong> — Trade as you normally would. Bot records every condition and tracks if you won or lost.
                {currentProb && (
                  <span style={{ marginLeft:10, color:probColor(currentProb.probability) }}>
                    Current win probability: <strong>{currentProb.probability}%</strong>
                    {currentProb.suggestedAction && ` — Suggest ${currentProb.suggestedAction}`}
                  </span>
                )}
              </div>
              <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:12 }}>
                <button onClick={() => logTrade("BUY")} disabled={ticks.length < 2}
                  style={{ ...sb("#166534", ticks.length<2), padding:14, fontSize:15, borderRadius:8, border:`1px solid ${C.green}33` }}>
                  📈 BUY / Rise
                </button>
                <button onClick={() => logTrade("SELL")} disabled={ticks.length < 2}
                  style={{ ...sb("#7f1d1d", ticks.length<2), padding:14, fontSize:15, borderRadius:8, border:`1px solid ${C.red}33` }}>
                  📉 SELL / Fall
                </button>
              </div>
              <div style={{ fontSize:10, color:C.muted, marginTop:8, textAlign:"center" }}>
                {tradeLog.filter(t=>t.manual).length} logged · {resolvedTrades.length} resolved · Stake: {currency} {stake} · {duration}t
                {demoMode ? " · DEMO (outcomes auto-resolve)" : ""}
              </div>
            </div>
          </div>
        )}

        {/* ════════════ STRATEGY ════════════ */}
        {tab === "strategy" && (
          <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:14 }}>

            <div style={sc}>
              <div style={{ fontSize:13, fontWeight:700, color:C.cyan, marginBottom:14 }}>📊 EMA Settings</div>
              {[
                { label:"Fast EMA period", val:emaFastP, set:setEmaFastP, min:2,  max:50  },
                { label:"Slow EMA period", val:emaSlowP, set:setEmaSlowP, min:5,  max:200 },
              ].map(f => (
                <div key={f.label} style={{ marginBottom:12 }}>
                  <div style={{ fontSize:11, color:C.muted, marginBottom:4 }}>{f.label}</div>
                  <input type="number" value={f.val} min={f.min} max={f.max} onChange={e => f.set(+e.target.value)} style={si} />
                </div>
              ))}
              <div>
                <div style={{ fontSize:11, color:C.muted, marginBottom:4 }}>Spike detection threshold (%)</div>
                <input type="number" value={spkThr} min={0.1} max={5} step={0.05} onChange={e => setSpkThr(+e.target.value)} style={si} />
                <div style={{ fontSize:10, color:C.muted, marginTop:4 }}>CRASH1000 typical spike: 0.3–2%</div>
              </div>
            </div>

            <div style={sc}>
              <div style={{ fontSize:13, fontWeight:700, color:C.cyan, marginBottom:14 }}>📍 Support & Resistance</div>
              <div style={{ display:"flex", gap:6, marginBottom:6 }}>
                <input placeholder="Price level" value={srInput} onChange={e => setSrInput(e.target.value)} style={{ ...si, flex:1 }} />
                <select value={srType} onChange={e => setSrType(e.target.value)} style={{ ...si, width:"auto", flex:"none" }}>
                  <option value="support">Support</option>
                  <option value="resistance">Resistance</option>
                </select>
              </div>
              <button onClick={() => { const p = parseFloat(srInput); if (isNaN(p)) return; setSrLvls(prev => [...prev, { price:p, type:srType, id:Date.now() }]); setSrInput(""); }}
                style={{ ...sb(), width:"100%", marginBottom:10 }}>Add Level</button>
              <div style={{ maxHeight:160, overflowY:"auto" }}>
                {srLvls.length === 0 && <div style={{ fontSize:11, color:C.muted, textAlign:"center" }}>No levels added yet</div>}
                {srLvls.map(sr => (
                  <div key={sr.id} style={{ display:"flex", justifyContent:"space-between", alignItems:"center", background:"#1a2235", borderRadius:6, padding:"6px 10px", marginBottom:4, fontSize:12 }}>
                    <span style={{ color:sr.type==="support"?C.green:C.red }}>{sr.type==="support"?"↑ S":"↓ R"} {sr.price}</span>
                    <button onClick={() => setSrLvls(prev => prev.filter(l => l.id !== sr.id))} style={{ background:"none", border:"none", color:C.muted, cursor:"pointer", fontSize:15 }}>✕</button>
                  </div>
                ))}
              </div>
            </div>

            <div style={sc}>
              <div style={{ fontSize:13, fontWeight:700, color:C.cyan, marginBottom:14 }}>💰 Trade Settings</div>
              <div style={{ marginBottom:12 }}>
                <div style={{ fontSize:11, color:C.muted, marginBottom:4 }}>Stake ({currency})</div>
                <input type="number" value={stake} min={0.35} step={0.5} onChange={e => setStake(+e.target.value)} style={si} />
                <div style={{ fontSize:10, color:C.muted, marginTop:3 }}>Min stake ≈ $0.35</div>
              </div>
              <div>
                <div style={{ fontSize:11, color:C.muted, marginBottom:4 }}>Contract duration (ticks)</div>
                <input type="number" value={duration} min={1} max={10} onChange={e => setDuration(+e.target.value)} style={si} />
              </div>
            </div>
          </div>
        )}

        {/* ════════════ LEARN ════════════ */}
        {tab === "learn" && (
          <div>
            {/* Performance breakdown */}
            {perf ? (
              <div style={{ ...sc, marginBottom:14, borderColor:C.teal+"55" }}>
                <div style={{ display:"flex", justifyContent:"space-between", alignItems:"center", marginBottom:14 }}>
                  <div style={{ fontSize:13, fontWeight:700, color:C.teal }}>📊 Your Performance by Condition</div>
                  <span style={{ fontSize:10, color:C.muted }}>{resolvedTrades.length} resolved trades</span>
                </div>

                <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:"0 28px" }}>
                  <div>
                    <div style={{ fontSize:10, color:C.muted, marginBottom:10, fontWeight:600, letterSpacing:1 }}>OVERALL</div>
                    <PerfBar label="All trades"  data={perf.overall}    highlight />
                    <PerfBar label="BUY trades"  data={perf.buyTrades}  highlight={perf.buyTrades?.rate > (perf.sellTrades?.rate ?? 0)} />
                    <PerfBar label="SELL trades" data={perf.sellTrades} highlight={perf.sellTrades?.rate > (perf.buyTrades?.rate ?? 0)} />
                  </div>
                  <div>
                    <div style={{ fontSize:10, color:C.muted, marginBottom:10, fontWeight:600, letterSpacing:1 }}>BY CONDITION</div>
                    <PerfBar label="After Spike"  data={perf.afterSpike} highlight={bestCondition?.key==="afterSpike"} />
                    <PerfBar label="No Spike"     data={perf.noSpike}    highlight={bestCondition?.key==="noSpike"}    />
                    <PerfBar label="EMA Bullish"  data={perf.emaBull}    highlight={bestCondition?.key==="emaBull"}    />
                    <PerfBar label="EMA Bearish"  data={perf.emaBear}    highlight={bestCondition?.key==="emaBear"}    />
                    <PerfBar label="Near S&R"     data={perf.nearSR}     highlight={bestCondition?.key==="nearSR"}     />
                  </div>
                </div>

                {bestCondition && (
                  <div style={{ marginTop:12, padding:"10px 14px", background:"#071c1c", borderRadius:8, fontSize:11, color:C.teal, lineHeight:1.9 }}>
                    ⭐ <strong>Your best condition:</strong> {bestCondition.label} — {bestCondition.data.rate}% win rate over {bestCondition.data.n} trades.
                    Focus your entries here for highest probability.
                  </div>
                )}
              </div>
            ) : (
              <div style={{ ...sc, marginBottom:14, textAlign:"center", padding:28 }}>
                <div style={{ fontSize:32, marginBottom:8 }}>📊</div>
                <div style={{ color:C.muted, fontSize:12, lineHeight:2.1 }}>
                  Performance analytics appear once trades are resolved.<br/>
                  In <strong style={{ color:C.text }}>Demo Mode</strong>, outcomes resolve automatically after {duration} ticks.<br/>
                  Make {MIN_RESOLVED}+ trades to unlock the probability engine.
                </div>
              </div>
            )}

            {/* Trade log */}
            <div style={{ fontSize:11, color:C.muted, marginBottom:8 }}>
              Manual Trade Log ({tradeLog.filter(t=>t.manual).length})
            </div>
            <div style={{ maxHeight:320, overflowY:"auto" }}>
              {tradeLog.filter(t=>t.manual).length === 0 ? (
                <div style={{ ...sc, textAlign:"center", color:C.muted, fontSize:12 }}>
                  No trades yet — go to Chart tab and trade manually
                </div>
              ) : (
                [...tradeLog.filter(t=>t.manual)].reverse().map(tr => (
                  <div key={tr.id} style={{ ...sc, marginBottom:8, borderLeft:`3px solid ${tr.action==="BUY"?C.green:C.red}`, padding:"9px 14px" }}>
                    <div style={{ display:"flex", justifyContent:"space-between", flexWrap:"wrap", gap:4 }}>
                      <div style={{ display:"flex", gap:8, alignItems:"center", flexWrap:"wrap" }}>
                        <span style={{ fontWeight:700, color:tr.action==="BUY"?C.green:C.red }}>
                          {tr.action==="BUY"?"📈":"📉"} {tr.action}
                        </span>
                        {tr.outcome ? (
                          <span style={{ fontSize:10, padding:"2px 8px", borderRadius:10, background:tr.outcome==="win"?"#052e16":"#450a0a", color:tr.outcome==="win"?C.green:C.red }}>
                            {tr.outcome==="win"?"✅ WIN":"❌ LOSS"} {tr.profit>=0?"+":""}{tr.profit?.toFixed(2)}
                          </span>
                        ) : (
                          <span style={{ fontSize:10, color:C.muted }}>⏳ Pending outcome…</span>
                        )}
                      </div>
                      <span style={{ fontSize:10, color:C.muted }}>{tr.time}</span>
                    </div>
                    <div style={{ fontSize:10, color:C.muted, marginTop:4, lineHeight:1.9 }}>
                      @ {tr.price?.toFixed(5)} · EMA: {tr.emaRelation===1?"↑ Bullish":"↓ Bearish"} ·
                      Spike: {tr.recentSpike ? `✅ ${tr.ticksSinceSpike}t ago` : "No"} ·
                      S&R: {tr.nearSRDist !== null ? `${tr.nearSRDist.toFixed(3)}% away` : "—"}
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>
        )}

        {/* ════════════ AUTO ════════════ */}
        {tab === "auto" && (
          <div style={{ maxWidth:480 }}>
            <div style={{ ...sc, marginBottom:14, borderColor:autoMode?C.cyan+"44":C.border }}>
              <div style={{ display:"flex", justifyContent:"space-between", alignItems:"center", marginBottom:16 }}>
                <div style={{ fontSize:13, fontWeight:700, color:C.cyan }}>🤖 Auto Trading</div>
                <span style={{ fontSize:10, padding:"3px 12px", borderRadius:20, background:autoMode?"#052e16":"#1f2937", color:autoMode?C.green:C.muted }}>
                  {autoMode ? "● ACTIVE" : "○ INACTIVE"}
                </span>
              </div>

              {resolvedTrades.length < MIN_RESOLVED ? (
                <div style={{ background:"#1a1200", border:`1px solid ${C.yellow}44`, borderRadius:8, padding:12, marginBottom:14, fontSize:11, color:C.yellow }}>
                  ⚠️ Need {MIN_RESOLVED} resolved trades to unlock auto mode. You have: {resolvedTrades.length}.<br/>
                  Trade in Demo Mode to build history fast — outcomes resolve after {duration} ticks.
                </div>
              ) : (
                <div style={{ background:"#071a0d", border:`1px solid ${C.green}44`, borderRadius:8, padding:12, marginBottom:14, fontSize:11, color:"#86efac" }}>
                  ✅ Model active — {resolvedTrades.length} resolved trades · Win rate: {winRate}%
                </div>
              )}

              {/* Probability threshold slider */}
              <div style={{ marginBottom:16 }}>
                <div style={{ fontSize:11, color:C.muted, marginBottom:6 }}>
                  Min probability to execute trade:
                  <strong style={{ color:probColor(probThresh), marginLeft:6 }}>{probThresh}%</strong>
                  <span style={{ color:C.muted, marginLeft:8, fontSize:10 }}>
                    {probThresh >= 75 ? "Conservative" : probThresh >= 60 ? "Balanced" : "Aggressive"}
                  </span>
                </div>
                <input type="range" min={40} max={90} value={probThresh} onChange={e => setProbThresh(+e.target.value)} style={{ width:"100%", accentColor:probColor(probThresh) }} />
                <div style={{ display:"flex", justifyContent:"space-between", fontSize:10, color:C.muted, marginTop:4 }}>
                  <span>40% (more trades, lower quality)</span>
                  <span>90% (fewer, high quality)</span>
                </div>
              </div>

              {/* Current market reading */}
              {currentProb && (
                <div style={{ background:"#0d1a2b", borderRadius:8, padding:"10px 14px", marginBottom:14, fontSize:11 }}>
                  <div style={{ color:C.muted, marginBottom:6 }}>Right now the market shows:</div>
                  <div style={{ display:"flex", justifyContent:"space-between" }}>
                    <span style={{ color:probColor(currentProb.probability), fontWeight:700, fontSize:14 }}>
                      {currentProb.probability}% win probability
                    </span>
                    <span style={{ color:currentProb.probability >= probThresh ? C.green : C.muted, fontSize:11 }}>
                      {currentProb.probability >= probThresh ? "✅ Would auto-trade" : "⏳ Below threshold"}
                    </span>
                  </div>
                  {currentProb.suggestedAction && (
                    <div style={{ color:C.muted, marginTop:4, fontSize:10 }}>
                      Suggested action: <strong style={{ color:currentProb.suggestedAction==="BUY"?C.green:C.red }}>{currentProb.suggestedAction}</strong>
                    </div>
                  )}
                </div>
              )}

              {demoMode && (
                <div style={{ background:"#1a0f00", border:`1px solid ${C.yellow}44`, borderRadius:8, padding:10, marginBottom:14, fontSize:11, color:C.yellow }}>
                  🟡 Demo Mode ON — auto trades are logged and simulated, not sent to Deriv
                </div>
              )}

              <button
                onClick={() => {
                  if (resolvedTrades.length < MIN_RESOLVED) return;
                  const next = !autoMode;
                  setAutoMode(next);
                  showToast(next ? "🤖 Auto mode ON — watching for high-probability setups" : "⏹ Auto mode OFF", next ? C.cyan : C.muted);
                }}
                disabled={resolvedTrades.length < MIN_RESOLVED}
                style={{ ...sb(autoMode ? C.red : C.green, resolvedTrades.length < MIN_RESOLVED), width:"100%", padding:13, fontSize:14 }}
              >
                {autoMode ? "⏹ Stop Auto Trading" : "▶ Start Auto Trading"}
              </button>
            </div>

            <div style={sc}>
              <div style={{ fontSize:13, fontWeight:700, marginBottom:10, color:C.yellow }}>⚠️ Risk Reminder</div>
              <div style={{ fontSize:11, color:C.muted, lineHeight:2 }}>
                • Always start with demo mode — build {MIN_RESOLVED}+ resolved trades first<br/>
                • Higher threshold = fewer but better quality signals<br/>
                • Model improves as you add more trades with outcomes<br/>
                • Probability is based on your own trade history, not a magic formula<br/>
                • CRASH1000 is highly volatile — never stake more than you can lose
              </div>
            </div>
          </div>
        )}

        {/* ════════════ HISTORY ════════════ */}
        {tab === "history" && (
          <div>
            <div style={{ display:"flex", justifyContent:"space-between", alignItems:"center", marginBottom:12, flexWrap:"wrap", gap:8 }}>
              <div>
                <span style={{ fontWeight:700 }}>All Trades ({tradeLog.length})</span>
                <span style={{ fontSize:11, color:C.green,  marginLeft:12 }}>✅ W: {winCount}</span>
                <span style={{ fontSize:11, color:C.red,    marginLeft:8  }}>❌ L: {lossCount}</span>
                {winRate && <span style={{ fontSize:11, color:C.muted, marginLeft:8 }}>{winRate}% win rate</span>}
              </div>
              <button onClick={() => { setTradeLog([]); setHistory([]); historyRef.current=[]; setCurrentProb(null); pendingDemoRef.current=[]; }}
                style={{ ...sb(C.red), fontSize:11, padding:"4px 12px" }}>Clear All</button>
            </div>

            <div style={{ maxHeight:520, overflowY:"auto" }}>
              {tradeLog.length === 0 ? (
                <div style={{ ...sc, textAlign:"center", color:C.muted }}>No trades yet</div>
              ) : (
                [...tradeLog].reverse().map(tr => (
                  <div key={tr.id} style={{ ...sc, marginBottom:8, borderLeft:`3px solid ${tr.action==="BUY"?C.green:C.red}`, padding:"9px 14px" }}>
                    <div style={{ display:"flex", justifyContent:"space-between", flexWrap:"wrap", gap:4 }}>
                      <div style={{ display:"flex", gap:8, alignItems:"center", flexWrap:"wrap" }}>
                        <span style={{ fontWeight:700, color:tr.action==="BUY"?C.green:C.red }}>
                          {tr.action==="BUY"?"📈":"📉"} {tr.action}
                        </span>
                        <span style={{ fontSize:10, background:tr.manual?"#1a2235":"#0c1e38", color:tr.manual?C.muted:C.cyan, padding:"2px 8px", borderRadius:10 }}>
                          {tr.manual ? "Manual" : `🤖 Auto ${tr.autoConf}%`}
                        </span>
                        {tr.outcome ? (
                          <span style={{ fontSize:10, padding:"2px 8px", borderRadius:10, background:tr.outcome==="win"?"#052e16":"#450a0a", color:tr.outcome==="win"?C.green:C.red }}>
                            {tr.outcome==="win"?"✅ WIN":"❌ LOSS"} {tr.profit>=0?"+":""}{tr.profit?.toFixed(2)}
                          </span>
                        ) : (
                          <span style={{ fontSize:10, color:C.muted }}>⏳ Pending</span>
                        )}
                      </div>
                      <span style={{ fontSize:10, color:C.muted }}>{tr.time}</span>
                    </div>
                    <div style={{ fontSize:10, color:C.muted, marginTop:4, lineHeight:1.9 }}>
                      @ {tr.price?.toFixed(5)} · EMA: {tr.emaRelation===1?"↑ Bull":"↓ Bear"} ·
                      Spike: {tr.recentSpike ? `✅ ${tr.ticksSinceSpike}t` : "No"} ·
                      S&R: {tr.nearSRDist !== null ? `${tr.nearSRDist.toFixed(3)}%` : "—"}
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>
        )}

      </div>
    </div>
  );
}
