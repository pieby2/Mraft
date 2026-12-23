let tvChart = null;
let candleSeries = null;
let currentTicker = '';
let currentLivePrice = 0;
let sma20Series = null, sma50Series = null, ema12Series = null;
let bbUpperSeries = null, bbLowerSeries = null;
let rsiChart = null, rsiSeries = null;
let macdChart = null, macdSeries = null, macdSignalSeries = null, macdHistSeries = null;
let activeIndicators = { sma20: false, sma50: false, ema12: false, bollinger: false, rsi: false, macd: false };



// ==================== BACKEND ROUTING & AUTO-WAKE ====================
const API_BASE_URL = (window.MRAFT_CONFIG && window.MRAFT_CONFIG.API_BASE_URL) || '';
const SUPABASE_URL = (window.MRAFT_CONFIG && window.MRAFT_CONFIG.SUPABASE_URL) || '';
const SUPABASE_ANON_KEY = (window.MRAFT_CONFIG && window.MRAFT_CONFIG.SUPABASE_ANON_KEY) || '';
const WAKE_POLL_INTERVAL_MS = (window.MRAFT_CONFIG && window.MRAFT_CONFIG.WAKE_POLL_INTERVAL_MS) || 3000;
const HEALTH_TIMEOUT_MS = (window.MRAFT_CONFIG && window.MRAFT_CONFIG.HEALTH_TIMEOUT_MS) || 8000;

// In-memory browser cache for instant precomputed predictions fetched from Supabase
window.MRAFT_CACHED_PREDICTIONS = window.MRAFT_CACHED_PREDICTIONS || {};

// Prefix all relative API calls (e.g. fetch('/predict')) with API_BASE_URL
const _nativeFetch = window.fetch.bind(window);
window.fetch = function (input, init) {
    if (API_BASE_URL && typeof input === 'string' && input.startsWith('/') && !input.startsWith('//')) {
        input = API_BASE_URL + input;
    }
    return _nativeFetch(input, init);
};

// Fetch precomputed predictions directly from Supabase REST API (<100ms, even if HF Space is asleep)
async function loadPrecomputedFromSupabase() {
    if (!SUPABASE_URL || !SUPABASE_ANON_KEY) return;
    try {
        const res = await _nativeFetch(
            `${SUPABASE_URL}/rest/v1/cached_predictions?select=*&order=updated_at.desc&limit=50`,
            {
                headers: {
                    apikey: SUPABASE_ANON_KEY,
                    Authorization: `Bearer ${SUPABASE_ANON_KEY}`
                }
            }
        );
        if (!res.ok) return;
        const rows = await res.json();
        rows.forEach(row => {
            if (row && row.ticker) {
                window.MRAFT_CACHED_PREDICTIONS[row.ticker.toUpperCase()] = row;
            }
        });
    } catch (e) {
        console.debug('Supabase direct read skipped:', e.message);
    }
}

let backendReady = false;
let wakeTimer = null;

function setBackendStatus(state, text) {
    const dot = document.getElementById('backend-status-dot');
    const label = document.getElementById('backend-status-text');
    const pill = document.getElementById('backend-status');
    if (!dot || !label || !pill) return;

    const colors = {
        waking: '#eab308',
        loading: '#38bdf8',
        ready: '#22c55e',
        error: '#ef4444'
    };
    dot.style.background = colors[state] || '#888888';
    label.textContent = text;
    pill.style.color = state === 'ready' ? '#22c55e' : 'var(--text-muted)';
}

function refreshAllPanels() {
    fetchTopPicks();
    fetchPortfolio();
    fetchMetrics();
    fetchSystemStatus();
    fetchFearGreed();
    fetchSentimentHeatmap();
}

async function wakeUpBackend() {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), HEALTH_TIMEOUT_MS);

    try {
        const res = await fetch('/health?_=' + Date.now(), {
            method: 'GET',
            signal: controller.signal,
            cache: 'no-store'
        });
        clearTimeout(timeoutId);

        if (!res.ok) {
            throw new Error(`HTTP ${res.status}`);
        }

        const data = await res.json();
        if (data.status === 'ok' && data.model_loaded) {
            const wasOffline = !backendReady;
            backendReady = true;
            setBackendStatus('ready', 'AI Engine Ready');
            if (wakeTimer) {
                clearTimeout(wakeTimer);
                wakeTimer = null;
            }
            if (wasOffline) {
                refreshAllPanels();
            }
            return;
        }

        // Container is awake, PyTorch model is still loading in background
        setBackendStatus('loading', 'Backend awake — loading AI models...');
    } catch (e) {
        clearTimeout(timeoutId);
        // Triggers Hugging Face Space cold start in background; retry until awake
        setBackendStatus('waking', 'Waking AI backend... (30–90s)');
    }

    wakeTimer = setTimeout(wakeUpBackend, WAKE_POLL_INTERVAL_MS);
}

// ==================== APP INITIALIZATION ====================
async function init() {
    initChart();
    setupEventListeners();
    // 1. Load precomputed predictions from Supabase immediately (<100ms, even if HF Space is asleep)
    loadPrecomputedFromSupabase();
    // 2. Immediately ping /health so a sleeping Hugging Face Space starts waking in the background
    wakeUpBackend();
    // 3. Load initial data in parallel (auto-refreshes once backendReady flips true)
    refreshAllPanels();
    setInterval(() => { if (backendReady) fetchPortfolio(); }, 10000);
    setInterval(() => { if (backendReady) checkAnomaly(); }, 15000);
}

// ==================== CHART ====================
function initChart() {
    try {
        const chartContainer = document.getElementById('tv-chart');
        tvChart = LightweightCharts.createChart(chartContainer, {
            layout: { background: { type: 'solid', color: '#1e222d' }, textColor: '#848e9c' },
            grid: { vertLines: { color: '#2a303d' }, horzLines: { color: '#2a303d' } },
            crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
            rightPriceScale: { borderColor: '#2a303d' },
            timeScale: { borderColor: '#2a303d', timeVisible: true }
        });

        candleSeries = tvChart.addCandlestickSeries({
            upColor: '#22c55e', downColor: '#ef4444',
            borderDownColor: '#ef4444', borderUpColor: '#22c55e',
            wickDownColor: '#ef4444', wickUpColor: '#22c55e'
        });

        window.addEventListener('resize', () => {
            tvChart.resize(chartContainer.clientWidth, 300);
        });
    } catch (e) {
        document.getElementById('tv-chart').innerText = 'Chart Error: ' + e.message;
    }
}

async function fetchHistory(ticker) {
    try {
        const res = await fetch(`/history?ticker=${ticker}`);
        if(res.ok) {
            const data = await res.json();
            let candles = Array.isArray(data) ? data : data.candles;
            if (data.indicators) {
                window.indicatorData = data.indicators;
            } else {
                window.indicatorData = null;
            }
            
            if (candles && candles.length > 0) {
                candleSeries.setData(candles);
                tvChart.resize(document.getElementById('tv-chart').clientWidth, 300);
                tvChart.timeScale().fitContent();
                currentLivePrice = candles[candles.length - 1].close;
                updateTradeTicket();
                updateIndicatorOverlays();
            }
        }
    } catch (e) {
        console.error("Could not fetch history");
    }
}

function toggleIndicator(name) {
    activeIndicators[name] = !activeIndicators[name];
    const btns = document.querySelectorAll('.indicator-btn');
    btns.forEach(btn => {
        if (btn.innerText.toLowerCase().replace(' ', '') === name || (name === 'bollinger' && btn.innerText.includes('Bollinger'))) {
            if (activeIndicators[name]) btn.classList.add('active');
            else btn.classList.remove('active');
        }
    });
    updateIndicatorOverlays();
}

function updateIndicatorOverlays() {
    if (!window.indicatorData) return;
    
    // Helper to map indicator data
    const mapData = (arr) => arr.map(item => ({ time: item.time, value: item.value }));

    // SMA 20
    if (activeIndicators.sma20) {
        if (!sma20Series) sma20Series = tvChart.addLineSeries({ color: '#f59e0b', lineWidth: 1 });
        sma20Series.setData(mapData(window.indicatorData.sma20));
    } else if (sma20Series) {
        tvChart.removeSeries(sma20Series);
        sma20Series = null;
    }

    // SMA 50
    if (activeIndicators.sma50) {
        if (!sma50Series) sma50Series = tvChart.addLineSeries({ color: '#8b5cf6', lineWidth: 1 });
        sma50Series.setData(mapData(window.indicatorData.sma50));
    } else if (sma50Series) {
        tvChart.removeSeries(sma50Series);
        sma50Series = null;
    }

    // EMA 12
    if (activeIndicators.ema12) {
        if (!ema12Series) ema12Series = tvChart.addLineSeries({ color: '#06b6d4', lineWidth: 1 });
        ema12Series.setData(mapData(window.indicatorData.ema12));
    } else if (ema12Series) {
        tvChart.removeSeries(ema12Series);
        ema12Series = null;
    }

    // Bollinger
    if (activeIndicators.bollinger) {
        if (!bbUpperSeries) bbUpperSeries = tvChart.addLineSeries({ color: 'rgba(100,100,100,0.5)', lineWidth: 1 });
        if (!bbLowerSeries) bbLowerSeries = tvChart.addLineSeries({ color: 'rgba(100,100,100,0.5)', lineWidth: 1 });
        bbUpperSeries.setData(mapData(window.indicatorData.bb_upper));
        bbLowerSeries.setData(mapData(window.indicatorData.bb_lower));
    } else if (bbUpperSeries) {
        tvChart.removeSeries(bbUpperSeries);
        tvChart.removeSeries(bbLowerSeries);
        bbUpperSeries = null;
        bbLowerSeries = null;
    }

    // RSI sub-chart
    const rsiContainer = document.getElementById('rsi-chart');
    if (activeIndicators.rsi) {
        rsiContainer.style.display = 'block';
        if (!rsiChart) {
            rsiChart = LightweightCharts.createChart(rsiContainer, {
                layout: { background: { type: 'solid', color: '#1e222d' }, textColor: '#848e9c' },
                grid: { vertLines: { color: '#2a303d' }, horzLines: { color: '#2a303d' } },
                rightPriceScale: { borderColor: '#2a303d' },
                timeScale: { borderColor: '#2a303d', timeVisible: true }
            });
            rsiSeries = rsiChart.addLineSeries({ color: '#a855f7', lineWidth: 1 });
        }
        rsiSeries.setData(mapData(window.indicatorData.rsi));
        rsiChart.timeScale().fitContent();
    } else {
        rsiContainer.style.display = 'none';
        if (rsiChart) {
            rsiChart.remove();
            rsiChart = null;
            rsiSeries = null;
        }
    }
}

// ==================== PREDICTION ====================
async function getPrediction(ticker) {
    document.getElementById('chart-title').innerText = `${ticker} - Analyzing...`;
    const signalEl = document.getElementById('hero-signal');
    signalEl.style.display = 'block';
    signalEl.innerText = 'CALCULATING';
    signalEl.className = 'badge badge-green'; // default loading style
    currentTicker = ticker;
    
    // Default immediate updates
    updateTradeTicket();
    fetchHistory(ticker);
    
    // Animate AI Insights
    const bars = document.querySelectorAll('#insight-bars .bar');
    if (bars.length > 0) {
        bars.forEach(bar => {
            const h = Math.floor(Math.random() * 80) + 20; // 20% to 100%
            bar.style.height = `${h}%`;
            // Randomly flip color class
            bar.className = 'bar';
            const colors = ['bar-blue', 'bar-green', 'bar-dark', 'bar-green'];
            bar.classList.add(colors[Math.floor(Math.random() * colors.length)]);
        });
    }
    
    // Set loading states
    document.getElementById('reddit-feed').innerHTML = `<div class="feed-item"><div class="feed-meta">Analyzing ${ticker}...</div></div>`;
    document.getElementById('twitter-feed').innerHTML = `<div class="feed-item"><div class="feed-meta">Analyzing ${ticker}...</div></div>`;

    // Fetch Social Sentiment
    fetch(`/social_sentiment?ticker=${ticker}`)
        .then(res => res.json())
        .then(data => {
            const redditPosts = data.top_posts.filter(p => p.platform === 'Reddit');
            const twitterPosts = data.top_posts.filter(p => p.platform === 'X (Twitter)');
            
            // Map score (-1 to 1) to percentage (0.1 to 0.9 for visual safety)
            const score = data.sentiment_score; // -1 to 1
            const percent = (score + 1) / 2; // 0 to 1
            const length = Math.PI * 40; // 125.66
            const dash = length * percent;
            
            const color = score > 0 ? '#22c55e' : '#ef4444';
            
            const rGauge = document.getElementById('reddit-gauge-fill');
            const tGauge = document.getElementById('twitter-gauge-fill');
            
            if (rGauge) {
                rGauge.setAttribute('d', 'M 10 50 A 40 40 0 0 1 90 50');
                rGauge.style.strokeDasharray = `${length} ${length}`;
                rGauge.style.strokeDashoffset = length - dash;
                rGauge.setAttribute('stroke', color);
            }
            if (tGauge) {
                tGauge.setAttribute('d', 'M 10 50 A 40 40 0 0 1 90 50');
                tGauge.style.strokeDasharray = `${length} ${length}`;
                tGauge.style.strokeDashoffset = length - dash;
                tGauge.setAttribute('stroke', color);
            }
            
            document.getElementById('reddit-feed').innerHTML = redditPosts.map(p => `
                <div class="feed-item">
                    <div class="feed-meta">Summarized from <span style="color:var(--primary)">${p.author}</span> • ${p.upvotes.toLocaleString()} upvotes • <span class="${p.sentiment === 'Bullish' ? 'buy' : 'sell'}" style="font-weight:bold;color:${p.sentiment === 'Bullish' ? 'var(--buy-green)' : 'var(--sell-red)'}">${p.sentiment}</span></div>
                    <div class="feed-text">${p.text}</div>
                </div>
            `).join('') || `<div class="feed-item"><div class="feed-meta">No recent Reddit discussions found.</div></div>`;
            
            document.getElementById('twitter-feed').innerHTML = twitterPosts.map(p => `
                <div class="feed-item">
                    <div class="feed-meta">Summarized from <span style="color:var(--primary)">${p.author}</span> • ${p.upvotes.toLocaleString()} likes • <span class="${p.sentiment === 'Bullish' ? 'buy' : 'sell'}" style="font-weight:bold;color:${p.sentiment === 'Bullish' ? 'var(--buy-green)' : 'var(--sell-red)'}">${p.sentiment}</span></div>
                    <div class="feed-text">${p.text}</div>
                </div>
            `).join('') || `<div class="feed-item"><div class="feed-meta">No recent tweets found.</div></div>`;
            
            // Save to local storage for history page
            saveLocalSocial({
                timestamp: new Date().toISOString(),
                ticker: ticker,
                overall_sentiment: data.overall_sentiment,
                sentiment_score: data.sentiment_score,
                posts_analyzed: data.posts_analyzed
            });
        })
        .catch(e => console.error("Social sentiment error:", e));

    // Render precomputed prediction instantaneously if available (even while HF Space is asleep)
    const cachedPred = window.MRAFT_CACHED_PREDICTIONS && window.MRAFT_CACHED_PREDICTIONS[ticker.toUpperCase()];
    if (cachedPred && cachedPred.signal) {
        document.getElementById('chart-title').innerText = `${ticker} Analysis (Cached)`;
        signalEl.style.display = 'inline-block';
        signalEl.innerText = `${cachedPred.signal} · CACHED`;
        if (cachedPred.signal === 'BUY') signalEl.className = 'badge badge-green';
        else if (cachedPred.signal === 'SELL') signalEl.className = 'badge badge-red';
        else signalEl.className = 'badge';
    }

    try {
        const res = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ ticker: ticker })
        });
        
        if (!res.ok) throw new Error('API Error');
        const data = await res.json();

        // Keep browser cache fresh with the latest prediction
        if (window.MRAFT_CACHED_PREDICTIONS) {
            window.MRAFT_CACHED_PREDICTIONS[ticker.toUpperCase()] = data;
        }
        
        document.getElementById('chart-title').innerText = `${ticker} Analysis`;
        

        // Update hero signal badge
        signalEl.innerText = data.signal;
        if(data.signal === 'BUY') signalEl.className = 'badge badge-green';
        else if(data.signal === 'SELL') signalEl.className = 'badge badge-red';
        else signalEl.className = 'badge';
        
        if (data.signal === 'BUY' || data.signal === 'SELL') {
            const today = new Date().toISOString().split('T')[0];
            candleSeries.setMarkers([{
                time: today,
                position: data.signal === 'BUY' ? 'belowBar' : 'aboveBar',
                color: data.signal === 'BUY' ? '#22c55e' : '#ef4444',
                shape: data.signal === 'BUY' ? 'arrowUp' : 'arrowDown',
                text: data.signal
            }]);
        }

        

        saveLocalPrediction({
            timestamp: new Date().toISOString(),
            ticker: ticker,
            signal: data.signal,
            confidence: data.confidence,
            predicted_return: data.predicted_return
        });
        
        fetch(`/rationale?ticker=${ticker}`)
            .then(r => r.json())
            .then(rat => {
                document.getElementById('rationale-card').style.display = 'block';
                document.getElementById('rationale-summary').innerText = rat.summary;
                document.getElementById('rationale-summary').style.color = 
                    data.signal === 'BUY' ? 'var(--buy-green)' : 
                    data.signal === 'SELL' ? 'var(--sell-red)' : 'var(--hold-yellow)';
                // Typewriter effect for rationale
                typeWriter(document.getElementById('rationale-text'), rat.full_rationale, 10);
                // Key factors as bullet points
                document.getElementById('rationale-factors').innerHTML = 
                    rat.key_factors.map(f => `<div style="font-size:0.8rem; margin-bottom:0.25rem;">• ${f}</div>`).join('');
                // Risk badge
                const riskEl = document.getElementById('rationale-risk');
                riskEl.innerText = rat.risk_level;
                riskEl.className = 'badge ' + (rat.risk_level === 'Low' ? 'badge-green' : rat.risk_level === 'High' ? 'badge-red' : '');
            }).catch(e => console.error('Rationale error:', e));

        fetch(`/orderbook?ticker=${ticker}`)
            .then(r => r.json())
            .then(ob => {
                renderOrderBook(ob);
            }).catch(e => console.error(e));
            
        fetch(`/earnings_analysis?ticker=${ticker}`)
            .then(r => r.json())
            .then(ea => {
                renderEarnings(ea);
            }).catch(e => console.error(e));


        
    } catch (e) {
        document.getElementById('chart-title').innerText = `${ticker}`;
        signalEl.innerText = 'ERROR';
        signalEl.className = 'badge badge-red';
    }
}

// ==================== TRADE TICKET ====================
function updateTradeTicket() {
    document.getElementById('trade-ticker').innerText = currentTicker || '--';
    document.getElementById('trade-live-price').innerText = currentLivePrice > 0 
        ? `$${currentLivePrice.toFixed(2)}` : '--';
    updateEstCost();
}
function updateEstCost() {
    const qty = parseInt(document.getElementById('trade-qty').value) || 0;
    const est = qty * currentLivePrice;
    document.getElementById('trade-est').innerText = currentLivePrice > 0
        ? `$${est.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}`
        : '--';
    const fees = est * 0.0015; // 0.1% commission + 0.05% slippage
    const tradeFeesEl = document.getElementById('trade-fees');
    if(tradeFeesEl) {
        tradeFeesEl.innerText = est > 0 ? `$${fees.toFixed(2)}` : '--';
    }
}

async function executeTrade(action) {
    if (!currentTicker) return showTradeStatus('Search a stock first!', 'error');
    const qty = parseInt(document.getElementById('trade-qty').value);
    if (isNaN(qty) || qty <= 0) return showTradeStatus('Invalid quantity', 'error');
    const qtyInput = document.getElementById('trade-qty').value;
    if (!qtyInput || qtyInput <= 0) {
        alert("Please enter a valid quantity.");
        return;
    }
    
    // Check if we have a current ticker selected
    const ticker = currentTicker;
    if (!ticker) {
        alert("Please select a ticker by searching for one on the dashboard.");
        return;
    }

    try {
        // Fetch current price
        const res = await fetch(`/history?ticker=${ticker}`);
        const data = await res.json();
        const candles = Array.isArray(data) ? data : data.candles;
        const price = candles[candles.length - 1].close;
        const cost = price * qtyInput;
        
        const pf = getLocalPortfolio();
        
        if (action === "BUY") {
            if (pf.cash < cost) {
                alert(`Insufficient cash. Need $${cost.toFixed(2)} but only have $${pf.cash.toFixed(2)}`);
                return;
            }
            pf.cash -= cost;
            const pos = pf.positions[ticker] || { quantity: 0, avg_price: 0 };
            const total_cost = (pos.quantity * pos.avg_price) + cost;
            pos.quantity += parseInt(qtyInput);
            pos.avg_price = total_cost / pos.quantity;
            pf.positions[ticker] = pos;
            
        } else if (action === "SELL") {
            const pos = pf.positions[ticker];
            if (!pos || pos.quantity < parseInt(qtyInput)) {
                alert(`Insufficient shares. You hold ${pos ? pos.quantity : 0} of ${ticker}`);
                return;
            }
            pf.cash += cost;
            pos.quantity -= parseInt(qtyInput);
            if (pos.quantity === 0) {
                delete pf.positions[ticker];
            } else {
                pf.positions[ticker] = pos;
            }
        }
        
        // Add to history
        pf.trade_history.push({
            ticker: ticker,
            action: action,
            quantity: parseInt(qtyInput),
            price: price,
            total: cost,
            timestamp: new Date().toISOString()
        });
        
        saveLocalPortfolio(pf);
        
        document.getElementById('trade-status').innerHTML = `<span style="color:var(--buy-green)">Successfully executed ${action} for ${qtyInput} shares of ${ticker}.</span>`;
        fetchPortfolio(); // Refresh dashboard widget
        
    } catch (e) {
        document.getElementById('trade-status').innerHTML = `<span style="color:var(--sell-red)">Trade failed: ${e.message}</span>`;
    }
}
function showTradeStatus(msg, type) {
    const el = document.getElementById('trade-status');
    el.innerText = msg;
    el.style.color = type === 'success' ? 'var(--buy-green)' : (type === 'error' ? 'var(--sell-red)' : 'var(--text-muted)');
    if (type === 'success') setTimeout(() => { el.innerText = ''; }, 4000);
}

// ==================== SYSTEM & METRICS ====================
async function fetchSystemStatus() {
    try {
        const res = await fetch('/system_status');
        const data = await res.json();
        document.getElementById('drift-value').innerText = data.drift_status;
        document.getElementById('learner-value').innerText = data.online_learner;
        document.getElementById('k8s-value').innerText = data.k8s_replicas;
    } catch (e) {}
}
async function fetchMetrics() {
    try {
        const res = await fetch('/metrics');
        const data = await res.json();
        document.getElementById('metric-cagr').innerText = (data.cagr * 100).toFixed(2) + '%';
        document.getElementById('metric-sharpe').innerText = data.sharpe.toFixed(2);
        document.getElementById('metric-acc').innerText = (data.accuracy * 100).toFixed(2) + '%';
        document.getElementById('metric-dd').innerText = (data.max_drawdown * 100).toFixed(2) + '%';
    } catch (e) {}
}

// ==================== EVENT LISTENERS ====================
function setupEventListeners() {
    // Search Bar
    const searchInput = document.getElementById('ticker-input');
    searchInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter' && searchInput.value.trim()) {
            getPrediction(searchInput.value.trim().toUpperCase());
        }
    });

    // Trade actions
    document.getElementById('btn-buy').addEventListener('click', () => executeTrade('BUY'));
    document.getElementById('btn-sell').addEventListener('click', () => executeTrade('SELL'));
    document.getElementById('trade-qty').addEventListener('input', updateEstCost);

    // Market Sentiment Tabs (Reddit vs Twitter)
    const tabBtns = document.querySelectorAll('.sentiment-tabs .tab-btn');
    const redditCol = document.querySelector('.reddit-col');
    const twitterCol = document.querySelector('.twitter-col');
    twitterCol.style.display = 'none';

    tabBtns.forEach(btn => {
        btn.addEventListener('click', (e) => {
            tabBtns.forEach(b => b.classList.remove('active'));
            e.currentTarget.classList.add('active');
            if (e.currentTarget.innerText.includes('Reddit')) {
                redditCol.style.display = 'block';
                twitterCol.style.display = 'none';
            } else {
                redditCol.style.display = 'none';
                twitterCol.style.display = 'block';
            }
        });
    });

    const navItems = document.querySelectorAll('.nav-item');
    const dashboardMain = document.querySelector('.dashboard-grid');
    const portfolioPage = document.getElementById('portfolio-page');
    const predictionsPage = document.getElementById('predictions-page');
    const socialPage = document.getElementById('social-page');
    
    let placeholder = document.getElementById('page-placeholder');
    if (!placeholder) {
        placeholder = document.createElement('div');
        placeholder.id = 'page-placeholder';
        placeholder.style.display = 'none';
        placeholder.style.textAlign = 'center';
        placeholder.style.padding = '4rem';
        placeholder.style.color = 'var(--text-muted)';
        dashboardMain.parentNode.insertBefore(placeholder, dashboardMain.nextSibling);
    }
    
    navItems.forEach(item => {
        item.addEventListener('click', (e) => {
            e.preventDefault();
            navItems.forEach(n => n.classList.remove('active'));
            e.currentTarget.classList.add('active');
            
            const pageName = e.currentTarget.innerText.trim();
            const macroPage = document.getElementById('macro-page');
            const riskPage = document.getElementById('risk-page');
            
            if (pageName.includes('Dashboard')) {
                dashboardMain.style.display = 'grid';
                portfolioPage.style.display = 'none';
                predictionsPage.style.display = 'none';
                socialPage.style.display = 'none';
                macroPage.style.display = 'none';
                riskPage.style.display = 'none';
                placeholder.style.display = 'none';
            } else if (pageName.includes('My Portfolio')) {
                dashboardMain.style.display = 'none';
                portfolioPage.style.display = 'flex';
                predictionsPage.style.display = 'none';
                socialPage.style.display = 'none';
                macroPage.style.display = 'none';
                riskPage.style.display = 'none';
                placeholder.style.display = 'none';
                fetchTradeHistory();
            } else if (pageName.includes('Market Predictions')) {
                dashboardMain.style.display = 'none';
                portfolioPage.style.display = 'none';
                predictionsPage.style.display = 'flex';
                socialPage.style.display = 'none';
                macroPage.style.display = 'none';
                riskPage.style.display = 'none';
                placeholder.style.display = 'none';
                fetchPredictionsHistory();
            } else if (pageName.includes('Social Sentiment')) {
                dashboardMain.style.display = 'none';
                portfolioPage.style.display = 'none';
                predictionsPage.style.display = 'none';
                socialPage.style.display = 'flex';
                macroPage.style.display = 'none';
                riskPage.style.display = 'none';
                placeholder.style.display = 'none';
                fetchSocialHistory();
            } else if (pageName.includes('Macro Regime')) {
                dashboardMain.style.display = 'none';
                portfolioPage.style.display = 'none';
                predictionsPage.style.display = 'none';
                socialPage.style.display = 'none';
                macroPage.style.display = 'flex';
                riskPage.style.display = 'none';
                placeholder.style.display = 'none';
                fetchMacroDashboard();
            } else if (pageName.includes('Risk Monitor')) {
                dashboardMain.style.display = 'none';
                portfolioPage.style.display = 'none';
                predictionsPage.style.display = 'none';
                socialPage.style.display = 'none';
                macroPage.style.display = 'none';
                riskPage.style.display = 'flex';
                placeholder.style.display = 'none';
                fetchRiskMonitor();
            } else {
                dashboardMain.style.display = 'none';
                portfolioPage.style.display = 'none';
                predictionsPage.style.display = 'none';
                socialPage.style.display = 'none';
                macroPage.style.display = 'none';
                riskPage.style.display = 'none';
                placeholder.style.display = 'block';
                placeholder.innerHTML = `<h2>${pageName}</h2><p style="margin-top: 1rem;">This module is currently under development.</p>`;
            }
        });
    });
}

// ==================== FETCH TOP PICKS ====================
async function fetchTopPicks() {
    try {
        const res = await fetch('/top_picks');
        if (res.ok) {
            const data = await res.json();
            const tbody = document.querySelector('#picks-table tbody');
            tbody.innerHTML = '';
            
            data.picks.forEach(pick => {
                const tr = document.createElement('tr');
                tr.style.cursor = 'pointer';
                tr.addEventListener('click', () => {
                    document.getElementById('ticker-input').value = pick.ticker;
                    getPrediction(pick.ticker);
                });
                
                const signalClass = pick.signal === 'BUY' ? 'buy' : 'sell';
                const arrow = pick.signal === 'BUY' ? '↗' : '↘';
                const trendHtml = `<div class="badge-trend"><span class="trend-box ${signalClass}">${pick.signal}</span> <span class="trend-${signalClass}">${(pick.confidence*100).toFixed(0)}% ${arrow}</span></div>`;
                const ratingClass = pick.rating === 'Strong Buy' ? 'rating-strong' : 'rating-hold';
                const ratingHtml = `<span class="rating-badge ${ratingClass}">${pick.rating}</span>`;
                
                tr.innerHTML = `
                    <td style="font-weight: 600;">${pick.ticker}</td>
                    <td style="color: var(--text-muted);">${pick.company}</td>
                    <td>$${pick.price.toFixed(2)}</td>
                    <td>${trendHtml}</td>
                    <td>${ratingHtml}</td>
                `;
                tbody.appendChild(tr);
            });
        }
    } catch (e) { console.error(e); }
}

// ==================== LOCAL STORAGE HELPERS ====================
function getLocalPortfolio() {
    const pf = localStorage.getItem('alpha_portfolio');
    if (pf) return JSON.parse(pf);
    return { cash: 100000.0, positions: {}, trade_history: [], initial_capital: 100000.0 };
}
function saveLocalPortfolio(pf) {
    localStorage.setItem('alpha_portfolio', JSON.stringify(pf));
}
function getLocalPredictions() {
    const p = localStorage.getItem('alpha_predictions');
    return p ? JSON.parse(p) : [];
}
function saveLocalPrediction(pred) {
    const p = getLocalPredictions();
    p.unshift(pred); // Add to beginning
    localStorage.setItem('alpha_predictions', JSON.stringify(p));
}
function getLocalSocial() {
    const s = localStorage.getItem('alpha_social');
    return s ? JSON.parse(s) : [];
}
function saveLocalSocial(soc) {
    const s = getLocalSocial();
    s.unshift(soc);
    localStorage.setItem('alpha_social', JSON.stringify(s));
}

// ==================== FETCH PORTFOLIO ====================
async function fetchPortfolio() {
    try {
        const pf = getLocalPortfolio();
        let total_value = pf.cash;
        let total_pnl = 0.0;
        const enrichedPositions = [];
        
        // We need live prices to calculate PNL
        for (const ticker in pf.positions) {
            const data = pf.positions[ticker];
            try {
                // Fetch recent history to get live price
                const res = await fetch(`/history?ticker=${ticker}`);
                const hist = await res.json();
                const candles = Array.isArray(hist) ? hist : hist.candles;
                const current_price = candles[candles.length - 1].close;
                
                const market_value = current_price * data.quantity;
                const cost_basis = data.avg_price * data.quantity;
                const pnl = market_value - cost_basis;
                const pnl_pct = cost_basis > 0 ? (pnl / cost_basis) * 100 : 0;
                
                enrichedPositions.push({
                    ticker,
                    quantity: data.quantity,
                    avg_price: data.avg_price,
                    current_price,
                    market_value,
                    pnl,
                    pnl_pct
                });
                total_value += market_value;
                total_pnl += pnl;
            } catch(e) {
                console.error("Failed to fetch price for", ticker);
            }
        }
        
        const total_return = ((total_value - pf.initial_capital) / pf.initial_capital) * 100;
        
        // Format numbers
        const totalStr = '$' + total_value.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2});
        const pnlSign = total_pnl >= 0 ? '+' : '';
        const pnlStr = `${pnlSign}$${total_pnl.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}`;
        const retStr = `${pnlSign}${total_return.toFixed(2)}%`;
        
        // Dashboard Mini View
        document.getElementById('port-total').innerText = totalStr;
        const pnlEl = document.getElementById('port-pnl-val');
        pnlEl.innerText = pnlStr;
        pnlEl.className = total_pnl >= 0 ? 'badge badge-green' : 'badge badge-red';
        
        const retEl = document.getElementById('port-return-val');
        retEl.innerText = retStr;
        retEl.className = total_return >= 0 ? 'badge badge-green' : 'badge badge-red';
        
        // Full Portfolio View
        const fullTotal = document.getElementById('full-port-total');
        if (fullTotal) {
            fullTotal.innerText = totalStr;
            document.getElementById('full-port-pnl').innerText = pnlStr;
            document.getElementById('full-port-pnl').style.color = total_pnl >= 0 ? 'var(--buy-green)' : 'var(--sell-red)';
            document.getElementById('full-port-cash').innerText = '$' + pf.cash.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2});
        }
        
        const tbody = document.getElementById('port-positions');
        const fullTbody = document.getElementById('full-port-positions');
        
        if (enrichedPositions.length === 0) {
            tbody.innerHTML = '<tr><td colspan="3" style="text-align: center; color: var(--text-muted);">No positions</td></tr>';
            if (fullTbody) fullTbody.innerHTML = '<tr><td colspan="6" style="text-align: center; color: var(--text-muted);">No active positions</td></tr>';
        } else {
            tbody.innerHTML = '';
            if (fullTbody) fullTbody.innerHTML = '';
            
            enrichedPositions.forEach(pos => {
                const tr = document.createElement('tr');
                tr.style.cursor = 'pointer';
                tr.addEventListener('click', () => {
                    document.getElementById('ticker-input').value = pos.ticker;
                    getPrediction(pos.ticker);
                    document.querySelector('.nav-item').click();
                });
                
                const pnlSignPos = pos.pnl >= 0 ? '+' : '';
                const pnlClass = pos.pnl >= 0 ? 'pnl-positive' : 'pnl-negative';
                
                tr.innerHTML = `
                    <td>
                        <span class="pos-ticker">${pos.ticker} <span style="font-size:0.6rem;color:var(--text-muted)">x${pos.quantity}</span></span>
                        <span class="pos-company">Avg: $${pos.avg_price.toFixed(2)}</span>
                    </td>
                    <td>$${pos.current_price.toFixed(2)}</td>
                    <td>
                        <span class="${pnlClass}">${pnlSignPos}$${Math.abs(pos.pnl).toFixed(2)}</span>
                        <span style="font-size: 0.7rem; color: var(--text-muted);">${pnlSignPos}${pos.pnl_pct.toFixed(2)}%</span>
                    </td>
                `;
                tbody.appendChild(tr);
                
                if (fullTbody) {
                    const trFull = document.createElement('tr');
                    trFull.innerHTML = `
                        <td style="font-weight: 600;">${pos.ticker}</td>
                        <td>${pos.quantity}</td>
                        <td>$${pos.avg_price.toFixed(2)}</td>
                        <td>$${pos.current_price.toFixed(2)}</td>
                        <td>$${pos.market_value.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}</td>
                        <td>
                            <span class="${pnlClass}">${pnlSignPos}$${Math.abs(pos.pnl).toFixed(2)} (${pnlSignPos}${pos.pnl_pct.toFixed(2)}%)</span>
                        </td>
                    `;
                    fullTbody.appendChild(trFull);
                }
            });
        }
    } catch (e) { console.error(e); }
}

async function fetchTradeHistory() {
    try {
        const pf = getLocalPortfolio();
        const tbody = document.getElementById('full-trade-history');
        if (tbody) {
            if (pf.trade_history.length === 0) {
                tbody.innerHTML = '<tr><td colspan="6" style="text-align: center; color: var(--text-muted);">No trade history found.</td></tr>';
            } else {
                tbody.innerHTML = '';
                // Render in reverse chronological order
                const reversed = [...pf.trade_history].reverse();
                reversed.forEach(t => {
                    const tr = document.createElement('tr');
                    const actionClass = t.action === 'BUY' ? 'buy' : 'sell';
                    const total = t.quantity * t.price;
                    tr.innerHTML = `
                        <td style="color: var(--text-muted);">${new Date(t.timestamp).toLocaleString()}</td>
                        <td><span class="trend-box ${actionClass}">${t.action}</span></td>
                        <td style="font-weight: 600;">${t.ticker}</td>
                        <td>${t.quantity}</td>
                        <td>$${t.price.toFixed(2)}</td>
                        <td>$${total.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}</td>
                    `;
                    tbody.appendChild(tr);
                });
            }
        }
    } catch (e) { console.error(e); }
}

function fetchPredictionsHistory() {
    try {
        const history = getLocalPredictions();
        const tbody = document.getElementById('full-predictions-history');
        if (tbody) {
            if (history.length === 0) {
                tbody.innerHTML = '<tr><td colspan="5" style="text-align: center; color: var(--text-muted);">No predictions logged yet. Try searching a ticker on the Dashboard!</td></tr>';
            } else {
                tbody.innerHTML = '';
                history.forEach(p => {
                    const tr = document.createElement('tr');
                    const signalClass = p.signal === 'BUY' ? 'buy' : (p.signal === 'SELL' ? 'sell' : '');
                    const retClass = p.predicted_return >= 0 ? 'pnl-positive' : 'pnl-negative';
                    const retSign = p.predicted_return >= 0 ? '+' : '';
                    
                    tr.innerHTML = `
                        <td style="color: var(--text-muted);">${new Date(p.timestamp).toLocaleString()}</td>
                        <td style="font-weight: 600;">${p.ticker}</td>
                        <td><span class="trend-box ${signalClass}">${p.signal}</span></td>
                        <td>${(p.confidence * 100).toFixed(1)}%</td>
                        <td><span class="${retClass}">${retSign}${(p.predicted_return * 100).toFixed(2)}%</span></td>
                    `;
                    tbody.appendChild(tr);
                });
            }
        }
    } catch (e) { console.error("Error fetching predictions:", e); }
}

function fetchSocialHistory() {
    try {
        const history = getLocalSocial();
        const tbody = document.getElementById('full-social-history');
        if (tbody) {
            if (history.length === 0) {
                tbody.innerHTML = '<tr><td colspan="5" style="text-align: center; color: var(--text-muted);">No sentiment data logged yet. Try searching a ticker on the Dashboard!</td></tr>';
            } else {
                tbody.innerHTML = '';
                history.forEach(p => {
                    const tr = document.createElement('tr');
                    const signalClass = p.overall_sentiment === 'Bullish' ? 'buy' : 'sell';
                    const scoreSign = p.sentiment_score >= 0 ? '+' : '';
                    
                    tr.innerHTML = `
                        <td style="color: var(--text-muted);">${new Date(p.timestamp).toLocaleString()}</td>
                        <td style="font-weight: 600;">${p.ticker}</td>
                        <td><span class="trend-box ${signalClass}">${p.overall_sentiment}</span></td>
                        <td>${scoreSign}${p.sentiment_score.toFixed(2)}</td>
                        <td>${p.posts_analyzed.toLocaleString()} posts</td>
                    `;
                    tbody.appendChild(tr);
                });
            }
        }
    } catch (e) { console.error("Error fetching social history:", e); }
}

// Startup
init();


function typeWriter(element, text, speed) {
    element.innerHTML = '';
    let i = 0;
    function type() {
        if (i < text.length) {
            let char = text.charAt(i);
            if (char === '\n') {
                element.innerHTML += '<br>';
            } else {
                // innerHTML handles spaces correctly without stripping them instantly like innerText does
                element.innerHTML += char;
            }
            i++;
            setTimeout(type, speed);
        }
    }
    type();
}

function renderOrderBook(ob) {
    document.getElementById('ob-spread').innerText = '$' + ob.spread.toFixed(2);
    document.getElementById('ob-imbalance').innerText = (ob.imbalance * 100).toFixed(1) + '%';
    
    const maxQty = Math.max(...ob.bids.map(x=>x.quantity), ...ob.asks.map(x=>x.quantity));
    
    document.getElementById('ob-bids').innerHTML = ob.bids.map(b => `
        <div class="ob-level">
            <span style="width:40px">$${b.price.toFixed(2)}</span>
            <span style="width:30px; text-align:right">${b.quantity}</span>
            <div style="flex:1; background:transparent;"><div class="ob-bar ob-bar-bid" style="width:${(b.quantity/maxQty)*100}%"></div></div>
        </div>
    `).join('');
    
    document.getElementById('ob-asks').innerHTML = ob.asks.map(a => `
        <div class="ob-level">
            <span style="width:40px">$${a.price.toFixed(2)}</span>
            <span style="width:30px; text-align:right">${a.quantity}</span>
            <div style="flex:1; background:transparent;"><div class="ob-bar ob-bar-ask" style="width:${(a.quantity/maxQty)*100}%"></div></div>
        </div>
    `).join('');
    
    document.getElementById('ob-whale').style.display = ob.whale_alert ? 'block' : 'none';
}

setInterval(() => {
    if (currentTicker && document.getElementById('orderbook-card') && document.getElementById('orderbook-card').style.display !== 'none') {
        fetch(`/orderbook?ticker=${currentTicker}`)
            .then(r => r.json())
            .then(ob => renderOrderBook(ob)).catch(e=>console.error(e));
    }
}, 5000);

function renderEarnings(ea) {
    const el = document.getElementById('earnings-content');
    el.innerHTML = `
        <div style="display:flex; justify-content:space-between; margin-bottom:1rem;">
            <div><div style="color:var(--text-muted);font-size:0.75rem;">EPS Surprise</div><div style="font-weight:bold;color:${ea.eps_surprise>0?'var(--buy-green)':'var(--sell-red)'}">${ea.eps_surprise>0?'+':''}${ea.eps_surprise}%</div></div>
            <div><div style="color:var(--text-muted);font-size:0.75rem;">Rev Surprise</div><div style="font-weight:bold;color:${ea.rev_surprise>0?'var(--buy-green)':'var(--sell-red)'}">${ea.rev_surprise>0?'+':''}${ea.rev_surprise}%</div></div>
        </div>
        <div style="margin-bottom:1rem;">
            <div style="color:var(--text-muted);font-size:0.75rem;">Guidance</div>
            <div>${ea.guidance}</div>
        </div>
        <div>
            <div style="color:var(--text-muted);font-size:0.75rem;">Key Quotes</div>
            <ul style="padding-left:1rem;font-size:0.8rem;margin-top:0.25rem;">
                ${ea.quotes.map(q => `<li>"${q}"</li>`).join('')}
            </ul>
        </div>
    `;
}

function fetchFearGreed() {
    fetch('/fear_greed_index').then(r=>r.json()).then(data => {
        document.getElementById('fg-score').innerText = data.score;
        document.getElementById('fg-label').innerText = data.label;
        document.getElementById('fg-fill').style.width = data.score + '%';
        const color = data.score < 30 ? '#ef4444' : data.score > 70 ? '#22c55e' : '#eab308';
        document.getElementById('fg-fill').style.background = color;
    }).catch(e=>console.error(e));
}

function fetchSentimentHeatmap() {
    fetch('/sentiment_heatmap').then(r=>r.json()).then(data => {
        const el = document.getElementById('sentiment-heatmap');
        if(el) {
            el.innerHTML = data.items.map(i => {
                const bg = i.sentiment > 0.5 ? 'rgba(34,197,94,0.3)' : i.sentiment < -0.5 ? 'rgba(239,68,68,0.3)' : 'rgba(234,179,8,0.3)';
                const col = i.sentiment > 0.5 ? '#22c55e' : i.sentiment < -0.5 ? '#ef4444' : '#eab308';
                return `<div class="heatmap-cell" style="background:${bg}; color:${col};" onclick="document.getElementById('ticker-input').value='${i.ticker}';getPrediction('${i.ticker}')">${i.ticker}</div>`;
            }).join('');
        }
    }).catch(e=>console.error(e));
}

function fetchMacroDashboard() {
    fetch('/macro_dashboard?_=' + new Date().getTime()).then(r=>r.json()).then(data => {
        document.getElementById('macro-vix').innerText = data.vix_level.toFixed(2);
        document.getElementById('macro-vix-status').innerText = data.vix_status;
        document.getElementById('macro-dxy').innerText = data.dxy_value.toFixed(2);
        document.getElementById('macro-dxy-trend').innerText = data.dxy_trend;
        document.getElementById('macro-yield').innerText = data.yield_10y.toFixed(2) + '%';
        document.getElementById('macro-yield-status').innerText = data.yield_curve_status;
        document.getElementById('macro-regime').innerText = data.market_regime;
        document.getElementById('macro-strategy').innerText = data.strategy_recommendation;
        
        let allocHtml = '';
        let labelHtml = '';
        const alloc = data.strategy_allocation;
        const mapped = [
            {asset: 'Equities', weight: alloc.equities_pct, color: '#3b82f6'},
            {asset: 'Bonds', weight: alloc.bonds_pct || alloc.bids_pct || 0, color: '#eab308'},
            {asset: 'Commodities', weight: alloc.commodities_pct, color: '#ef4444'},
            {asset: 'Cash', weight: alloc.cash_pct, color: '#22c55e'}
        ];
        
        mapped.forEach(a => {
            if (a.weight > 0) {
                allocHtml += `<div style="width:${a.weight}%; height:100%; display:inline-block; background:${a.color};" title="${a.asset}"></div>`;
                labelHtml += `<span><span style="color:${a.color}">■</span> ${a.asset} ${a.weight}%</span>`;
            }
        });
        document.getElementById('macro-allocation').innerHTML = allocHtml;
        document.getElementById('macro-alloc-labels').innerHTML = labelHtml;
    }).catch(e=>console.error('Error in macro_dashboard:', e));
    
    fetch('/regime_timeline?_=' + new Date().getTime()).then(r=>r.json()).then(data => {
        const el = document.getElementById('regime-timeline');
        // data is the array itself
        el.innerHTML = data.map(t => {
            const color = t.regime === 'Risk-On' ? '#22c55e' : t.regime === 'Risk-Off' ? '#ef4444' : '#eab308';
            return `<div class="regime-block" style="background:${color}" title="${t.month}: ${t.regime} (VIX: ${t.vix_avg.toFixed(1)})">${t.month.substring(0,3)}</div>`;
        }).join('');
    }).catch(e=>console.error('Error in regime_timeline:', e));
}

function fetchRiskMonitor() {
    fetch('/anomaly_status?_=' + new Date().getTime()).then(r=>r.json()).then(data => {
        document.getElementById('risk-score').innerText = data.composite_score.toFixed(1);
        document.getElementById('risk-score').style.color = data.composite_score > 80 ? 'var(--sell-red)' : data.composite_score > 50 ? 'var(--hold-yellow)' : 'var(--buy-green)';
        document.getElementById('risk-threat').innerText = data.threat_level;
        document.getElementById('risk-recommendation').innerText = data.recommendation;
        
        document.getElementById('risk-factors').innerHTML = Object.entries(data.factors).map(([k,v]) => `
            <div class="risk-factor-card">
                <div style="font-size:0.75rem; color:var(--text-muted); text-transform: capitalize;">${k.replace('_', ' ')}</div>
                <div class="risk-bar-container"><div class="risk-bar-fill" style="width:${v}%; background:${v>80?'var(--sell-red)':v>50?'var(--hold-yellow)':'var(--buy-green)'}"></div></div>
            </div>
        `).join('');
    }).catch(e=>console.error('Error in anomaly_status:', e));
    
    fetch('/anomaly_history?_=' + new Date().getTime()).then(r=>r.json()).then(data => {
        const tbody = document.getElementById('risk-history');
        if(data.length === 0) {
            tbody.innerHTML = '<tr><td colspan="5" style="text-align:center;color:var(--text-muted);">No recent anomalies</td></tr>';
        } else {
            tbody.innerHTML = data.map(h => `
                <tr>
                    <td>${new Date(h.timestamp).toLocaleString()}</td>
                    <td>${h.ticker}</td>
                    <td>${h.score.toFixed(1)}</td>
                    <td><span class="badge ${h.threat_level.toUpperCase()==='CRITICAL'?'badge-red':h.threat_level.toUpperCase()==='ELEVATED'?'badge-yellow':'badge'}">${h.threat_level}</span></td>
                    <td>${h.description}</td>
                </tr>
            `).join('');
        }
    }).catch(e=>console.error('Error in anomaly_history:', e));
}

function checkAnomaly() {
    fetch('/anomaly_status').then(r=>r.json()).then(data => {
        const banner = document.getElementById('anomaly-banner');
        if(data.threat_level.toUpperCase() === 'CRITICAL') {
            banner.style.display = 'flex';
            document.getElementById('anomaly-threat').innerText = data.threat_level;
            document.getElementById('anomaly-desc').innerText = data.recommendation;
        } else {
            banner.style.display = 'none';
        }
    }).catch(e=>console.error('Error in checkAnomaly:', e));
}

function filterPicks(assetClass) {
    document.querySelectorAll('.asset-tab').forEach(btn => btn.classList.remove('active'));
    event.currentTarget.classList.add('active');
    
    fetch('/top_picks').then(r=>r.json()).then(data => {
        const tbody = document.querySelector('#picks-table tbody');
        tbody.innerHTML = '';
        const filtered = assetClass === 'ALL' ? data.picks : data.picks.filter(p => p.asset_class === assetClass);
        
        filtered.forEach(pick => {
            const tr = document.createElement('tr');
            tr.style.cursor = 'pointer';
            tr.addEventListener('click', () => {
                document.getElementById('ticker-input').value = pick.ticker;
                getPrediction(pick.ticker);
            });
            
            const signalClass = pick.signal === 'BUY' ? 'buy' : 'sell';
            const arrow = pick.signal === 'BUY' ? '↗' : '↘';
            const trendHtml = `<div class="badge-trend"><span class="trend-box ${signalClass}">${pick.signal}</span> <span class="trend-${signalClass}">${(pick.confidence*100).toFixed(0)}% ${arrow}</span></div>`;
            const ratingClass = pick.rating === 'Strong Buy' ? 'rating-strong' : 'rating-hold';
            const ratingHtml = `<span class="rating-badge ${ratingClass}">${pick.rating}</span>`;
            
            tr.innerHTML = `
                <td style="font-weight: 600;">${pick.ticker}</td>
                <td style="color: var(--text-muted);">${pick.company}</td>
                <td>$${pick.price.toFixed(2)}</td>
                <td>${trendHtml}</td>
                <td>${ratingHtml}</td>
            `;
            tbody.appendChild(tr);
        });
    });
}
