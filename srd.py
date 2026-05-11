import yfinance as yf
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from scipy.signal import find_peaks
import numpy as np
import os

# --- UTILITIES ---
def load_watchlist(file_path="hisseler.txt"):
    """
    Reads ticker symbols from a local .txt file and adds .IS suffix.
    """
    if not os.path.exists(file_path):
        return []
    try:
        with open(file_path, "r") as f:
            tickers = [line.strip().upper() for line in f.readlines() if line.strip()]
            return [f"{t}.IS" if not t.endswith(".IS") and "-" not in t else t for t in tickers]
    except Exception as e:
        st.error(f"Error reading {file_path}: {e}")
        return []

# --- DATA ENGINE ---
def get_data(symbol):
    try:
        # Fetch 1 year of daily data
        df = yf.download(symbol, period="1y", interval="1d", progress=False)
        if df.empty: return None
        df.dropna(inplace=True)
        # Flatten multi-index columns if they exist
        df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
        return df
    except Exception as e:
        return None

def find_sr_levels(df):
    """
    Ultra-Sensitive Zone Engine:
    Designed to catch consolidation zones and fresh price clusters.
    Uses heavy sampling from recent price action to prioritize current levels.
    """
    if df is None or df.empty: return [], []
    
    current_price = df['Close'].iloc[-1]
    if np.isnan(current_price):
        current_price = df['Close'].dropna().iloc[-1]
        
    std_dev = df['Close'].std()
    
    # 1. Pivot Detection (Sharp Turns)
    p_dist, p_prom = 5, std_dev * 0.05 
    res_idx, _ = find_peaks(df['High'].values, distance=p_dist, prominence=p_prom)
    sup_idx, _ = find_peaks(-df['Low'].values, distance=p_dist, prominence=p_prom)
    
    # 2. Price Density Layer (The Consolidation Hunter)
    recent_data = df.tail(30)
    
    raw_candidates = (
        df['High'].iloc[res_idx].tolist() + 
        df['Low'].iloc[sup_idx].tolist() +
        recent_data['Close'].tolist() * 2 + 
        df['Close'].rolling(window=3).mean().dropna().sample(frac=0.2).tolist()
    )
    
    # Global Extremes (ATH/ATL)
    local_max, local_min = df['High'].max(), df['Low'].min()
    raw_candidates.extend([local_max] * 5) 
    raw_candidates.extend([local_min] * 5)

    # 3. Dynamic Clustering
    zones = []
    sorted_candidates = sorted(raw_candidates)
    
    if sorted_candidates:
        current_group = [sorted_candidates[0]]
        for i in range(1, len(sorted_candidates)):
            if (sorted_candidates[i] - current_group[-1]) / current_group[-1] < 0.004:
                current_group.append(sorted_candidates[i])
            else:
                is_extreme = any(abs(x - local_max)/local_max < 0.005 for x in current_group) or \
                             any(abs(x - local_min)/local_min < 0.005 for x in current_group)
                
                if len(current_group) >= 3 or is_extreme:
                    zones.append({
                        'min': float(min(current_group)),
                        'max': float(max(current_group)),
                        'mean': float(np.mean(current_group)),
                        'touches': len(current_group)
                    })
                current_group = [sorted_candidates[i]]
        
        # Final group check
        is_extreme = any(abs(x - local_max)/local_max < 0.005 for x in current_group) or \
                     any(abs(x - local_min)/local_min < 0.005 for x in current_group)
        if len(current_group) >= 3 or is_extreme:
            zones.append({
                'min': float(min(current_group)),
                'max': float(max(current_group)),
                'mean': float(np.mean(current_group)),
                'touches': len(current_group)
            })
    
    # 4. Ensure ATH is included as a zone (if not already)
    ath_already_in = any(abs(z['mean'] - local_max) / local_max < 0.01 for z in zones)
    if not ath_already_in:
        zones.append({
            'min': float(local_max * 0.995),
            'max': float(local_max * 1.005),
            'mean': float(local_max),
            'touches': 1
        })
    
    
    supports = [z for z in zones if z['mean'] < current_price]
    resistances = [z for z in zones if z['mean'] > current_price]
    
    sorted_res = sorted(resistances, key=lambda x: x['mean'])
    sorted_sup = sorted(supports, key=lambda x: x['mean'], reverse=True)[:8]
    
    print(f"ATH: {local_max:.2f}")
    print(f"Current: {current_price:.2f}")
    print(f"Returning res: {[round(z['mean'],2) for z in sorted_res]}")
    
    return sorted_res, sorted_sup
# --- UI SETUP ---
st.set_page_config(page_title="Investment JARVIS S&R", layout="wide")
st.title("🎯 Precision S&R Zone Detector")

engine_choice = st.sidebar.radio("Navigation:", ["Asset Analyzer", "Action Scanner"])

# --- ASSET ANALYZER ---
if engine_choice == "Asset Analyzer":
    st.sidebar.subheader("Single Analysis")
    symbol = st.sidebar.text_input("Ticker Symbol:", "ISGSY")
    if not symbol.endswith(".IS") and "." not in symbol and "-" not in symbol:
        symbol = f"{symbol.upper()}.IS"

    if st.sidebar.button("Run Analysis"):
        data = get_data(symbol)
        if data is not None and not data.empty:
            res_levels, sup_levels = find_sr_levels(data)
            current_price = data['Close'].iloc[-1]
            print(f"Going to graph res_levels: {[round(r['mean'],2) for r in res_levels]}")
            
            c1, c2, c3 = st.columns(3)
            c1.metric("Current Price", f"{current_price:.2f}")
            c2.success(f"Supports: {len(sup_levels)}")
            c3.error(f"Resistances: {len(res_levels)}")
            
            fig = go.Figure(data=[go.Candlestick(x=data.index, open=data['Open'], 
                                               high=data['High'], low=data['Low'], 
                                               close=data['Close'], name='Price')])
            
            for r in res_levels:
                fig.add_hrect(y0=r['min'], y1=r['max'], fillcolor="red", opacity=0.12, line_width=1, line_color="red")
                fig.add_hline(y=r['mean'], line_dash="dot", line_color="red", opacity=0.3, annotation_text=f"RES ({r['touches']}t)")

            for s in sup_levels:
                fig.add_hrect(y0=s['min'], y1=s['max'], fillcolor="green", opacity=0.12, line_width=1, line_color="green")
                fig.add_hline(y=s['mean'], line_dash="dot", line_color="green", opacity=0.3, annotation_text=f"SUP ({s['touches']}t)")
            
            fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])], tickformat="%b %d")
            fig.update_layout(xaxis_rangeslider_visible=False, template="plotly_dark", height=800, margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig, use_container_width=True)

# --- ACTION SCANNER ---
elif engine_choice == "Action Scanner":
    st.subheader("📡 Multi-Ticker Proximity Scanner")
    watchlist = load_watchlist("hisseler.txt")
    
    if not watchlist:
        st.error("hisseler.txt not found! Create it in the script folder.")
    else:
        st.info(f"Loaded {len(watchlist)} symbols for scanning.")
        if st.button("Start Global Scan"):
            actions = []
            progress_bar = st.progress(0)
            
            for i, s in enumerate(watchlist):
                df = get_data(s)
                if df is not None and not df.empty:
                    res, sup = find_sr_levels(df)
                    curr = df['Close'].iloc[-1]
                    if np.isnan(curr): curr = df['Close'].dropna().iloc[-1]
                    
                    # Proximity logic: within 2% of zone midpoint
                    for sz in sup:
                        if abs(curr - sz['mean']) / sz['mean'] < 0.02:
                            actions.append({
                                "Symbol": s, "Type": "Near SUP", "Price": f"{curr:.2f}", 
                                "Zone Range": f"{sz['min']:.2f}-{sz['max']:.2f}", 
                                "Midpoint": f"{sz['mean']:.2f}", "Strength": sz['touches']
                            })
                    for rz in res:
                        if abs(curr - rz['mean']) / rz['mean'] < 0.02:
                            actions.append({
                                "Symbol": s, "Type": "Near RES", "Price": f"{curr:.2f}", 
                                "Zone Range": f"{rz['min']:.2f}-{rz['max']:.2f}", 
                                "Midpoint": f"{rz['mean']:.2f}", "Strength": rz['touches']
                            })
                
                progress_bar.progress((i + 1) / len(watchlist))
            
            if actions:
                st.success(f"Scan complete. {len(actions)} setups identified.")
                st.dataframe(pd.DataFrame(actions), use_container_width=True)
            else:
                st.write("No active setups found.")