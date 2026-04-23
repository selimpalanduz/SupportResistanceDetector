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
    Reads ticker symbols from a local .txt file and adds .IS suffix for BIST.
    """
    if not os.path.exists(file_path):
        return []
    try:
        with open(file_path, "r") as f:
            tickers = [line.strip().upper() for line in f.readlines() if line.strip()]
            # Add .IS suffix if not present
            bist_tickers = [f"{t}.IS" if not t.endswith(".IS") else t for t in tickers]
            return bist_tickers
    except Exception as e:
        st.error(f"Error reading {file_path}: {e}")
        return []

# --- DATA ENGINE ---
def get_data(symbol):
    try:
        df = yf.download(symbol, period="1y", interval="1d", progress=False)
        if df.empty: return None
        df.dropna(inplace=True)
        # Fix for multi-index columns in recent yfinance
        df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
        return df
    except Exception as e:
        return None

def find_sr_levels(df):
    """
    Precision Zone Engine:
    Identifies zones using a hybrid Body + Wick approach with clustering.
    """
    if df is None or df.empty: return [], []
    
    current_price = df['Close'].iloc[-1]
    if np.isnan(current_price):
        current_price = df['Close'].dropna().iloc[-1]
        
    std_dev = df['Close'].std()
    
    # 1. Detection Layer (High sensitivity)
    p_dist, p_prom = 8, std_dev * 0.08
    res_idx, _ = find_peaks(df['High'].values, distance=p_dist, prominence=p_prom)
    sup_idx, _ = find_peaks(-df['Low'].values, distance=p_dist, prominence=p_prom)
    c_peaks, _ = find_peaks(df['Close'].values, distance=p_dist, prominence=p_prom)
    c_troughs, _ = find_peaks(-df['Close'].values, distance=p_dist, prominence=p_prom)
    
    raw_candidates = (
        df['High'].iloc[res_idx].tolist() + 
        df['Low'].iloc[sup_idx].tolist() + 
        df['Close'].iloc[c_peaks].tolist() + 
        df['Close'].iloc[c_troughs].tolist()
    )
    
    # Force extreme points (ATH/ATL)
    local_max, local_min = df['High'].max(), df['Low'].min()
    raw_candidates.extend([local_max] * 3) 
    raw_candidates.extend([local_min] * 3)

    # 2. Clustering (0.5% threshold for sharp zones)
    zones = []
    sorted_candidates = sorted(raw_candidates)
    
    if sorted_candidates:
        current_group = [sorted_candidates[0]]
        for i in range(1, len(sorted_candidates)):
            if (sorted_candidates[i] - current_group[-1]) / current_group[-1] < 0.005:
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
        
    supports = [z for z in zones if z['mean'] < current_price]
    resistances = [z for z in zones if z['mean'] > current_price]
    
    return sorted(resistances, key=lambda x: x['mean'])[:6], \
           sorted(supports, key=lambda x: x['mean'], reverse=True)[:6]

# --- UI SETUP ---
st.set_page_config(page_title="Investment JARVIS S&R", layout="wide")
st.title("🎯 Precision S&R Zone Detector")

engine_choice = st.sidebar.radio("Navigation:", ["Asset Analyzer", "Action Scanner"])

if engine_choice == "Asset Analyzer":
    st.sidebar.subheader("Single Analysis")
    symbol = st.sidebar.text_input("Ticker Symbol (e.g. THYAO):", "THYAO")
    if not symbol.endswith(".IS") and ".IS" not in symbol and "-" not in symbol:
        symbol = f"{symbol.upper()}.IS"

    if st.sidebar.button("Run Analysis"):
        data = get_data(symbol)
        if data is not None and not data.empty:
            res_levels, sup_levels = find_sr_levels(data)
            current_price = data['Close'].iloc[-1]
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Current Price", f"{current_price:.2f}")
            col2.success(f"Supports Found: {len(sup_levels)}")
            col3.error(f"Resistances Found: {len(res_levels)}")
            
            fig = go.Figure(data=[go.Candlestick(x=data.index, open=data['Open'], 
                                               high=data['High'], low=data['Low'], 
                                               close=data['Close'], name='Price')])
            
            for r in res_levels:
                fig.add_hrect(y0=r['min'], y1=r['max'], fillcolor="red", opacity=0.1, line_width=1, line_color="red")
                fig.add_hline(y=r['mean'], line_dash="dot", line_color="red", opacity=0.3, annotation_text=f"RES ({r['touches']}t)")

            for s in sup_levels:
                fig.add_hrect(y0=s['min'], y1=s['max'], fillcolor="green", opacity=0.1, line_width=1, line_color="green")
                fig.add_hline(y=s['mean'], line_dash="dot", line_color="green", opacity=0.3, annotation_text=f"SUP ({s['touches']}t)")
            
            fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])], tickformat="%b %d")
            fig.update_layout(xaxis_rangeslider_visible=False, template="plotly_dark", height=800)
            st.plotly_chart(fig, use_container_width=True)

elif engine_choice == "Action Scanner":
    st.subheader("📡 Full Watchlist Proximity Scanner")
    watchlist = load_watchlist("hisseler.txt")
    
    if not watchlist:
        st.error("hisseler.txt not found or empty! Please create it in the project folder.")
    else:
        st.info(f"Loaded {len(watchlist)} symbols from hisseler.txt")
        if st.button("Start Global Scan"):
            actions = []
            progress_bar = st.progress(0)
            
            for i, s in enumerate(watchlist):
                df = get_data(s)
                if df is not None and not df.empty:
                    res, sup = find_sr_levels(df)
                    curr = df['Close'].iloc[-1]
                    if np.isnan(curr): curr = df['Close'].dropna().iloc[-1]
                    
                    for sz in sup:
                        if abs(curr - sz['mean']) / sz['mean'] < 0.02:
                            actions.append({"Symbol": s, "Type": "Near SUP", "Price": f"{curr:.2f}", "Target": f"{sz['mean']:.2f}", "Touches": sz['touches']})
                    for rz in res:
                        if abs(curr - rz['mean']) / rz['mean'] < 0.02:
                            actions.append({"Symbol": s, "Type": "Near RES", "Price": f"{curr:.2f}", "Target": f"{rz['mean']:.2f}", "Touches": rz['touches']})
                
                progress_bar.progress((i + 1) / len(watchlist))
            
            if actions:
                st.success(f"Scan complete. Found {len(actions)} potential setups!")
                st.dataframe(pd.DataFrame(actions), use_container_width=True)
            else:
                st.write("No symbols near zones currently.")