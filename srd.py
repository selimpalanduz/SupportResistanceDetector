import yfinance as yf
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from scipy.signal import find_peaks
import numpy as np

# --- DATA ENGINE ---
def get_data(symbol):
    try:
        df = yf.download(symbol, period="1y", interval="1d")
        if df.empty: return None
        df.dropna(inplace=True)
        df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
        return df
    except Exception as e:
        st.error(f"Error fetching {symbol}: {e}")
        return None

def find_sr_levels(df):
    """
    Master Zone Engine:
    High sensitivity for local pivots + extreme point persistence.
    """
    if df is None or df.empty: return [], []
    current_price = df['Close'].iloc[-1]
    if np.isnan(current_price): current_price = df['Close'].dropna().iloc[-1]
    std_dev = df['Close'].std()
    
    # 1. High Sensitivity Detection
    # Tightened distance and prominence to catch the 'Blue Zones'
    p_dist, p_prom = 8, std_dev * 0.08
    res_idx, _ = find_peaks(df['High'].values, distance=p_dist, prominence=p_prom)
    sup_idx, _ = find_peaks(-df['Low'].values, distance=p_dist, prominence=p_prom)
    c_p, _ = find_peaks(df['Close'].values, distance=p_dist, prominence=p_prom)
    c_t, _ = find_peaks(-df['Close'].values, distance=p_dist, prominence=p_prom)
    
    raw_candidates = (
        df['High'].iloc[res_idx].tolist() + 
        df['Low'].iloc[sup_idx].tolist() + 
        df['Close'].iloc[c_p].tolist() + 
        df['Close'].iloc[c_t].tolist()
    )
    
    # Force extreme points (ATH/ATL) into the pool
    local_max = df['High'].max()
    local_min = df['Low'].min()
    raw_candidates.extend([local_max] * 3) 
    raw_candidates.extend([local_min] * 3)

    # 2. Precision Clustering (0.5% threshold)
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
                
                # Keep if it's a major extreme OR has at least 3 cluster points
                if len(current_group) >= 3 or is_extreme:
                    zones.append({
                        'min': float(min(current_group)),
                        'max': float(max(current_group)),
                        'mean': float(np.mean(current_group)),
                        'touches': len(current_group)
                    })
                current_group = [sorted_candidates[i]]
        
    # 3. Categorization
    supports = [z for z in zones if z['mean'] < current_price]
    resistances = [z for z in zones if z['mean'] > current_price]
    
    # Sort and return (increased limit to 6 to avoid 'forgetting' 270 levels)
    return sorted(resistances, key=lambda x: x['mean'])[:6], \
           sorted(supports, key=lambda x: x['mean'], reverse=True)[:6]

# --- UI SETUP ---
st.set_page_config(page_title="Investment JARVIS S&R", layout="wide")
st.title("🎯 Precision S&R Zone Detector")

symbol = st.sidebar.text_input("Ticker Symbol:", "THYAO.IS")
if st.sidebar.button("Run Analysis"):
    data = get_data(symbol)
    if data is not None and not data.empty:
        res_levels, sup_levels = find_sr_levels(data)
        current_price = data['Close'].iloc[-1]
        
        # Metric row
        c1, c2, c3 = st.columns(3)
        c1.metric("Current Price", f"{current_price:.2f}")
        c2.success(f"Supports: {len(sup_levels)}")
        c3.error(f"Resistances: {len(res_levels)}")
        
        # Chart
        fig = go.Figure(data=[go.Candlestick(x=data.index, open=data['Open'], 
                                           high=data['High'], low=data['Low'], 
                                           close=data['Close'], name='Price')])
        
        # Plot Zones
        for r in res_levels:
            fig.add_hrect(y0=r['min'], y1=r['max'], fillcolor="red", opacity=0.1, line_width=1, line_color="red")
            fig.add_hline(y=r['mean'], line_dash="dot", line_color="red", opacity=0.3, annotation_text=f"RES ({r['touches']}t)")

        for s in sup_levels:
            fig.add_hrect(y0=s['min'], y1=s['max'], fillcolor="green", opacity=0.1, line_width=1, line_color="green")
            fig.add_hline(y=s['mean'], line_dash="dot", line_color="green", opacity=0.3, annotation_text=f"SUP ({s['touches']}t)")
        
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])], tickformat="%b %d")
        fig.update_layout(xaxis_rangeslider_visible=False, template="plotly_dark", height=800)
        st.plotly_chart(fig, use_container_width=True)