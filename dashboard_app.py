import streamlit as st
import json
import os
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path

# Config
st.set_page_config(page_title='MRAFT Dashboard', layout='wide', page_icon='📈')

# Custom CSS for premium dark look
st.markdown("""
<style>
    .main .block-container {
        padding-top: 2rem;
    }
    h1, h2, h3 {
        background: -webkit-linear-gradient(#eee, #333);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-card {
        background-color: #1E1E2E;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        margin-bottom: 20px;
        text-align: center;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        color: #4CAF50;
    }
    .metric-label {
        font-size: 1rem;
        color: #B0BEC5;
    }
</style>
""", unsafe_allow_html=True)

# Helper to load JSON
def load_json(filepath):
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            return json.load(f)
    return None

# Helper to render metric card
def render_metric(label, value):
    st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
    """, unsafe_allow_html=True)

# Helper to safely load image
def render_image(filepath, caption):
    if os.path.exists(filepath):
        st.image(filepath, caption=caption, use_container_width=True)
    else:
        st.warning(f"Image not found: {os.path.basename(filepath)}")

def main():
    st.title("MRAFT: Multi-Resolution Adaptive Fusion Trader")
    
    # Paths
    root_dir = os.path.dirname(os.path.abspath(__file__))
    plots_dir = os.path.join(root_dir, 'plots')
    results_dir = os.path.join(root_dir, 'results')
    
    # Load data
    summary_path = os.path.join(results_dir, 'summary.json')
    history_path = os.path.join(results_dir, 'training_history.json')
    
    summary_data = load_json(summary_path)
    
    # Sidebar
    st.sidebar.markdown("## 📈 MRAFT Dashboard")
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Model Information")
    
    if summary_data:
        st.sidebar.info(f"**Ticker:** {summary_data.get('ticker', 'N/A')}")
        st.sidebar.info(f"**Features:** {summary_data.get('n_features', 'N/A')}")
        st.sidebar.info(f"**Parameters:** {summary_data.get('model_parameters', 'N/A'):,}" if isinstance(summary_data.get('model_parameters'), int) else f"**Parameters:** {summary_data.get('model_parameters', 'N/A')}")
        st.sidebar.info(f"**Device:** {summary_data.get('device', 'N/A')}")
        st.sidebar.info(f"**Total Runtime:** {summary_data.get('total_runtime', 'N/A')}s" if isinstance(summary_data.get('total_runtime'), (int, float)) else f"**Total Runtime:** {summary_data.get('total_runtime', 'N/A')}")
    else:
        st.sidebar.warning("Summary data not available.")
        
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"Results Directory: `{results_dir}`")
    
    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Predictions Overview",
        "Explainability",
        "Backtest Results",
        "Ablation Study",
        "Training History"
    ])
    
    with tab1:
        st.header("Predictions Overview")
        if summary_data:
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                val = summary_data.get('direction_accuracy', 'N/A')
                render_metric("Direction Accuracy", f"{val:.2%}" if isinstance(val, (int, float)) else val)
            with col2:
                val = summary_data.get('signal_accuracy', 'N/A')
                render_metric("Signal Accuracy", f"{val:.2%}" if isinstance(val, (int, float)) else val)
            with col3:
                val = summary_data.get('total_return', 'N/A')
                render_metric("Total Return", f"{val:.2%}" if isinstance(val, (int, float)) else val)
            with col4:
                val = summary_data.get('sharpe_ratio', 'N/A')
                render_metric("Sharpe Ratio", f"{val:.2f}" if isinstance(val, (int, float)) else val)
        else:
            st.warning("Prediction metrics not found in summary.json")
            
        render_image(os.path.join(plots_dir, 'prediction_accuracy.png'), "Prediction Accuracy Scatter Plot")
        
    with tab2:
        st.header("Model Explainability")
        
        col1, col2 = st.columns(2)
        with col1:
            render_image(os.path.join(plots_dir, 'temporal_attention.png'), "Temporal Attention Heatmap - Shows which timesteps the model focused on.")
            render_image(os.path.join(plots_dir, 'feature_attention.png'), "Feature Attention - Displays attention weights across different features.")
        with col2:
            render_image(os.path.join(plots_dir, 'feature_importance.png'), "Feature Importance - Ranks the input features by their overall impact.")
            render_image(os.path.join(plots_dir, 'fusion_weights.png'), "Fusion Weights - Illustrates how the multi-resolution features were combined.")

    with tab3:
        st.header("Backtest Results")
        if summary_data and 'metrics' in summary_data:
            m = summary_data['metrics']
            
            # Row 1
            c1, c2, c3, c4 = st.columns(4)
            with c1: render_metric("CAGR", f"{m.get('cagr', 'N/A'):.2%}" if isinstance(m.get('cagr'), (int, float)) else m.get('cagr', 'N/A'))
            with c2: render_metric("Sharpe", f"{m.get('sharpe', 'N/A'):.2f}" if isinstance(m.get('sharpe'), (int, float)) else m.get('sharpe', 'N/A'))
            with c3: render_metric("Sortino", f"{m.get('sortino', 'N/A'):.2f}" if isinstance(m.get('sortino'), (int, float)) else m.get('sortino', 'N/A'))
            with c4: render_metric("Max Drawdown", f"{m.get('max_drawdown', 'N/A'):.2%}" if isinstance(m.get('max_drawdown'), (int, float)) else m.get('max_drawdown', 'N/A'))
            
            # Row 2
            c5, c6, c7, c8 = st.columns(4)
            with c5: render_metric("Alpha", f"{m.get('alpha', 'N/A'):.4f}" if isinstance(m.get('alpha'), (int, float)) else m.get('alpha', 'N/A'))
            with c6: render_metric("Beta", f"{m.get('beta', 'N/A'):.4f}" if isinstance(m.get('beta'), (int, float)) else m.get('beta', 'N/A'))
            with c7: render_metric("Profit Factor", f"{m.get('profit_factor', 'N/A'):.2f}" if isinstance(m.get('profit_factor'), (int, float)) else m.get('profit_factor', 'N/A'))
            with c8: render_metric("Win Rate", f"{m.get('win_rate', 'N/A'):.2%}" if isinstance(m.get('win_rate'), (int, float)) else m.get('win_rate', 'N/A'))
            
            # Row 3
            st.markdown("### Trading Stats")
            c9, c10 = st.columns(2)
            with c9: render_metric("Total Trades", m.get('trades', 'N/A'))
            with c10: render_metric("Avg Trade Return", f"{m.get('avg_trade_return', 'N/A'):.2%}" if isinstance(m.get('avg_trade_return'), (int, float)) else m.get('avg_trade_return', 'N/A'))
            
        else:
            st.warning("Backtest metrics not found in summary.json")

    with tab4:
        st.header("Ablation Study")
        st.markdown("""
        The ablation study evaluates the performance impact of removing or replacing different components of the MRAFT architecture. 
        This helps in understanding the contribution of each module (e.g., Temporal Attention, Feature Fusion, Multi-Resolution components) 
        to the overall predictive accuracy and robustness.
        """)
        render_image(os.path.join(plots_dir, 'ablation_study.png'), "Ablation Study Results")

    with tab5:
        st.header("Training History")
        history_data = load_json(history_path)
        
        if history_data:
            train_loss = history_data.get('train_loss', [])
            val_loss = history_data.get('val_loss', [])
            lr = history_data.get('lr', [])
            
            epochs = list(range(1, len(train_loss) + 1)) if train_loss else []
            
            if train_loss and val_loss:
                fig_loss = go.Figure()
                fig_loss.add_trace(go.Scatter(x=epochs, y=train_loss, mode='lines', name='Train Loss', line=dict(color='#2196F3')))
                fig_loss.add_trace(go.Scatter(x=epochs, y=val_loss, mode='lines', name='Validation Loss', line=dict(color='#FF9800')))
                fig_loss.update_layout(title="Training and Validation Loss", xaxis_title="Epoch", yaxis_title="Loss", template="plotly_dark")
                st.plotly_chart(fig_loss, use_container_width=True)
                
            if lr:
                fig_lr = go.Figure()
                fig_lr.add_trace(go.Scatter(x=epochs, y=lr, mode='lines', name='Learning Rate', line=dict(color='#4CAF50')))
                fig_lr.update_layout(title="Learning Rate Schedule", xaxis_title="Epoch", yaxis_title="Learning Rate", template="plotly_dark")
                st.plotly_chart(fig_lr, use_container_width=True)
        else:
            st.warning("Training history data not available (training_history.json).")

if __name__ == "__main__":
    main()
