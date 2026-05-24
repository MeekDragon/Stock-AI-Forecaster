# ⚡ STOCK AI Forecaster

<div align="center">

![Python](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12-blue?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=PyTorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

<p align="center">
  <b>A High-Contrast Pitch-Black Professional Trading & Forecasting Dashboard for Indian Markets (NSE/BSE)</b><br>
  Merging Quantitative technical indicators with Qualitative PDF document insights using <b>SentenceTransformers RAG</b> and <b>PyTorch LSTMs</b>.
</p>

</div>

---

## 🏛️ System Ingestion & Forecasting Architecture

```mermaid
graph TD
    A[Yahoo Finance / Fallbacks] -->|Weekly/Monthly OHLCV| B[Quantitative Data Loader]
    B -->|Compute: RSI, MACD, Moving Averages| C[Technical Data Engine]
    
    D[Annual Reports / Case Studies / Earnings Call PDFs] -->|Parse PDF Texts| E[Qualitative Processor]
    E -->|Chunk and Embed| F[SentenceTransformers Embeddings]
    F -->|Index Chunks| G[FAISS Vector Database]
    
    C -->|Quantitative Vectors| H[Feature Fusion Pipeline]
    G -->|Retrieve Context Vectors| H
    
    H -->|Fused Sequence Matrix| I[PyTorch Multi-Layer LSTM]
    I -->|Dynamic Training Fit| J[Direct Multi-Step Projection Vector]
    
    J -->|Visual Render: Solid Blue vs Dashed Cyan Line| K[Streamlit Pitch-Black Dashboard]
```

---

## ⚡ Key Architectural Modules

The codebase is built following clean, solid, and strictly separated modular components:

| File | Description | Core Operations |
| :--- | :--- | :--- |
| **`data_loader.py`** | Ingestion Engine | Pulls history via `yfinance`, calculates RSI, MACD, and 50/200 EMA lines, and simulator feeds. |
| **`vector_store.py`** | RAG Document Hub | Chunks PDF text, manages `SentenceTransformers` embeddings, and queries `FAISS` indices. |
| **`model.py`** | Machine Learning | Custom MinMaxScaler, `StockFusionDataset` vector fusions, and PyTorch LSTM networks. |
| **`app.py`** | Presentation UI | Pitch-black layouts, autocompleters, Profit/Loss timelines, and risk stressters. |

---

## 🛠️ Step-by-Step Installation & Boot Guide

Ensure you have Python 3.9 or higher installed. Run the following commands in your shell:

### 1. Clone & Set Up a Virtual Environment
```bash
git clone https://github.com/MeekDragon/Stock-AI-Forecaster.git
cd Stock-AI-Forecaster
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Core Dependencies
Install all required libraries using the package manager:
```bash
pip install -r requirements.txt
```
*(Note: If your system doesn't support the compiled FAISS binaries natively, the RAG database automatically fallbacks to an optimized NumPy cosine search engine to prevent crashes!)*

### 3. Launch the Trading Dashboard
Fire up the local Streamlit application server:
```bash
streamlit run app.py
```
This will automatically launch the server and open your default web browser to `http://localhost:8501`.

---

## 🔮 Platform Interface & Capabilities Tour

### 1. 📈 GrowwDha Trading Stats Dashboard (Tab 1)
*   **Vibrant CMP Headers**: View current market price, exact currency difference, and neon percentage tags.
*   **Market Depth Stat Grid**: Tabular metrics showing Open, Prev Close, High, Low, Volume, 52W High, and 52W Low.
*   **Sliding Technical Needle**: Horizontal gauge showing buy/sell/neutral pressure calculated dynamically from crossovers.

### 2. 🔮 AI Predictions & Volatility Simulator (Tab 2)
*   **Direct Multi-Step Forecast**: Renders solid blue lines (history) transitioning into dashed neon-cyan forecasts.
*   **Dynamic Loss Chart**: Secondary Plotly line chart displaying PyTorch training MSE loss decay over epochs.
*   **P/L Inception Calculator**: Input your purchase price and the AI scans the future vector to calculate **exactly after how many days, weeks, or months** your stock will turn a profit or trigger a loss!
*   **🛡️ AI Monte Carlo Risk Stress Tester**: Simulates **1,000 randomized Brownian motion paths** to estimate worst-case exposure and displays your 95% Value-at-Risk (VaR) stop-loss limits.

### 3. 📐 Technical Indicators Sandbox (Tab 3)
*   Mathematical sheets defining the intermediate equations for RSI and MACD.
*   An interactive sandbox form calculator where you can input custom parameters and trace steps.

### 4. ⚡ Intraday EOD Simulator (Tab 4)
*   Fetches 5 days of **15-minute interval intraday records** (futureproofing end-of-day simulation).
*   Renders beautiful **Plotly Candlesticks** in neon red/green.
*   Overlays a cumulative solid gold **VWAP line** and horizontal floor pivot Support/Resistance boundaries.

---

## 📄 License

This project is licensed under the terms of the [MIT License](LICENSE).
