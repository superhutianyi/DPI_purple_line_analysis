# DPI Purple Line Analysis Agent

An interactive **Python Streamlit AI Agent Web App** upgraded from `DPI_purple_line_analysis.Rmd`.

## Features
- **File Upload**: Supports `.csv` and `.xlsx` files, plus a one-click sample dataset.
- **Auto Column Detection**: Automatically detects `person_id` and `event_date` columns with manual override.
- **Interactive Visualization**: Interactive Plotly Purple Line cumulative curves with hover details and zoom.
- **Conversational Agent**:
  - Built-in Smart Assistant mode works with zero API keys (threshold changes, date filtering, top Leaders, insights summary).
  - Optional **Google Gemini** or **OpenAI** integration with function calling and rate-limit retries.
- **One-Click Exports**:
  - `purple_line_leaders_<date>.csv`
  - `purple_line_analysis_<date>.png` (400 DPI)
  - `dpi_purple_line_report_<date>.html` (self-contained report with DPI logo, metrics, summary, chart, and Leaders table)

## Local Setup

```bash
cd /Users/tianyihu/.gemini/antigravity/scratch/dpi-purple-line-agent
conda create -n dpi-agent -c conda-forge python=3.11 streamlit pandas numpy plotly matplotlib statsmodels openpyxl cryptography pydantic httpx -y
conda activate dpi-agent
streamlit run app.py --server.address=127.0.0.1 --server.port=8501
```

## Deployment Options

### Option A: Streamlit Community Cloud (Free, small teams)
1. Push this directory to a GitHub repository.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/) with GitHub and deploy `app.py`.
3. Optionally configure `GEMINI_API_KEY` or `APP_PASSWORD` under **Advanced settings -> Secrets**.

### Option B: Google Cloud Run (Recommended for 50-person workshops)
```bash
gcloud run deploy dpi-purple-line-agent \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --memory 4Gi \
  --cpu 2 \
  --concurrency 10 \
  --max-instances 10 \
  --session-affinity \
  --set-env-vars GEMINI_API_KEY="YOUR_KEY",APP_PASSWORD="YOUR_PASSWORD"
```
