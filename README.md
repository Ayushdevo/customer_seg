# Customer Intelligence Dashboard

An interactive Customer Segmentation dashboard built using Streamlit, Scikit-Learn, and Google Generative AI (Gemini). This application segments customers based on Recency, Frequency, and Monetary (RFM) values using a pre-trained K-Means clustering model, and leverages Gemini to generate real-time, actionable marketing strategies for each segment.

---

## 🚀 Key Features

* **Real-Time Customer Segmentation:** Inputs such as Recency, Frequency, and Monetary value are mapped to a pre-trained K-Means clustering model to predict customer segments instantaneously.
* **Segment Profiling:** Predicts and classifies customer clusters into distinct profiles:
  * **Cluster 0:** *The VIPs* (High-frequency, high-spending customers)
  * **Cluster 1:** *Churn Risk* (Customers with long periods of inactivity)
  * **Cluster 2:** *The Bargain Hunters* (Value-driven, cost-conscious buyers)
* **AI-Generated Marketing Strategies:** Integration with **Google Gemini (gemini-3.6-flash)** using the `langchain-google-genai` library to create highly targeted, context-aware marketing copies and retention strategies based on the customer's unique RFM profile.
* **Raw Data Exploration:** Expandable raw data view displaying the source dataset (`data/clustered_rfm_data.csv`) directly in the dashboard.
* **API Configuration:** Interactive sidebar setting to provide the Google AI Studio API key securely.

---

## 🛠️ Tech Stack

* **Front-End & Dashboard:** [Streamlit](https://streamlit.io/)
* **Machine Learning & Pipeline:** [Scikit-Learn](https://scikit-learn.org/), [Joblib](https://joblib.github.io/joblib/)
* **Generative AI Orchestration:** [LangChain](https://www.langchain.com/) & [Google Gemini](https://ai.google.dev/) (`langchain-google-genai`)
* **Data Wrangling:** [Pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/)

---

## 📂 Project Structure

```text
├── data/
│   └── clustered_rfm_data.csv   # Dataset used to train & preview raw profiles
├── models/
│   ├── kmeans_model.pkl         # Pre-trained K-Means Clustering model
│   └── rfm_scaler.pkl           # StandardScaler used for RFM data scaling
├── env/                         # Python Virtual Environment
├── streamlit_dashboard.py        # Main Streamlit dashboard code
├── .gitignore                   # Exclusions for virtual envs and caches
└── README.md                    # Project documentation
```

---

## ⚙️ How to Setup & Run

### Prerequisites
Make sure you have **Python 3.12** installed.

### 1. Set Up the Virtual Environment
Activate the pre-existing virtual environment in the `env` folder:
* **Windows (PowerShell):**
  ```powershell
  .\env\Scripts\Activate.ps1
  ```
* **Windows (Command Prompt):**
  ```cmd
  .\env\Scripts\activate.bat
  ```

### 2. Run the Dashboard
Run the Streamlit application using:
```bash
streamlit run streamlit_dashboard.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 💡 How it Works
1. **Interactive Inputs:** Drag sliders in the sidebar to define a customer's purchasing behaviour.
2. **Clustering & Prediction:** Values are scaled via `rfm_scaler.pkl` and predictions are run using `kmeans_model.pkl`.
3. **AI Insight Activation:** Provide your Google AI Studio API key to fetch personalized recommendations for that specific customer's cluster behavior directly from Gemini.


---

## Deployment (Docker / Render / Railway / Hugging Face Spaces)

The deployment image starts Streamlit on **0.0.0.0:7860** and exposes a health endpoint at `/_stcore/health`. The trained model and scaler in `models/`, and `data/clustered_rfm_data.csv`, must remain in the repository.

### Local Docker smoke test

```bash
docker build -t customer-seg .
docker run --rm -p 7860:7860 customer-seg
```

Open http://localhost:7860 and check http://localhost:7860/_stcore/health. Verify model prediction first. The AI strategy feature is optional and needs a Google AI Studio key.

To enable AI-generated strategies without requiring users to enter a key, pass the key at runtime (never put it in Git or the Docker image):

```bash
docker run --rm -p 7860:7860 -e GOOGLE_API_KEY=YOUR_KEY customer-seg
```

For production, set `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) in the hosting platform's **secret environment variables**, rather than using a shell command that exposes it in history. If neither key is configured, visitors may supply their own key in the password-type sidebar field; clustering itself still works without AI credentials.

### Hosted Docker deployment

Create a web service from this repository using its `Dockerfile`. Set the external/container port to `7860`, make the service publicly reachable, and configure the health path `/_stcore/health`. Configure secrets in the hosting dashboard, not in repository files. On platforms which expect a configurable `PORT` variable instead of the image's port, set the service/container port to `7860` or adapt the launch command accordingly.

**Verification checklist:** image builds, process starts without root privileges, health endpoint responds, model prediction works, and (only if configured) a test Gemini request produces a marketing strategy. A healthy HTTP response alone does not confirm that external model credentials are working.

### Streamlit Community Cloud (alternative)

Set the entrypoint to `streamlit_dashboard.py` and Python 3.11 if the platform supports choosing it. This repository's `pyproject.toml` defines the installable package in `src/`; a deployment environment must install the package (e.g. `pip install .`) so that `import customer_seg` works. Docker deployment is the primary supported configuration.

**Security note:** Load `.pkl` files only from trusted sources; Python pickle/joblib files can execute code when loaded.


---

## Vercel deployment (static dashboard + Python Functions)

Vercel serves `public/index.html` and invokes `api/predict.py` at `/api/predict`. This is a separate frontend from the original Streamlit app, which remains available through Docker.

1. Import or reconnect this GitHub repository in your existing Vercel project. Use the repository **root directory**.
2. Set the **Framework Preset** to **Other** and leave Build Command and Output Directory overrides blank; static assets live in `public/`.
3. Use Python 3.12 on Vercel (supported by the project's `requires-python >=3.11`).
4. Optionally add `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) in Vercel → Project → Settings → Environment Variables. Never prefix server secrets with `VITE_` or `NEXT_PUBLIC_`.
5. Redeploy the latest `main` commit. Open the domain, submit a prediction, and confirm the serverless endpoint responds.

The request body for `POST /api/predict` is:

```json
{"recency":30,"frequency":5,"monetary":250,"generate_strategy":false}
```

A successful response includes `cluster`, `label`, and `profile`. With `generate_strategy:true`, the API returns `strategy` when Gemini is configured, otherwise `strategy_status:"not_configured"`. `GET /api/predict` provides a lightweight function health response. Note that the health response does not load the trained model; always test a POST before calling the deployment healthy.

**Troubleshooting:** If the build exceeds Vercel's Python Function size limit, enable Vercel Large Functions in your project settings (existing projects can use `VERCEL_SUPPORT_LARGE_FUNCTIONS=1`) and redeploy. Check Vercel build/function logs for missing model artifacts and Python package installation issues. Vercel Python Functions are stateless: do not expect Streamlit session persistence in this frontend.

**Security:** The frontend sends only numeric RFM inputs. API credentials stay on the server. The pretrained `joblib` model and scaler must come from a trusted source because deserialization can execute code.


### October 10, 2026 Vercel compatibility update

Vercel now uses `public/index.html` for the website and `api/predict.py` for the Python Function. The original Streamlit application was moved to `streamlit_dashboard.py` so it will not be auto-detected as an unrelated Function. Production API dependencies are deliberately smaller than the dashboard dependencies; the Docker image installs the `dashboard` extra.

Vercel's Python build should use Python 3.12. Leave the Root Directory as the repository root, Framework Preset as **Other**, and do not override Output Directory or Build Command. Deploy the latest `main` commit and inspect **Vercel build logs**, not only GitHub Actions, if it fails.

### Score an RFM CSV locally

```sh
python -m customer_seg.batch data/clustered_rfm_data.csv --output predictions.csv
```

Use a CSV with `Recency`, `Frequency`, and `Monetary` columns. The output includes the 1-based data row, cluster ID, and cluster label. It does not copy customer identifiers or other input columns. Start from the project root with the package installed and its trusted fitted artifacts available.

The `--output` flag refuses to overwrite existing files. Omit it to stream the result to standard output.

Use `--summary` for a JSON count by segment, including empty clusters, without emitting row-level predictions.

Batch input defaults to raw RFM values: the batch CLI applies `log1p` before the bundled scaler. This reproduces all cluster IDs in the checked-in example. Choose `--transform none` only for already transformed inputs or custom artifacts trained in raw-feature space.

The dashboard, prediction endpoint, and both CLI modes accept raw RFM values and apply the same training-time transform. Both CLI modes offer `--transform none` for already transformed values or a custom scaler fitted on raw features.
