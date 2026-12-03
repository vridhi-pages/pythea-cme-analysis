# The link deployed
https://pythea-cme-analysis.streamlit.app/

# PyThea cloud launcher
Deploy the official PyThea application for CME GCS fitting. This repository is a thin launcher, not a reimplementation. Upstream: https://github.com/AthKouloumvakos/PyThea (GPL-3.0).

## Streamlit Community Cloud
1. Visit https://share.streamlit.io/ and select Create app, then choose this repository and main branch.
2. Set the main file path to `streamlit_app.py` and select Python 3.12 in Advanced settings.
3. Deploy. Check build logs if installation fails.

## Local backup (Python 3.12)
```python
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

## Validation and limitations
The launcher was syntax-checked only; a live deployment and image download were not tested. Cloud memory limits, external solar data services, and concurrent users can affect performance. Export fitting results promptly; cloud disk storage is not guaranteed to persist. Do not upload private data to a public demonstration server. DBEM is not bundled.
