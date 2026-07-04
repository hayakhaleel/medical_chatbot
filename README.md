# HealthInfo Assistant

A local medical chatbot that gives general health information only — no diagnoses, no prescriptions, and it directs users to emergency care for serious symptoms.

## How to run

1. Install Python 3.9+ if you don't have it.
2. In this folder, run:

   ```
   pip install -r requirements.txt
   python app.py
   ```

3. Open http://127.0.0.1:5000 in your browser.

## Notes

- The OpenRouter API key is in `app.py`. To keep it out of the code, set it as an environment variable instead: `set OPENROUTER_API_KEY=sk-...` (Windows) or `export OPENROUTER_API_KEY=sk-...` (Mac/Linux).
- Model: `cohere/north-mini-code:free` via OpenRouter, with streaming responses.
- Safety: system prompt restricts answers to general health info; a server-side keyword check shows an emergency banner for serious symptoms.
