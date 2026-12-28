# SpongeX AI Assistant

The floating assistant uses Google's Gemini `generateContent` REST API. Chat
requests are made by Python on the server to:

`https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent`

No browser-side code receives the API key. Configure it using the server
environment variable `GEMINI_API_KEY` or place that entry in the root `.env`
file beside `app.py`. `.env` is loaded using the existing `python-dotenv`
dependency whenever the chatbot checks configuration. Do not commit the key.
If running Streamlit Cloud, use its server-side Secrets configuration instead.

The default model is `gemini-3.5-flash`. Set the optional server environment
variable `GEMINI_MODEL` to select another model supported by the Gemini API.

Example root `.env` entry (replace the placeholder with a real Gemini API key;
never commit a real credential):

```dotenv
GEMINI_API_KEY=your_gemini_api_key
```

The old `CHATBOT_API_KEY` setting is intentionally not used for Gemini, to
avoid sending an existing Groq credential to Google. A Groq credential cannot
authenticate with Gemini. After editing `.env`, save it and reopen the chatbot
or trigger a Streamlit rerun; a full restart is not needed. Changes to process
environment variables require restarting Streamlit. Run the app from the
project directory with:

```powershell
python -m streamlit run app.py
```

The assistant receives only current dashboard context needed to answer questions:
selected ward/city, model probability and classification, rainfall scenario,
available environmental data and source labels, nearby local flood observations,
SHAP contributions when available, and current recommendations. It does not
receive the API key, exact coordinates, user identity, or arbitrary `.env`
values. Conversation history is kept in Streamlit session state, with no more
than the latest 12 messages sent on a request. User messages are limited to
2,000 characters, and the session UI limits attempts to eight requests per
minute.

Assistant Markdown is rendered with Streamlit's HTML rendering disabled. Gemini
requests allow up to 90 seconds for a response. API timeouts, authentication failures, rate limits, invalid model names, and
unexpected responses are presented as safe errors with a retry option. The
assistant is not an official flood-warning service or substitute for
professional engineering advice.
