#!/bin/sh
# Sandbox launcher. Streamlit must bind 0.0.0.0 and honour the injected $PORT.
set -e
export MENU_LLM_PROXY=off
# The API key is deliberately NOT hardcoded here: this file is tracked by git.
# It comes from deploy/.env (gitignored) or from the host environment. The app
# also reads .env itself via menu_vision.config._load_dotenv(); the explicit
# export below is only a fallback for a shell start outside the app's cwd.
if [ -z "${MENU_LLM_API_KEY:-}" ] && [ -f .env ]; then
  MENU_LLM_API_KEY=$(sed -n 's/^MENU_LLM_API_KEY=//p' .env | head -1 | sed 's/^["'\'']//; s/["'\'']$//')
  export MENU_LLM_API_KEY
fi
# The two *_false flags are load-bearing, not cosmetic. Behind the publishing
# reverse proxy the browser's Origin is https://<app>.app.workbuddy.host while
# Streamlit binds 0.0.0.0:$PORT, so its XSRF/origin check rejects the websocket
# upgrade to /_stcore/stream with 403. The page still loads, so the failure looks
# like an app that hangs on a loading skeleton forever, with a healthy /_stcore/health.
exec streamlit run streamlit_app.py \
  --server.port "${PORT:-8501}" \
  --server.address 0.0.0.0 \
  --server.headless true \
  --server.fileWatcherType none \
  --server.enableCORS false \
  --server.enableXsrfProtection false \
  --browser.gatherUsageStats false
