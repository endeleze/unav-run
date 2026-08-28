#!/bin/bash
# Start comparison web app and open in browser
cd "$(dirname "$0")"
echo "Starting web app on http://localhost:8080"
echo "Keys: ↑↓=navigate, 1-5=steps"
python3 app.py
