# Blink dashboard

A web page on your own computer showing each Blink camera's battery, location, motion, temperature and Wi-Fi. It updates by itself.

## Run it

Needs Python 3.10 or newer. From this folder:

    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
    .venv/bin/python app.py

On Windows, use `.venv\Scripts\pip` and `.venv\Scripts\python`.

Open http://localhost:8321 and sign in with your Blink email, password and the code Blink sends you.
To look around first without signing in, add `--demo`.

## Good to know

- **Battery** is OK or Low, plus voltage on models that send it. Blink doesn't give a percentage.
- **Location** is a label you type in. Blink cameras have no GPS.
- **Updates**: Blink is checked every 60 seconds, and the page every 5. This isn't instant motion alerting.
- **Last video** covers the past 7 days in Blink's cloud, and anything on a USB stick in your sync module. USB videos take longer to load, and first appear about a minute after the app starts.
- **Seen today and yesterday** counts people (adults, children) and pets (cats, dogs) in each clip, on this computer. The first run downloads about 125 MB of detection models, then checks today's and yesterday's clips, newest first.
  - Clips on one camera within 3 minutes of each other count as one visit. Someone who leaves and returns later is counted again, because nobody is identified.
  - Adult or child is a guess from appearance. When it's too close to call, the person is listed as "age unclear".
  - Only days when Blink recorded clips are covered, and the app must run at least every other day to catch them all.
  - Only two days are shown. Counts are kept for 90 days in `~/.blink-dashboard/sightings.json`. Clips themselves aren't kept.
- **Privacy**: the page only opens on this computer. The sign-in token is saved in `~/.blink-dashboard`; your password isn't. "Sign out" deletes the token.
- **New camera?** Restart the app to pick it up.
- Blink has no official API. This uses the community library [blinkpy](https://github.com/fronzbot/blinkpy), so a change by Blink can break it until blinkpy updates.

## Tests

    .venv/bin/python -m unittest
