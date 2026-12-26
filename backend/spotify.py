"""Small Spotify Web API client with Authorization Code OAuth."""
from __future__ import annotations

import os
import secrets
import time
from urllib.parse import urlencode

import requests

API = "https://api.spotify.com/v1"
AUTH = "https://accounts.spotify.com/authorize"
TOKEN = "https://accounts.spotify.com/api/token"
SCOPES = "user-read-playback-state user-modify-playback-state user-library-modify"


class SpotifyClient:
    def __init__(self):
        self.client_id = os.getenv("SPOTIFY_CLIENT_ID", "")
        self.client_secret = os.getenv("SPOTIFY_CLIENT_SECRET", "")
        self.redirect_uri = os.getenv("SPOTIFY_REDIRECT_URI", "http://127.0.0.1:8000/auth/callback")
        self.token = None
        self.oauth_state = None

    @property
    def configured(self):
        return bool(self.client_id and self.client_secret)

    def authorize_url(self):
        if not self.configured:
            raise ValueError("Set SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET in .env first")
        self.oauth_state = secrets.token_urlsafe(24)
        return AUTH + "?" + urlencode({"client_id": self.client_id, "response_type": "code",
            "redirect_uri": self.redirect_uri, "scope": SCOPES, "state": self.oauth_state, "show_dialog": "true"})

    def exchange(self, code: str, state: str):
        if not self.oauth_state or not secrets.compare_digest(state, self.oauth_state):
            raise ValueError("OAuth state mismatch; restart Spotify sign-in")
        response = requests.post(TOKEN, data={"grant_type": "authorization_code", "code": code,
            "redirect_uri": self.redirect_uri}, auth=(self.client_id, self.client_secret), timeout=15)
        response.raise_for_status()
        payload = response.json()
        payload["expires_at"] = time.time() + payload.get("expires_in", 3600)
        self.token = payload
        self.oauth_state = None

    def _refresh(self):
        if not self.token:
            raise PermissionError("Connect Spotify first")
        if self.token["expires_at"] > time.time() + 30:
            return
        response = requests.post(TOKEN, data={"grant_type": "refresh_token", "refresh_token": self.token["refresh_token"]},
                                 auth=(self.client_id, self.client_secret), timeout=15)
        response.raise_for_status()
        payload = response.json()
        payload["refresh_token"] = payload.get("refresh_token", self.token["refresh_token"])
        payload["expires_at"] = time.time() + payload.get("expires_in", 3600)
        self.token = payload

    def request(self, method: str, path: str, **kwargs):
        self._refresh()
        response = requests.request(method, API + path, headers={"Authorization": f"Bearer {self.token['access_token']}"}, timeout=15, **kwargs)
        if response.status_code == 204:
            return None
        if not response.ok:
            try:
                detail = response.json().get("error", {}).get("message", response.text)
            except Exception:
                detail = response.text
            raise RuntimeError(f"Spotify API {response.status_code}: {detail}")
        return response.json()

    def current_track(self):
        data = self.request("GET", "/me/player")
        if not data:
            return {"track": None, "is_playing": False, "device": None}
        item = data.get("item")
        track = None if not item else {"id": item.get("id"), "name": item.get("name"),
            "artists": [a["name"] for a in item.get("artists", [])], "album": item.get("album", {}).get("name"),
            "image": (item.get("album", {}).get("images") or [{}])[0].get("url"),
            "duration_ms": item.get("duration_ms", 0), "progress_ms": data.get("progress_ms", 0),
            "uri": item.get("uri")}
        device = data.get("device") or {}
        return {"track": track, "is_playing": data.get("is_playing", False),
                "device": {"name": device.get("name"), "type": device.get("type"), "volume_percent": device.get("volume_percent")}}

    def action(self, action: str):
        if action == "play_pause":
            current = self.request("GET", "/me/player")
            if current and current.get("is_playing"):
                self.request("PUT", "/me/player/pause")
            else:
                self.request("PUT", "/me/player/play")
        elif action == "next": self.request("POST", "/me/player/next")
        elif action == "previous": self.request("POST", "/me/player/previous")
        elif action == "like":
            current = self.request("GET", "/me/player")
            item = current.get("item") if current else None
            if not item or not item.get("id"): raise RuntimeError("No active track to like")
            self.request("PUT", "/me/tracks", params={"ids": item["id"]})
        elif action == "mute":
            current = self.request("GET", "/me/player")
            device = (current or {}).get("device") or {}
            volume = device.get("volume_percent")
            if volume is None: raise RuntimeError("Spotify did not report device volume")
            target = 35 if volume == 0 else 0
            self.request("PUT", "/me/player/volume", params={"volume_percent": target})
        else: raise ValueError(f"Unsupported Spotify action: {action}")
        return self.current_track()
