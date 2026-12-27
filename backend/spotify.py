"""Stateless Spotify Web API proxy for per-browser PKCE tokens."""
from __future__ import annotations

import os

import requests

API = "https://api.spotify.com/v1"


class SpotifyClient:
    """Spotify calls use the caller's bearer token; no visitor token is shared or stored server-side."""

    def __init__(self):
        self.client_id = os.getenv("SPOTIFY_CLIENT_ID", "")
        self.redirect_uri = os.getenv("SPOTIFY_REDIRECT_URI", "http://127.0.0.1:8000/")

    @property
    def configured(self):
        return bool(self.client_id)

    def request(self, access_token: str, method: str, path: str, **kwargs):
        if not access_token:
            raise PermissionError("Connect your Spotify account first")
        response = requests.request(
            method, API + path,
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=15, **kwargs,
        )
        if response.status_code == 204:
            return None
        if not response.ok:
            try:
                detail = response.json().get("error", {}).get("message", response.text)
            except Exception:
                detail = response.text
            raise RuntimeError(f"Spotify API {response.status_code}: {detail}")
        return response.json()

    def current_track(self, access_token: str):
        data = self.request(access_token, "GET", "/me/player")
        if not data:
            return {"track": None, "is_playing": False, "device": None}
        item = data.get("item")
        track = None if not item else {
            "id": item.get("id"), "name": item.get("name"),
            "artists": [artist["name"] for artist in item.get("artists", [])],
            "album": item.get("album", {}).get("name"),
            "image": (item.get("album", {}).get("images") or [{}])[0].get("url"),
            "duration_ms": item.get("duration_ms", 0), "progress_ms": data.get("progress_ms", 0),
            "uri": item.get("uri"),
        }
        device = data.get("device") or {}
        return {
            "track": track, "is_playing": data.get("is_playing", False),
            "device": {"name": device.get("name"), "type": device.get("type"),
                       "volume_percent": device.get("volume_percent")},
        }

    def action(self, action: str, access_token: str):
        if action == "play_pause":
            current = self.request(access_token, "GET", "/me/player")
            if current and current.get("is_playing"):
                self.request(access_token, "PUT", "/me/player/pause")
            else:
                self.request(access_token, "PUT", "/me/player/play")
        elif action == "next":
            self.request(access_token, "POST", "/me/player/next")
        elif action == "previous":
            self.request(access_token, "POST", "/me/player/previous")
        elif action == "like":
            current = self.request(access_token, "GET", "/me/player")
            item = current.get("item") if current else None
            if not item or not item.get("id"):
                raise RuntimeError("No active track to like")
            self.request(access_token, "PUT", "/me/tracks", params={"ids": item["id"]})
        elif action == "mute":
            current = self.request(access_token, "GET", "/me/player")
            device = (current or {}).get("device") or {}
            volume = device.get("volume_percent")
            if volume is None:
                raise RuntimeError("Spotify did not report device volume")
            self.request(access_token, "PUT", "/me/player/volume",
                         params={"volume_percent": 35 if volume == 0 else 0})
        else:
            raise ValueError(f"Unsupported Spotify action: {action}")
        return self.current_track(access_token)
