"""Tests for effects/spotify.py against a fake spotipy client (no network)."""

from __future__ import annotations

from albart.effects.spotify import SpotifyClient, _same_recording


class FakeSp:
    """Stands in for spotipy.Spotify."""

    def __init__(self, playback=None, tracks=None):
        self.playback = playback
        self.tracks = tracks or {}
        self.track_calls = 0

    def current_playback(self):
        return self.playback

    def track(self, track_id):
        self.track_calls += 1
        return self.tracks[track_id]

    def start_playback(self, **kwargs):
        return None

    queued: list = []
    next_calls = 0
    next_fails = False

    def add_to_queue(self, uri, **kwargs):
        self.queued = [*self.queued, uri]

    def next_track(self, **kwargs):
        self.next_calls += 1
        if self.next_fails:
            raise ConnectionError("no active device")


def _item(track_id, name="Song", artist="Artist", duration_ms=200_000, isrc=None):
    item = {
        "id": track_id,
        "name": name,
        "artists": [{"name": artist}],
        "duration_ms": duration_ms,
    }
    if isrc:
        item["external_ids"] = {"isrc": isrc}
    return item


def _playback(item, **overrides):
    pb = {
        "item": item,
        "is_playing": True,
        "progress_ms": 30_000,
        "device": {"id": "dev1", "name": "Downstairs", "volume_percent": 40},
    }
    pb.update(overrides)
    return pb


class TestPollPlayback:
    def test_reports_playing_track(self):
        client = SpotifyClient(sp=FakeSp(_playback(_item("X"))))
        snap = client.poll_playback()
        assert snap.current_track_id == "X"
        assert snap.is_playing
        assert snap.progress_ms == 30_000
        assert snap.duration_ms == 200_000
        assert snap.volume == 40

    def test_null_volume_does_not_lose_the_track(self):
        """Some devices report ``volume_percent: null``."""
        pb = _playback(_item("X"))
        pb["device"]["volume_percent"] = None
        snap = SpotifyClient(sp=FakeSp(pb)).poll_playback()
        assert snap.current_track_id == "X"
        assert snap.is_playing
        assert snap.volume == -1

    def test_null_progress_does_not_lose_the_track(self):
        snap = SpotifyClient(sp=FakeSp(_playback(_item("X"), progress_ms=None))).poll_playback()
        assert snap.current_track_id == "X"
        assert snap.progress_ms == 0

    def test_null_volume_with_no_item(self):
        pb = {"item": None, "is_playing": True,
              "device": {"id": "dev1", "name": "D", "volume_percent": None}}
        snap = SpotifyClient(sp=FakeSp(pb)).poll_playback()
        assert snap.current_track_id is None
        assert snap.is_playing
        assert snap.volume == -1

    def test_device_remembered_even_without_item(self):
        """A device seen while playing a podcast is still a usable fallback."""
        pb = {"item": None, "is_playing": True,
              "device": {"id": "dev9", "name": "Kitchen", "volume_percent": 10}}
        client = SpotifyClient(sp=FakeSp(pb))
        client.poll_playback()
        assert client._relink["device_id"] == "dev9"


class NoActiveDevice(FakeSp):
    """Spotify refuses a play that names no device; one that does works."""

    def __init__(self, devices, **kwargs):
        super().__init__(**kwargs)
        self._devices = devices
        self.started_on = []

    def devices(self):
        if self._devices is None:
            raise ConnectionError("timeout")
        return {"devices": self._devices}

    def start_playback(self, **kwargs):
        if "device_id" not in kwargs:
            import spotipy
            raise spotipy.SpotifyException(404, -1, "Player command failed", reason="NO_ACTIVE_DEVICE")
        self.started_on.append(kwargs["device_id"])


def _device(device_id, name, **extra):
    return {"id": device_id, "name": name, "is_active": False, "is_restricted": False, **extra}


class TestNoActiveDevice:
    """A freshly started DJ has seen no device; Spotify has none active."""

    @staticmethod
    def _client(monkeypatch, devices, local="Tim’s MacBook Pro (2)"):
        from albart.effects import spotify
        monkeypatch.setattr(spotify, "_local_computer_name", lambda: local)
        sp = NoActiveDevice(devices)
        return SpotifyClient(sp=sp), sp

    def test_first_play_goes_to_the_spotify_app_on_this_computer(self, monkeypatch):
        client, sp = self._client(monkeypatch, [
            _device("avr1", "409536372917183e"), _device("mac", "Tim’s MacBook Pro (2)")])
        assert client.play_track("X") is True
        assert sp.started_on == ["mac"]

    def test_the_only_device_is_used(self, monkeypatch):
        client, sp = self._client(monkeypatch, [_device("phone", "iPhone")])
        assert client.play_track("X") is True and sp.started_on == ["phone"]

    def test_device_the_music_was_last_on_wins(self, monkeypatch):
        client, sp = self._client(monkeypatch, [
            _device("dev1", "Downstairs"), _device("mac", "Tim’s MacBook Pro (2)")])
        client._relink["device_id"] = "dev1"
        assert client.resume() is True and sp.started_on == ["dev1"]

    def test_remembered_device_that_is_gone_falls_back_to_this_computer(self, monkeypatch):
        client, sp = self._client(monkeypatch, [
            _device("kitchen", "Kitchen"), _device("mac", "Tim’s MacBook Pro (2)")])
        client._relink["device_id"] = "dev1"
        assert client.play_track("X") is True and sp.started_on == ["mac"]

    def test_several_devices_elsewhere_is_not_guessed(self, monkeypatch, caplog):
        client, sp = self._client(monkeypatch, [
            _device("a", "Kitchen"), _device("b", "Downstairs")])
        assert client.play_track("X") is False and sp.started_on == []
        assert "Kitchen, Downstairs" in caplog.text

    def test_no_devices_at_all_fails_and_says_so(self, monkeypatch, caplog):
        client, sp = self._client(monkeypatch, [])
        assert client.play_track("X") is False
        assert "is Spotify open?" in caplog.text

    def test_restricted_device_is_not_used(self, monkeypatch):
        client, sp = self._client(monkeypatch, [_device("tv", "TV", is_restricted=True)])
        assert client.play_track("X") is False

    def test_device_list_unavailable_still_tries_the_remembered_one(self, monkeypatch):
        client, sp = self._client(monkeypatch, None)
        client._relink["device_id"] = "dev1"
        assert client.play_track("X") is True and sp.started_on == ["dev1"]

    def test_queueing_uses_the_same_fallback(self, monkeypatch):
        client, sp = self._client(monkeypatch, [_device("mac", "Tim’s MacBook Pro (2)")])
        queued_on = []

        def add_to_queue(uri, **kwargs):
            if "device_id" not in kwargs:
                import spotipy
                raise spotipy.SpotifyException(404, -1, "x", reason="NO_ACTIVE_DEVICE")
            queued_on.append(kwargs["device_id"])

        sp.add_to_queue = add_to_queue
        assert client.queue_track("X") is True and queued_on == ["mac"]


class TestFailedPoll:
    def test_failed_poll_is_no_information_not_stopped(self):
        class Broken(FakeSp):
            def current_playback(self):
                raise ConnectionError("reset by peer")

        snap = SpotifyClient(sp=Broken()).poll_playback()
        assert snap.ok is False

    def test_successful_empty_poll_is_information(self):
        assert SpotifyClient(sp=FakeSp(None)).poll_playback().ok is True


class TestCanonicalId:
    def test_relinked_track_maps_back_to_requested(self):
        sp = FakeSp(
            _playback(_item("Y", isrc="US1")),
            tracks={"X": _item("X", isrc="US1"), "Y": _item("Y", isrc="US1")},
        )
        client = SpotifyClient(sp=sp)
        assert client.play_track("X")
        assert client.poll_playback().current_track_id == "X"
        calls = sp.track_calls
        assert client.poll_playback().current_track_id == "X"
        assert sp.track_calls == calls  # alias cached, no further lookups

    def test_explicit_request_for_an_aliased_id_is_reported_as_itself(self):
        """Y was learned as an alias of X; later the DJ plays Y on purpose."""
        sp = FakeSp(
            _playback(_item("Y", isrc="US1")),
            tracks={"X": _item("X", isrc="US1"), "Y": _item("Y", isrc="US1")},
        )
        client = SpotifyClient(sp=sp)
        client.play_track("X")
        assert client.poll_playback().current_track_id == "X"
        client.play_track("Y")
        assert client.poll_playback().current_track_id == "Y"

    def test_different_recording_is_not_aliased(self):
        sp = FakeSp(
            _playback(_item("Z", name="Other", isrc="US2")),
            tracks={"X": _item("X", isrc="US1"), "Z": _item("Z", name="Other", isrc="US2")},
        )
        client = SpotifyClient(sp=sp)
        client.play_track("X")
        assert client.poll_playback().current_track_id == "Z"


class TestSameRecording:
    def test_same_isrc(self):
        assert _same_recording(_item("a", isrc="US1"), _item("b", name="Other", isrc="US1"))

    def test_title_artist_duration_fallback(self):
        assert _same_recording(_item("a"), _item("b", duration_ms=201_000))
        assert not _same_recording(_item("a"), _item("b", duration_ms=260_000))
        assert not _same_recording(_item("a"), _item("b", artist="Someone Else"))

    def test_empty_metadata_never_matches(self):
        assert not _same_recording({}, {})
        assert not _same_recording({"name": "Song"}, {"name": "Song"})


class TestLibraryAlias:
    def test_alias_applies_even_before_anything_was_requested(self):
        """After a restart nothing has been requested yet, but ingestion
        found that the playing ID is another release of a library track."""
        client = SpotifyClient(sp=FakeSp(_playback(_item("Y"))))
        assert client.poll_playback().current_track_id == "Y"
        client.add_alias("Y", "X")
        assert client.poll_playback().current_track_id == "X"


class Limited(FakeSp):
    """Spotify is rate-limiting /tracks: every lookup fails."""

    def track(self, track_id):
        self.track_calls += 1
        raise ConnectionError("429")


class TestNoPerTrackLookups:
    def test_relink_is_recognised_from_titles_without_any_lookup(self):
        sp = Limited(_playback(_item("Y", name="New Slang - 2021 Remaster", artist="The Shins")))
        client = SpotifyClient(sp=sp)
        client.set_library_lookup(lambda tid: ("New Slang", "The Shins") if tid == "X" else None)
        client.play_track("X")
        assert client.poll_playback().current_track_id == "X"
        assert sp.track_calls == 0

    def test_failed_relink_check_is_not_repeated_every_poll(self):
        sp = Limited(_playback(_item("Z", name="Something Else")))
        client = SpotifyClient(sp=sp)
        client.set_library_lookup(lambda tid: ("New Slang", "The Shins"))
        client.play_track("X")
        for _ in range(20):
            assert client.poll_playback().current_track_id == "Z"
        assert sp.track_calls == 1

    def test_title_of_a_playing_track_needs_no_lookup(self):
        sp = Limited(_playback(_item("Y", name="Song", artist="Artist")))
        client = SpotifyClient(sp=sp)
        client.poll_playback()
        assert client.get_track_metadata("Y") == ("Song", "Artist")
        assert sp.track_calls == 0

    def test_queued_track_that_spotify_relinks_is_recognised(self):
        """Seen live: a queued track comes back under its remaster's ID."""
        sp = Limited(_playback(_item("A", name="First", artist="One")))
        client = SpotifyClient(sp=sp)
        client.set_library_lookup(
            lambda tid: {"X": ("Holiday Flight", "Art Pepper")}.get(tid))
        client.play_track("A")
        assert client.queue_track("X")
        assert sp.queued == ["spotify:track:X"]
        assert client.poll_playback().current_track_id == "A"
        sp.playback = _playback(_item("Y", name="Holiday Flight - Remastered 2025",
                                      artist="Art Pepper"))
        assert client.poll_playback().current_track_id == "X"
        assert sp.track_calls == 0

    def test_clearing_the_queue_is_best_effort(self):
        sp = Limited(_playback(_item("A")))
        client = SpotifyClient(sp=sp)
        client.queue_track("X")
        client.clear_queued()
        assert sp.next_calls == 1
        sp.next_fails = True
        client.clear_queued()          # no device, nothing queued: no exception

    def test_track_object_of_a_playing_track_is_kept_for_ingestion(self):
        item = _item("Y", name="Song", artist="Artist")
        sp = Limited(_playback(item))
        client = SpotifyClient(sp=sp)
        client.poll_playback()
        assert client.get_track_item("Y") == item
        assert client.get_track_item("never-seen") is None
        assert sp.track_calls == 0

    def test_failed_metadata_lookup_is_not_repeated(self):
        sp = Limited()
        client = SpotifyClient(sp=sp)
        for _ in range(10):
            assert client.get_track_metadata("Q") is None
        assert sp.track_calls == 1
