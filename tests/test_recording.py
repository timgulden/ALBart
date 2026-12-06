"""What counts as the same recording."""

import pytest

from albart.core.recording import recording_key as key

SAME = [
    ("New Slang", "New Slang - 2021 Remaster"),
    ("Blackbird", "Blackbird - Remastered 2009"),
    ("Heart Of The Country", "Heart Of The Country - Remastered 2012"),
    ("Song", "Song (Remastered)"),
    ("Song", "Song - Mono"),
    ("Song", "Song - Single Version"),
    ("Song", "Song (Album Version)"),
    ("Song", "Song - Radio Edit"),
    ("Song", "Song (2009 Mix)"),
    ("Song", "Song [Deluxe Edition]"),
    ("Song", "Song - Bonus Track"),
    ("Song", 'Song (From "The Holdovers")'),
    ("Song", "Song (feat. Someone)"),
    ("Song", "SONG"),
    ("Café Song", "Cafe Song"),
    ("Don't Think Twice, It's All Right", "Don’t Think Twice, It’s All Right"),
    ("Song - Live", "Song (Live) - 2011 Remaster"),
]

DIFFERENT = [
    ("Song", "Song - Live"),
    ("Song", "Song (Demo)"),
    ("Song", "Song - Acoustic"),
    ("Song", "Song (Someone Remix)"),
    ("Song", "Song - Instrumental"),
    ("Song", "Song - Take 7"),
    ("Song", "Song (Taylor's Version)"),
    ("Song", "Song, Pt. 2"),
    ("Song to the Siren", "Song to the Siren - Take 7"),
    ("Symphony No. 5 - I. Allegro", "Symphony No. 5 - II. Andante"),
    ("Lake Of Fire", "Lake Of Fire - Live"),
]


@pytest.mark.parametrize("a,b", SAME)
def test_releases_of_one_recording_share_a_key(a, b):
    assert key(a, "Artist") == key(b, "Artist")


@pytest.mark.parametrize("a,b", DIFFERENT)
def test_different_versions_keep_different_keys(a, b):
    assert key(a, "Artist") != key(b, "Artist")


def test_artists_are_compared_as_a_full_set():
    assert key("Aria", "Bach, Glenn Gould") != key("Aria", "Bach, Lang Lang")
    assert key("Song", "A, B") == key("Song", "B, A")
    assert key("Song", "A") != key("Song", "A, B")
    assert key("Don't Think Twice", "Bob Dylan") != key("Don't Think Twice", "Peter, Paul and Mary")


def test_title_that_is_only_a_bracket_still_gets_a_key():
    assert key("(Untitled)", "A") == key("(untitled)", "A") != key("", "A")


class TestChooseKeeper:
    def test_plainest_title_is_kept(self):
        from albart.core.recording import choose_keeper
        assert choose_keeper([("b", "Karma Police - Remastered"), ("z", "Karma Police")]) == "z"

    def test_tie_goes_to_the_lowest_id(self):
        from albart.core.recording import choose_keeper
        assert choose_keeper([("b", "Kid - 2009 Remaster"), ("a", "Kid - 2006 Remaster")]) == "a"
