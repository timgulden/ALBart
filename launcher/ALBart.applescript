-- ALBart launcher (macOS).
--
-- Opens Spotify in the background if it is not running (the DJ can only
-- start music on a device Spotify knows about); if Spotify is not installed,
-- says so and carries on, since a phone or speaker can still be the player.
-- If the DJ server is not answering, opens a Terminal window that runs
-- ./start, then waits (up to a minute) for the API and the UI to come up.
-- Either way it finishes by opening the Control Center in the browser.
--
-- Spotify is handled with shell commands, not "tell application": that
-- needs no extra permission and compiles on a Mac without Spotify.
--
-- This is a template: launcher/install.sh fills in __ALBART_DIR__ with the
-- checkout's absolute path and compiles it into ALBart.app.

property albartDir : "__ALBART_DIR__"

on isUp(theUrl)
	set code to do shell script "curl -s -m 2 -o /dev/null -w '%{http_code}' " & quoted form of theUrl & " || true"
	return code is "200"
end isUp

on shellOK(command)
	try
		do shell script command
		return true
	on error
		return false
	end try
end shellOK

on spotifyInstalled()
	return shellOK("[ -d /Applications/Spotify.app ] || [ -d \"$HOME/Applications/Spotify.app\" ] || mdfind \"kMDItemCFBundleIdentifier == 'com.spotify.client'\" | grep -q .")
end spotifyInstalled

if not shellOK("pgrep -x Spotify") then
	if spotifyInstalled() then
		-- In the background: the Control Center is what the user asked for.
		shellOK("open -g -b com.spotify.client || open -g -a Spotify")
	else
		display dialog "Spotify is not installed on this Mac." & return & return & ¬
			"ALBart plays music through Spotify. It can still control Spotify on another device, such as a phone or a speaker: start something playing there first, then use ALBart." & return & return & ¬
			"To play on this Mac, install the Spotify app and sign in." ¬
			with title "ALBart" buttons {"OK"} default button "OK" with icon caution
	end if
end if

if not isUp("http://127.0.0.1:8765/api/status") then
	tell application "Terminal"
		activate
		do script "cd " & quoted form of albartDir & " && ./start"
	end tell
	repeat 60 times
		if isUp("http://127.0.0.1:8765/api/status") and isUp("http://localhost:5173/") then exit repeat
		delay 1
	end repeat
end if

open location "http://localhost:5173/"
