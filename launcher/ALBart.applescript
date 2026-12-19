-- ALBart launcher (macOS).
--
-- If the DJ server is not answering, opens a Terminal window that runs
-- ./start, then waits (up to a minute) for the API and the UI to come up.
-- Either way it finishes by opening the Control Center in the browser.
--
-- This is a template: launcher/install.sh fills in __ALBART_DIR__ with the
-- checkout's absolute path and compiles it into ALBart.app.

property albartDir : "__ALBART_DIR__"

on isUp(theUrl)
	set code to do shell script "curl -s -m 2 -o /dev/null -w '%{http_code}' " & quoted form of theUrl & " || true"
	return code is "200"
end isUp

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
