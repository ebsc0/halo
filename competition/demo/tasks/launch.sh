#!/usr/bin/env bash
# Starts an application on the sandbox's desktop and maximizes its main window.
# bash launch.sh <pattern of the window's name> <command ...>
set -u
pattern=$1
shift
(nohup "$@" > /tmp/app.log 2>&1 &)
win=""
for _ in $(seq 60); do
  sleep 1
  win=$(xdotool search --name "$pattern" 2>/dev/null | head -1)
  [ -n "$win" ] && break
done
if [ -z "$win" ]; then
  echo "no window named $pattern after 60 s"
  cat /tmp/app.log
  exit 1
fi
sleep 3
wmctrl -i -r "$win" -b add,maximized_vert,maximized_horz
xdotool windowactivate "$win"
