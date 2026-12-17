#!/bin/sh
# after.sh PID command...: run command once process PID has exited
pid=$1; shift
while kill -0 "$pid" 2>/dev/null; do sleep 5; done
exec caffeinate -is "$@"
