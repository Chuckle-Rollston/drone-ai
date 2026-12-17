#!/bin/sh
# after_all.sh PID command...: run command once process PID has exited and no other training (train.py, distill.py) is running.
# The check is repeated after a minute's quiet, so a queue that starts its next run a few seconds late is not overtaken.
# PATTERN (default train.py or distill.py in a command line) is only changed to test the queue.
pid=$1; shift; PATTERN=${PATTERN:-"scripts/(train|distill)\.py"}
while kill -0 "$pid" 2>/dev/null; do sleep 20; done
while :; do
    while pgrep -f "$PATTERN" >/dev/null; do sleep 20; done
    sleep 60
    pgrep -f "$PATTERN" >/dev/null || break
done
echo "queue free (waited for $pid and for $PATTERN), $(date)"
exec caffeinate -is "$@"
