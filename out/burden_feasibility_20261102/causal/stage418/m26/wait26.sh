while pgrep -f "run26.sh rest (own|other):6" > /dev/null; do sleep 15; done; tail -n 2 m26/train_own.log m26/train_other.log
