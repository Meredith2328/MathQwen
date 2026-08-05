#!/bin/bash
echo '--- search experiment dirs ---'
find ~ -maxdepth 6 -type d -name '*conversion*' 2>/dev/null | head
echo '--- search log files under .nemo/.cache ---'
find ~/.nemo ~/.cache ~/.local -type f \( -name '*.log' -o -name 'stdout*' -o -name 'stderr*' \) -mmin -60 2>/dev/null | head -20
