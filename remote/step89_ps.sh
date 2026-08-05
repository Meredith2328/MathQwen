#!/bin/bash
ps aux | grep -E 'python' | grep -vE 'grep|node_exporter|networkd|fail2ban|pipewire|gdm' | head -15
