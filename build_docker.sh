#!/bin/bash
NAMESPACE="${1:-codebase_b802_app}"
docker build -t "$NAMESPACE" .