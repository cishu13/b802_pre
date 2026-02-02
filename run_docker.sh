#!/bin/bash
NAMESPACE="${1:-codebase_b802_app}"
shift 2>/dev/null || true

DETACH=""
RM_FLAG="--rm"

for arg in "$@"; do
    case "$arg" in
        -d|--detach) DETACH="-d" ;;
        -k|--keep) RM_FLAG="" ;;
    esac
done

# Run with interactive terminal
# Note: For audio access, you may need to add --device=/dev/snd on Linux
docker run $DETACH -it $RM_FLAG "$NAMESPACE"