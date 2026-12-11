#!/bin/bash

set -e

source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"

cd "$PROJECT_DIR"

case "${1:-ro}" in
    rw)
        exec "$APPTAINER_BIN" exec \
            --fakeroot \
            --nv \
            --overlay "$OVERLAY":rw \
            "$SIF" \
            /bin/bash --rcfile /ext3/env.sh -i
        ;;
    ro)
        exec "$APPTAINER_BIN" exec \
            --nv \
            --overlay "$OVERLAY":ro \
            "$SIF" \
            /bin/bash --rcfile /ext3/env.sh -i
        ;;
    *)
        echo "Usage: $0 [ro|rw]"
        exit 1
        ;;
esac
