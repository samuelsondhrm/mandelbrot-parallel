#!/usr/bin/env bash
# Helper for the local Open MPI cluster (Docker Compose). Run from WSL, Linux,
# macOS, or Git Bash.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
export HOST_UID="${HOST_UID:-$(id -u)}"
export HOST_GID="${HOST_GID:-$(id -g)}"
export MSYS_NO_PATHCONV=1

HOSTFILE="hostfile"
CONTAINER_HOSTFILE="src/open-mpi/docker/hostfile"
MAX_NODES=8

usage() {
    cat <<'EOF'
Usage: bash cluster.sh <command> [args]

  up <nodes> [cpus]   Build the image and start <nodes> containers (1-8),
                      each limited to [cpus] CPUs (default 1). Writes hostfile.
  compile             Build serial and Open MPI binaries inside the cluster.
  run <np> <w> <h> <k> <cR> <cI> <vW> <output.jpg>
                      mpirun -n <np> across the nodes. Paths are relative to the
                      repository root, e.g. src/open-mpi/output/v1.jpg
  shell               Open a shell on node1 as the mpi user.
  down                Stop and remove the containers.
EOF
}

compose_exec() {
    docker compose exec -T -u mpi -w /work "$@"
}

cmd_up() {
    local nodes="${1:-}" cpus="${2:-1}"
    if ! [[ "$nodes" =~ ^[0-9]+$ ]] || ((nodes < 1 || nodes > MAX_NODES)); then
        echo "nodes must be an integer between 1 and $MAX_NODES" >&2
        exit 2
    fi
    if ! [[ "$cpus" =~ ^[0-9]+$ ]] || ((cpus < 1)); then
        echo "cpus must be a positive integer" >&2
        exit 2
    fi

    local host_cpus
    host_cpus="$(docker info --format '{{.NCPU}}')"
    if ((nodes * cpus > host_cpus)); then
        echo "WARNING: $nodes nodes x $cpus CPUs = $((nodes * cpus)) exceeds the" \
             "$host_cpus CPUs Docker can use; timings will be unreliable." >&2
    fi

    export CPUS_PER_NODE="$cpus"
    docker compose build node1

    local services=() i
    for ((i = 1; i <= nodes; i++)); do
        services+=("node$i")
    done
    docker compose up -d --remove-orphans "${services[@]}"

    : >"$HOSTFILE"
    for ((i = 1; i <= nodes; i++)); do
        echo "node$i slots=$cpus" >>"$HOSTFILE"
    done

    local attempt
    for ((i = 2; i <= nodes; i++)); do
        for ((attempt = 1; attempt <= 30; attempt++)); do
            if compose_exec node1 ssh -o BatchMode=yes "node$i" true \
                2>/dev/null; then
                break
            fi
            sleep 1
        done
        if ((attempt > 30)); then
            echo "node1 cannot reach node$i over SSH" >&2
            exit 1
        fi
    done
    echo "Cluster ready: $nodes nodes x $cpus CPUs (hostfile: $HOSTFILE)"
}

cmd_compile() {
    compose_exec node1 make -B build mpi
}

cmd_run() {
    local np="${1:-}"
    if ! [[ "$np" =~ ^[0-9]+$ ]] || ((np < 1)); then
        echo "usage: bash cluster.sh run <np> <w> <h> <k> <cR> <cI> <vW> <output.jpg>" >&2
        exit 2
    fi
    shift
    compose_exec node1 mpirun --hostfile "$CONTAINER_HOSTFILE" -n "$np" \
        ./src/open-mpi/mpi "$@"
}

cmd_shell() {
    docker compose exec -u mpi -w /work node1 bash
}

cmd_down() {
    docker compose down
}

case "${1:-}" in
    up) shift; cmd_up "$@" ;;
    compile) cmd_compile ;;
    run) shift; cmd_run "$@" ;;
    shell) cmd_shell ;;
    down) cmd_down ;;
    *) usage; exit 2 ;;
esac
