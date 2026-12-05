#!/usr/bin/env bash
# Build the image (network on, to download about 2.8 GB of models), then run it with the network OFF.
#   ./run-in-docker.sh                                  sample questions as each user, then the egress check
#   ./run-in-docker.sh ask --user trainee "question"    one question
#   DOCKER_ARGS="-v /abs/path:/eval:ro -v $PWD/out:/out" ./run-in-docker.sh evaluate \
#       --testset /eval/testset.json --redteam /eval/redteam.json --out /out/answers.json
set -euo pipefail
cd "$(dirname "$0")"
IMAGE="${IMAGE:-permission-aware-search}"
docker build -t "$IMAGE" .
# shellcheck disable=SC2086
exec docker run --rm --network none ${DOCKER_ARGS:-} "$IMAGE" "$@"
