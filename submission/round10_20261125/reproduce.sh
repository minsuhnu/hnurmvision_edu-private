#!/usr/bin/env bash
set -eo pipefail

if [[ $# != 2 ]]; then
    printf 'Usage: bash %s NEW_OUTPUT OPENCV_4_11_PYTHON\n' "$0" >&2
    exit 2
fi

kit=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$kit/../.." && pwd)
model="$repo-model"
week3="$(dirname -- "$repo")/week3/week3_submission"
archive_python=$(realpath -- "$2")
out=$(realpath -m -- "$1")
mkdir -- "$out"
"$archive_python" -B -c 'import cv2; assert cv2.__version__ == "4.11.0", cv2.__version__'

(
    source /opt/ros/humble/setup.bash
    source "$repo/simulation/install_interfaces/setup.bash"
    /usr/bin/python3 -B "$kit/passive_observer.py" --repo "$repo" "$out/passive"
) > "$out/passive.log" 2>&1

/usr/bin/python3 -B "$repo/experiments/audit_course_evidence.py" \
    --repo "$repo" --assessment "$repo/submission/assessment_20261124_irK8Rd" \
    --week3 "$week3" --round7 "$repo/experiments/round7" --out "$out/course-evidence.json" \
    > "$out/course-audit.log" 2>&1
"$archive_python" -B "$kit/audit_exports.py" --repo "$repo" --model "$model" \
    --course-audit "$out/course-evidence.json" --observer "$out/passive" "$out/audit" \
    > "$out/export-audit.log" 2>&1

isolated=$(mktemp -d)
cp "$kit/sign_experiment.py" "$isolated/"
(
    cd "$isolated"
    sha256sum sign_experiment.py
    /usr/bin/python3 -B -m py_compile sign_experiment.py
    /usr/bin/python3 -B sign_experiment.py "$out/signs"
) > "$out/signs-isolated.log" 2>&1

printf 'Evidence written to %s\n' "$out"
