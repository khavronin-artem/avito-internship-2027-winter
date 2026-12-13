#!/usr/bin/env bash
set -euo pipefail

work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
repo="$work/project's copy"
scripts=$(cd "$(dirname "$0")/../scripts" && pwd)
export MOCK_VM="$work/vm"
export I2I_CLOUD_CONFIG="$work/vm.env"
export PATH="$work/bin:$PATH"
mkdir -p "$work/bin" "$repo/scripts" "$repo/mlruns/0/run" "$MOCK_VM/jobs"
cp "$scripts/cloud" "$repo/scripts/"
touch "$work/key"
printf 'YC_PROFILE=test\nYC_FOLDER_ID=folder\nVM_NAME=vm\nSSH_KEY=%q\n' "$work/key" > "$I2I_CLOUD_CONFIG"

cat > "$work/bin/yc" <<'EOF'
#!/usr/bin/env bash
echo '{"status":"RUNNING","id":"test","network_interfaces":[{"primary_v4_address":{"one_to_one_nat":{"address":"test"}}}]}'
EOF
cat > "$work/bin/ssh" <<'EOF'
#!/usr/bin/env bash
command=${!#}
exec bash -c "${command//\/srv\/i2i/$MOCK_VM}"
EOF
cat > "$work/bin/rsync" <<'EOF'
#!/usr/bin/env bash
set -eu
destination=${!#}
destination=${destination#*:}
cp -a "${@: -3:2}" "${destination/\/srv\/i2i/$MOCK_VM}"
EOF
chmod +x "$work/bin/"*

cd "$repo"
old=${repo//\'/\'\'}/mlruns
sqlite3 -bail mlflow.db <<SQL
CREATE TABLE experiments (artifact_location TEXT);
INSERT INTO experiments VALUES ('$old/0');
CREATE TABLE runs (artifact_uri TEXT);
INSERT INTO runs VALUES ('file://$old/0/run'), ('s3://bucket/artifacts');
SQL
echo artifact > mlruns/0/run/config.yaml
scripts/cloud import-mlflow

db=$MOCK_VM/tracking/mlflow.db
[[ $(sqlite3 "$db" 'SELECT artifact_location FROM experiments') == /srv/i2i/tracking/mlruns/0 ]]
[[ $(sqlite3 "$db" 'SELECT artifact_uri FROM runs ORDER BY rowid') == \
    $'file:///srv/i2i/tracking/mlruns/0/run\ns3://bucket/artifacts' ]]
[[ $(sqlite3 mlflow.db 'SELECT artifact_location FROM experiments') == "$repo/mlruns/0" ]]
[[ $(cat "$MOCK_VM/tracking/mlruns/0/run/config.yaml") == artifact ]]
if scripts/cloud import-mlflow; then exit 1; fi
