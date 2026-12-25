#!/bin/sh
# Deploy the guest entrypoint on top of the exact private app image.
set -eu
: "${CLOUD_PROJECT:?Set CLOUD_PROJECT}" "${SIM_DATA:?Set SIM_DATA}"
region=${CLOUD_REGION:-us-east1}
export CLOUDSDK_CORE_PROJECT="$CLOUD_PROJECT" CLOUDSDK_RUN_REGION="$region"
auth=$(python -c 'from guest import derive; import secrets,getpass
password=getpass.getpass("Guest password: ")
if not password: raise ValueError("Password required")
salt=secrets.token_bytes(16)
print(salt.hex()+":"+derive(password,salt).hex())')
revision=$(gcloud run services describe sunday --format='value(status.latestReadyRevisionName)')
image=$(gcloud run revisions describe "$revision" --format='value(status.imageDigest)')
envs=$(gcloud run revisions describe "$revision" --format=json | python -c 'import json,sys
env={x["name"]:x.get("value") for x in json.load(sys.stdin)["spec"]["containers"][0]["env"]}
keys=["SLEEPER_LEAGUE_ID","MODEL_BUCKET"]
if not all(env.get(k) for k in keys): raise ValueError("Missing league or model configuration")
print(",".join(k+"="+env[k] for k in keys))')
bundle=$(mktemp -d "$SIM_DATA/guest-XXXXXXXX")
cp guest.py "$bundle/"
printf 'FROM %s\nCOPY guest.py ./guest.py\nCMD ["python","guest.py"]\n' "$image" > "$bundle/Dockerfile"
gcloud run deploy sunday-guest --source="$bundle" --region="$region" --project="$CLOUD_PROJECT" \
  --service-account="sunday-guest@$CLOUD_PROJECT.iam.gserviceaccount.com" \
  --set-env-vars="$envs,GUEST_VERIFIER=$auth" --command=python --args=guest.py \
  --min-instances=0 --max-instances=1 --concurrency=1 --memory=2Gi --cpu=1 \
  --timeout=120 --allow-unauthenticated --quiet
