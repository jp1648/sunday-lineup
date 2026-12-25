#!/bin/sh
set -eu
: "${CLOUD_PROJECT:?Set CLOUD_PROJECT to your billing-enabled project}"
region=${CLOUD_REGION:-us-east1}
runtime="sunday-runtime@${CLOUD_PROJECT}.iam.gserviceaccount.com"
if ! gcloud iam service-accounts describe "$runtime" --project="$CLOUD_PROJECT" >/dev/null 2>&1; then
  gcloud iam service-accounts create sunday-runtime --project="$CLOUD_PROJECT" --display-name="Sunday runtime"
fi
bundle=$(python stage.py)
models=${MODEL_BUCKET:-$CLOUD_PROJECT-sunday-models}
bucket=${TRACKER_BUCKET:-$CLOUD_PROJECT-forecast-log}
: "${SLEEPER_LEAGUE_ID:?Set the Sleeper league for the app and tracker}"
set -- "--update-env-vars=SLEEPER_LEAGUE_ID=$SLEEPER_LEAGUE_ID,TRACKER_BUCKET=$bucket,MODEL_BUCKET=$models"
gcloud run deploy sunday --project="$CLOUD_PROJECT" --region="$region" --source="$bundle" "$@" \
  --service-account="$runtime" --iap --no-allow-unauthenticated --min-instances=0 --max-instances=1 --concurrency=1 \
  --memory=2Gi --cpu=1 --timeout=120 --quiet
url=$(gcloud run services describe sunday --region="$region" --project="$CLOUD_PROJECT" --format='value(status.url)')
code=$(curl -s -H 'Accept: application/json' -o /dev/null -w '%{http_code}' "$url/meta")
case "$code" in 401|403) ;; *) echo "Unexpected anonymous response $code" >&2; exit 1;; esac
curl -fsS -o /dev/null -H 'Accept: text/html' -w '%{redirect_url}' "$url/" | grep -q '^https://accounts[.]google[.]com/'
echo "Confirm both engines in a signed-in browser."
echo "Verified private service at $url"

# Pin the worker to the exact data and code revision serving the app.
revision=$(gcloud run services describe sunday --region="$region" --project="$CLOUD_PROJECT" --format='value(status.latestReadyRevisionName)')
image=$(gcloud run revisions describe "$revision" --region="$region" --project="$CLOUD_PROJECT" --format='value(status.imageDigest)')
test -n "$image"
gcloud run jobs deploy sunday-tracker --region="$region" --project="$CLOUD_PROJECT" \
  --image="$image" --command=python --args=tracker.py --service-account="$runtime" \
  --memory=2Gi --cpu=1 --tasks=1 --max-retries=1 --task-timeout=240s "$@" --quiet
clock="sunday-clock@$CLOUD_PROJECT.iam.gserviceaccount.com"
gcloud run jobs add-iam-policy-binding sunday-tracker --project="$CLOUD_PROJECT" --region="$region" \
  --member="serviceAccount:$clock" --role=roles/run.invoker --format=none
action=create
if gcloud scheduler jobs describe sunday-tracker --location="$region" --project="$CLOUD_PROJECT" >/dev/null 2>&1; then
  action=update
fi
gcloud scheduler jobs "$action" http sunday-tracker --location="$region" --project="$CLOUD_PROJECT" \
  --schedule='2,12,22,32,42,52 0,7-23 * 1,9-12 *' --time-zone=America/New_York \
  --uri="https://run.googleapis.com/v2/projects/$CLOUD_PROJECT/locations/$region/jobs/sunday-tracker:run" \
  --http-method=POST --oauth-service-account-email="$clock" --message-body='{}' --format=none
gcloud run jobs execute sunday-tracker --project="$CLOUD_PROJECT" --region="$region" --wait

# Training uses an independent service account with create/read on the model bucket.
gcloud run jobs deploy sunday-trainer --region="$region" --project="$CLOUD_PROJECT" \
  --image="$image" --command=python --args=trainer.py \
  --service-account="sunday-trainer@$CLOUD_PROJECT.iam.gserviceaccount.com" \
  --memory=4Gi --cpu=2 --tasks=1 --max-retries=1 --task-timeout=900s \
  --set-env-vars="SLEEPER_LEAGUE_ID=$SLEEPER_LEAGUE_ID,MODEL_BUCKET=$models" --quiet
gcloud run jobs add-iam-policy-binding sunday-trainer --project="$CLOUD_PROJECT" --region="$region" \
  --member="serviceAccount:$clock" --role=roles/run.invoker --format=none
action=create
if gcloud scheduler jobs describe sunday-trainer --location="$region" --project="$CLOUD_PROJECT" >/dev/null 2>&1; then
  action=update
fi
gcloud scheduler jobs "$action" http sunday-trainer --location="$region" --project="$CLOUD_PROJECT" \
  --schedule='0 12,18 * 1,9-12 WED,THU' --time-zone=America/New_York \
  --uri="https://run.googleapis.com/v2/projects/$CLOUD_PROJECT/locations/$region/jobs/sunday-trainer:run" \
  --http-method=POST --oauth-service-account-email="$clock" --message-body='{}' --format=none
