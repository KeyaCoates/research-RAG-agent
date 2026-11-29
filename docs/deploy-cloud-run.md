# Deploy to Cloud Run

Goal: a private Cloud Run service that answers questions from the FAA handbook chapters.

## Step 0: build the saved index (on your computer, PowerShell, key set)
    python scripts/build_index.py
This makes data/phak/index.npz. Commit it (about 5 MB). The server loads it so it only embeds the question.

## Step 1: one-time Google Cloud setup
1. Create a project at console.cloud.google.com (name: rag-assistant).
2. Link billing. Set a budget alert at 10 dollars (Billing > Budgets).
3. Install the gcloud CLI, then: gcloud auth login
4. gcloud config set project YOUR_PROJECT_ID
5. gcloud services enable run.googleapis.com secretmanager.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

## Step 2: store the Gemini key as a secret (never in the image or git)
PowerShell (echo -n does not work there):
    [IO.File]::WriteAllText("$PWD\key.tmp", $env:GEMINI_API_KEY)
    gcloud secrets create gemini-key --data-file=key.tmp
    Remove-Item key.tmp
Let Cloud Run read it (get PROJECT_NUMBER with: gcloud projects describe YOUR_PROJECT_ID --format="value(projectNumber)"):
    gcloud projects add-iam-policy-binding YOUR_PROJECT_ID --member="serviceAccount:PROJECT_NUMBER-compute@developer.gserviceaccount.com" --role="roles/secretmanager.secretAccessor"

## Step 3: deploy (PowerShell: keep the quotes around the env vars, the comma is a list operator otherwise)
    gcloud run deploy rag-assistant --source . --region us-central1 --no-allow-unauthenticated --set-secrets GEMINI_API_KEY=gemini-key:latest --set-env-vars "ROUTER_MODEL=gemini-3.5-flash-lite,GENERATION_MODEL=gemini-3.5-flash-lite" --max-instances 2 --memory 1Gi

If the build fails with a permission error, also grant roles/cloudbuild.builds.builder and roles/storage.objectUser to the same service account, then deploy again.
If index.npz is not found, check that .gitignore does not ignore it (git check-ignore -v data/phak/index.npz).

## Step 4: test (private service, so you send your own Google login token)
PowerShell:
    $token = gcloud auth print-identity-token
    $url = gcloud run services describe rag-assistant --region us-central1 --format "value(status.url)"
    curl.exe -H "Authorization: Bearer $token" "$url/health"
    $body = @{ question = "What does the altimeter show if the static port is blocked?" } | ConvertTo-Json
    Invoke-RestMethod -Method Post -Uri "$url/ask" -Headers @{ Authorization = "Bearer $token" } -ContentType "application/json" -Body $body | ConvertTo-Json
Without the token you get 403. That is the service being private on purpose.
Note: Cloud Run reserves the /healthz path (it returns a Google 404 before reaching the app), so the health check is /health.

## Cost and safety
- Private service (Google login required). max-instances 2 and a 6 per minute per IP limit add more protection.
- Cloud Run scales to zero, so idle cost is 0.
- To take it down: gcloud run services delete rag-assistant --region us-central1
