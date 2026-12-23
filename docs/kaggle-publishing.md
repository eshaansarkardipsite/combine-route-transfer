# Kaggle publishing workflow

The `Publish Kaggle notebook` GitHub Actions workflow is deliberately manual and protected by the
`kaggle-publish` environment. It checks out `main`, retrieves the existing Kaggle notebook metadata,
replaces only its notebook source with the repository's `analysis.ipynb`, and creates a new Kaggle
notebook version.

## Run it

1. Merge the workflow pull request into `main`.
2. Open **Actions → Publish Kaggle notebook → Run workflow**.
3. Keep **Run the notebook on Kaggle after creating the version** off for a save-only publish.
   Turn it on only when you intend to execute the full notebook on Kaggle.
4. Approve the `kaggle-publish` environment deployment if GitHub requests approval.
5. Inspect the Actions run and the Kaggle notebook version after completion.

The workflow uses the existing Kaggle notebook metadata pulled at publish time, rather than
hard-coding a replacement metadata file. This preserves the notebook's current Kaggle inputs and
competition attachments. It refuses to publish if the pulled notebook ID or code-file type differs
from the expected resource.

## Security

- `KAGGLE_API_TOKEN` is read only from the protected GitHub environment secret.
- The workflow is manually dispatched and only runs from `main`.
- It checks out the trusted `main` ref, not pull-request code.
- It has read-only GitHub repository permissions and does not print credentials.
- Never add the Kaggle token to repository files, notebook cells, Actions output, or chat.

## Current scope and deliberate limits

This first workflow publishes the existing Kaggle notebook only. It does not update the competition
write-up, dataset, or model variation. The dataset's current full file manifest and the model
variation's exact framework/variation handle have not yet been verified against Kaggle, so blindly
versioning either could replace or mislabel public assets. We will add those steps only after
retrieving their current Kaggle metadata and reconciling the repository export directories.

The workflow does not claim that a notebook execution succeeded when save-only mode is selected.
If execution is enabled, Kaggle's run result must be checked separately in the notebook's version
history and run logs.
