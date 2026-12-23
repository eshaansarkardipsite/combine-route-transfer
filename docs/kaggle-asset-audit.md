# Kaggle asset audit

This manually dispatched workflow performs a read-only audit of the existing public
Kaggle dataset `eshaansarkar/combine-route-transfer-evaluation`. It retrieves the
current dataset metadata and remote file manifest, verifies the dataset handle, and
stores a short report as a GitHub Actions artifact and job summary.

It does **not** create a dataset version, upload files, change visibility, or delete
anything. This is intentional: the repository currently contains the model JSON and
notebook, but no reconciled dataset export directory. A publishing workflow must not
version a partial folder and accidentally replace the public dataset's file set.

The model variation is audited separately once its exact framework/variation handle
is confirmed from the Kaggle model page. Kaggle model handles include the framework
and variation slugs, so the model page's URL alone is not always enough to safely
target a version.
